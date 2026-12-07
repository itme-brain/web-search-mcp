"""Valkey-backed cache for the MCP server.

Named caches:
- `page_cache`      — single source of truth per scraped/extracted page.
- `searxng_cache`   — raw SearXNG responses keyed on (query, time_range,
                      language, pageno). Filter-agnostic; filters apply
                      at response-shaping time.
- `seen_urls`       — recently-returned URLs for the `seen_recently`
                      flag on search results.
- `content_alias`   — content_hash → canonical URL, for exact-dupe
                      aliasing inside page_cache.
- `page_memory_cache` — retrieval-ready page text keyed by normalized URL.

They replace the old per-session in-memory `cachetools.TTLCache` trio.
A single connection pool backs them all; keys are prefixed per-cache and
carry sane default TTLs.

Valkey is an internal compose service alongside searxng and crawl4ai. If
the stack is up, Valkey is up — there is no in-request fallback path.
Tests inject a fake via :func:`set_client`.

Note on the connection URL: the `redis://` scheme is the RESP protocol
scheme used by the `redis-py` client, not a reference to the Redis
server binary. Valkey speaks the same wire protocol.
"""

from __future__ import annotations

import asyncio
import json
import os
import time
from collections.abc import Awaitable, Callable
from typing import Any

import redis.asyncio as _resp_client


_DEFAULT_URL = "redis://valkey:6379/0"
def _ttl_env(name: str, default: int) -> int:
    """Read an optional TTL env var, falling back to a sane default."""
    return int(os.environ.get(name) or str(default))


# CACHE_TTL_S remains the coarse global default. Per-cache TTL env vars
# are optional overrides for operators who want fresher SearXNG results
# but longer-lived page/page-memory/semantic-index entries. Set
# CACHE_TTL_S=0 to run all caches as no-ops unless a per-cache override
# is explicitly set.
_DEFAULT_TTL_S = _ttl_env("CACHE_TTL_S", 3600)
SEARXNG_CACHE_TTL_S = _ttl_env("SEARXNG_CACHE_TTL_S", min(_DEFAULT_TTL_S, 900) if _DEFAULT_TTL_S else 0)
DISCOVERY_CACHE_TTL_S = _ttl_env("DISCOVERY_CACHE_TTL_S", min(_DEFAULT_TTL_S, 300) if _DEFAULT_TTL_S else 0)
PAGE_CACHE_TTL_S = _ttl_env("PAGE_CACHE_TTL_S", max(_DEFAULT_TTL_S, 86400) if _DEFAULT_TTL_S else 0)
SEEN_URL_TTL_S = _ttl_env("SEEN_URL_TTL_S", _DEFAULT_TTL_S)
CONTENT_ALIAS_TTL_S = _ttl_env("CONTENT_ALIAS_TTL_S", PAGE_CACHE_TTL_S)
PAGE_MEMORY_CACHE_TTL_S = _ttl_env("PAGE_MEMORY_CACHE_TTL_S", PAGE_CACHE_TTL_S)
SEMANTIC_INDEX_TTL_S = _ttl_env("SEMANTIC_INDEX_TTL_S", PAGE_CACHE_TTL_S)
EVIDENCE_TTL_S = _ttl_env("EVIDENCE_TTL_S", max(PAGE_CACHE_TTL_S, 604800) if PAGE_CACHE_TTL_S else 0)
# Short TTL for failed / rejected page entries. Long enough to prevent
# immediate retry thrash on bad URLs, short enough that a transient
# upstream failure (CAPTCHA, 5xx, brief timeout) can recover in under a
# minute instead of being locked out for an hour. Clamped to the page
# cache TTL so disabling page caching disables failure caching too.
FAILURE_TTL_S = min(60, PAGE_CACHE_TTL_S) if PAGE_CACHE_TTL_S else 0

_client: _resp_client.Redis | None = None


def _get_client() -> _resp_client.Redis:
    global _client
    if _client is None:
        url = os.environ.get("VALKEY_URL", _DEFAULT_URL)
        _client = _resp_client.from_url(url, decode_responses=True)
    return _client


def set_client(client: _resp_client.Redis | None) -> None:
    """Swap the backing client — used by tests to inject a fake."""
    global _client
    _client = client


async def ping() -> bool:
    """Return True when the backing store responds to PING. Used by /ready."""
    try:
        return bool(await _get_client().ping())
    except Exception:
        return False


class KVCache:
    """Async dict-like facade with a key prefix and TTL.

    Values are JSON-serialized on write and parsed on read. Mirrors the
    read/write surface the old TTLCache exposed (contains / get / set).

    Every `get` increments a per-cache hit/miss counter at
    `trawlr:stats:<prefix>:{hits,misses}`. These are plain Valkey INCR
    counters; no TTL (we want lifetime totals). Read via /metrics.
    """

    def __init__(self, prefix: str, *, ttl: int = _DEFAULT_TTL_S) -> None:
        self._prefix = prefix
        self._ttl = ttl
        self._hits_key = f"trawlr:stats:{prefix}:hits"
        self._misses_key = f"trawlr:stats:{prefix}:misses"
        self._inflight: dict[str, asyncio.Task] = {}

    def _key(self, key: str) -> str:
        return f"{self._prefix}:{key}"

    async def contains(self, key: str) -> bool:
        if self._ttl == 0:
            return False
        return bool(await _get_client().exists(self._key(key)))

    async def get(self, key: str) -> Any | None:
        if self._ttl == 0:
            return None
        client = _get_client()
        raw = await client.get(self._key(key))
        if raw is None:
            await client.incr(self._misses_key)
            return None
        await client.incr(self._hits_key)
        return json.loads(raw)

    async def set(self, key: str, value: Any, *, ttl: int | None = None) -> None:
        """Write a value. `ttl` overrides the cache default when given
        (used for failure entries that should expire faster). A resolved
        ttl of 0 short-circuits the write so CACHE_TTL_S=0 disables
        the cache end-to-end."""
        resolved = ttl if ttl is not None else self._ttl
        if resolved == 0:
            return
        await _get_client().set(
            self._key(key),
            json.dumps(value),
            ex=resolved,
        )

    async def get_or_load(
        self, key: str, load: Callable[[], Awaitable[dict]], *,
        max_age_seconds: int | None = None,
        cache_if: Callable[[dict], bool] = bool,
    ) -> dict:
        """Coalesce cache misses without propagating a caller's cancellation."""
        cached = await self.get(key)
        if cached is not None:
            if "payload" not in cached and max_age_seconds is None:
                return cached
            if "payload" in cached and (
                max_age_seconds is None or time.time() - cached["cached_at"] <= max_age_seconds
            ):
                return cached["payload"]

        async def refresh() -> dict:
            result = await load()
            if cache_if(result):
                await self.set(key, {"cached_at": time.time(), "payload": result})
            return result

        task = self._inflight.get(key)
        if task is None:
            task = asyncio.create_task(refresh())
            self._inflight[key] = task

            def finish(completed: asyncio.Task) -> None:
                self._inflight.pop(key, None)
                if not completed.cancelled():
                    completed.exception()

            task.add_done_callback(finish)
        return await asyncio.shield(task)

    async def set_many(self, items: list[tuple[str, Any]]) -> None:
        """Persist a batch through one connection instead of fan-out tasks."""
        if self._ttl == 0 or not items:
            return
        pipe = _get_client().pipeline(transaction=False)
        for key, value in items:
            pipe.set(self._key(key), json.dumps(value), ex=self._ttl)
        await pipe.execute()

    async def delete(self, key: str) -> None:
        if self._ttl == 0:
            return
        await _get_client().delete(self._key(key))

    async def keys(self, pattern: str = "*") -> list[str]:
        """Return unprefixed keys matching pattern within this cache prefix."""
        if self._ttl == 0:
            return []
        prefix = f"{self._prefix}:"
        raw_keys = await _get_client().keys(f"{prefix}{pattern}")
        return [key[len(prefix):] for key in raw_keys]

    async def stats(self) -> dict[str, int]:
        """Return this cache's lifetime hit/miss counts."""
        client = _get_client()
        hits, misses = await asyncio.gather(
            client.get(self._hits_key), client.get(self._misses_key),
        )
        return {
            "hits": int(hits) if hits else 0,
            "misses": int(misses) if misses else 0,
        }


# Single source of truth per page. Search's scrape path and `read` both
# read/write here with the same envelope shape, so a page fetched by
# `search` is an immediate hit for a later `read` of the same URL.
page_cache = KVCache("trawlr:page", ttl=PAGE_CACHE_TTL_S)
# Raw SearXNG responses keyed on (query, time_range, language, pageno) —
# no filter params. Filters are applied at response-shaping time so a
# query cached with no filters can still serve a follow-up that adds an
# include_domains constraint without a cache miss.
searxng_cache = KVCache("trawlr:searxng", ttl=SEARXNG_CACHE_TTL_S)
discovery_cache = KVCache("trawlr:discovery:v1", ttl=DISCOVERY_CACHE_TTL_S)
# Stored as individual keys rather than a set so each URL carries its
# own TTL, matching the per-entry expiry TTLCache used to give us.
seen_urls = KVCache("trawlr:seen", ttl=SEEN_URL_TTL_S)
# content_hash → canonical normalized URL. When two URLs scrape byte-
# identical content we write only one full entry and alias the rest
# through this map. See storage.pages._page_set / _page_get.
content_alias = KVCache("trawlr:content", ttl=CONTENT_ALIAS_TTL_S)
# Page-level retrieval memory entries. Stored in Valkey as normalized_url
# -> {url,title,domain,source_type,content,metadata,updated_at}. Distinct
# from semantic.py, which owns chunk-level vector/FT indexing.
page_memory_cache = KVCache("trawlr:page_memory", ttl=PAGE_MEMORY_CACHE_TTL_S)
# Content-addressed document/chunk handles returned through MCP Resources.
document_cache = KVCache("trawlr:document", ttl=EVIDENCE_TTL_S)
chunk_cache = KVCache("trawlr:chunk", ttl=EVIDENCE_TTL_S)
