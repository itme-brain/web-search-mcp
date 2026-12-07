"""Reuse previously read pages and track which search results were shown."""

import asyncio
from collections import defaultdict
import time

from trawlr.common import filter_results_by_domain
from trawlr.config import freshness as freshness_config
from trawlr.config.settings import CHUNK_GAP
from trawlr.http import urls as url_utils
from trawlr.ranking import source_quality
from trawlr.storage import cache as cache_module
from trawlr.storage import semantic


async def _append_vector_memory_entries(
    *, entries: list[dict], query: str, max_passages: int,
    source_types: list[str] | None, include_domains: list[str],
    exclude_domains: list[str], existing_urls: set[str],
) -> int:
    """Append chunk-level semantic/vector hits from semantic.py."""
    semantic_hits = await semantic.search(query)
    by_cached_url: dict[str, list[dict]] = defaultdict(list)
    for hit in semantic_hits:
        by_cached_url[url_utils.normalize_url(hit["url"])].append(hit)
    added = 0
    for normalized, hits in by_cached_url.items():
        if normalized in existing_urls:
            continue
        first = hits[0]
        url = first["url"]
        if (
            not filter_results_by_domain([first], include_domains, exclude_domains)
            or not source_quality.matches_source_types(url, source_types)
        ):
            continue
        entries.append({
            "title": first.get("title", "Untitled"),
            "url": url,
            "content": CHUNK_GAP.join(hit["text"] for hit in hits[:max_passages]),
            "scraped": True,
            "metadata": first.get("metadata") or {},
            "retrieval_source": "semantic_memory",
        })
        existing_urls.add(normalized)
        added += 1
    return added


async def _append_page_memory_entries(
    *, entries: list[dict], results: list[dict], source_types: list[str] | None,
    include_domains: list[str], exclude_domains: list[str],
    existing_urls: set[str],
) -> int:
    """Append page-level retrieval-memory hits from cache.py."""
    keys = [url_utils.normalize_url(r.get("url", "")) for r in results]
    cached_entries = await asyncio.gather(*(cache_module.page_memory_cache.get(key) for key in keys))
    added = 0
    for cached in cached_entries:
        if not cached or not cached.get("content"):
            continue
        normalized = url_utils.normalize_url(cached.get("url", ""))
        if (
            normalized in existing_urls
            or not filter_results_by_domain(
                [cached], include_domains, exclude_domains,
            )
            or not source_quality.matches_source_types(
                cached.get("url", ""), source_types,
            )
        ):
            continue
        entries.append({
            "title": cached.get("title", "Untitled"),
            "url": cached.get("url", ""),
            "content": cached.get("content", ""),
            "scraped": True,
            "metadata": cached.get("metadata") or {},
            "retrieval_source": "page_memory",
        })
        existing_urls.add(normalized)
        added += 1
    return added


async def merge_entries(
    *, entries: list[dict], results: list[dict], query: str,
    max_passages: int, source_types: list[str] | None,
    include_domains: list[str], exclude_domains: list[str],
    freshness_policy: freshness_config.FreshnessPolicy,
) -> int:
    """Append memory evidence not already present in entries."""
    if not freshness_policy.allow_unverified_memory:
        return 0
    existing_urls = {url_utils.normalize_url(entry["url"]) for entry in entries if entry.get("url")}
    added = await _append_vector_memory_entries(
        entries=entries, query=query, max_passages=max_passages,
        source_types=source_types, include_domains=include_domains,
        exclude_domains=exclude_domains, existing_urls=existing_urls,
    )
    added += await _append_page_memory_entries(
        entries=entries, results=results, source_types=source_types,
        include_domains=include_domains, exclude_domains=exclude_domains,
        existing_urls=existing_urls,
    )
    return added


async def mark_seen(normalized_urls: list[str]) -> None:
    await asyncio.gather(*(cache_module.seen_urls.set(url, 1) for url in normalized_urls))


async def remember_document(
    *, url: str, title: str | None, content: str, metadata: dict | None,
) -> None:
    if not content:
        return
    title = title or url
    await asyncio.gather(
        cache_module.page_memory_cache.set(url_utils.normalize_url(url), {
            "url": url, "title": title, "domain": url_utils.domain_from_url(url),
            "source_type": source_quality.source_type(url), "content": content,
            "metadata": metadata or {}, "updated_at": int(time.time()),
        }),
        semantic.index_page(url, title, content, metadata),
    )
