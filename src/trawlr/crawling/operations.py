"""Crawl4AI result parsing, scrape, map, and deep-crawl orchestration."""

import asyncio
from collections import OrderedDict
from fnmatch import fnmatchcase
import logging
import math
import re
import time
from urllib.parse import urlparse
from weakref import WeakValueDictionary

import httpx
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

from trawlr.http import urls as url_utils
from trawlr.config.settings import CRAWL4AI_API_TOKEN, CRAWL4AI_URL, REQUEST_TIMEOUT, _HTTP_TIMEOUT
from trawlr.crawling import client as crawl
from trawlr.extraction.html import _build_document_metadata, _extract_markdown
from trawlr.extraction.blocks import block_diagnostic
from trawlr.http import validators
from trawlr.http.policy import retry_after_seconds

log = logging.getLogger("trawlr")
_host_locks: WeakValueDictionary[str, asyncio.Lock] = WeakValueDictionary()
_rate_limits: OrderedDict[str, float] = OrderedDict()


def _crawl_failure_metadata(result: dict) -> dict | None:
    status = result.get("status_code")
    error = str(result.get("error_message") or result.get("error") or "")
    # Crawl4AI sometimes supplies the HTTP status only in its error message.
    if not isinstance(status, int) or status < 400:
        match = re.search(r"\bHTTP\s+([45]\d\d)\b", error, re.IGNORECASE)
        status = int(match[1]) if match else None
    if status is None and result.get("success") is not False:
        return None
    diagnostic = {429: "rate_limited", 403: "access_denied"}.get(status, "fetch_failed")
    metadata = {"diagnostic": diagnostic, "error": error[:500]}
    if status is not None:
        metadata["http_status"] = status
    if status == 429:
        metadata["retry_after_seconds"] = retry_after_seconds(result.get("response_headers") or {})
    return metadata


def _extract_crawl_result(data: dict) -> dict:
    results = data.get("results")
    if results and isinstance(results, list):
        return results[0]
    return data.get("result", data)


def _extract_crawl_title(result: dict) -> str | None:
    metadata = result.get("metadata")
    if isinstance(metadata, dict):
        title = metadata.get("title")
        if title:
            return title
    title = result.get("title")
    if isinstance(title, str) and title.strip():
        return title.strip()
    return None


def _crawl_url_in_scope(
    url: str,
    *,
    root_url: str,
    same_domain_only: bool,
    include_patterns: list[str] | None,
) -> bool:
    if same_domain_only:
        root = urlparse(root_url)
        candidate = urlparse(url)
        if url_utils.canonical_hostname(candidate.hostname or "") != url_utils.canonical_hostname(root.hostname or ""):
            return False
        root_parts = [part for part in root.path.split("/") if part]
        candidate_parts = [part for part in candidate.path.split("/") if part]
        if root_parts:
            if url_utils.canonical_hostname(root.hostname or "") == "docs.rs" and len(root_parts) >= 3:
                # docs.rs canonicalizes `latest` to a concrete version. Keep
                # the crate and rustdoc subtree fixed while allowing that
                # version segment to change.
                if (
                    len(candidate_parts) < len(root_parts)
                    or candidate_parts[0] != root_parts[0]
                    or candidate_parts[2 : len(root_parts)] != root_parts[2:]
                ):
                    return False
            elif candidate_parts[: len(root_parts)] != root_parts:
                return False
    return not include_patterns or any(fnmatchcase(url, pattern) for pattern in include_patterns)


def _is_retryable_crawl_error(exc: BaseException) -> bool:
    """Retry only on Crawl4AI transient failures: network issues and 5xx.

    Crawl4AI 0.8.x has documented browser-pool flakiness (memory leaks,
    'target page context closed' after N requests). A single transient 5xx or
    reset connection shouldn't kill the scrape.
    """
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code >= 500
    return isinstance(exc, (httpx.TransportError, httpx.TimeoutException))


@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=1, max=8),
    retry=retry_if_exception(_is_retryable_crawl_error),
    reraise=True,
)
async def _crawl_post(
    client: httpx.AsyncClient,
    urls: list[str],
    priority: int,
    crawler_config: dict | None = None,
) -> dict:
    """POST to Crawl4AI's stream endpoint and collect NDJSON results.

    `urls` is the seed list. With a BFS deep_crawl_strategy in the
    config, Crawl4AI expands each seed independently.
    """
    return await crawl.crawl_post(
        client,
        crawl4ai_url=CRAWL4AI_URL,
        urls=urls,
        priority=priority,
        api_token=CRAWL4AI_API_TOKEN,
        crawler_config=crawler_config,
    )


def _unsafe_target(error: Exception) -> dict:
    return {"content": None, "title": None, "metadata": {"diagnostic": "unsafe_target", "error": str(error)[:500]}}


async def _scrape_impl(url: str) -> dict:
    """Scrape a URL via Crawl4AI. Returns {content, title, metadata}.

    Crawl4AI's browser resolves and follows redirects on its own, so the
    target is checked before the request and every URL the browser reports
    landing on is checked before any content is returned.
    """
    try:
        await validators.ensure_public_url(url)
    except ValueError as exc:
        return _unsafe_target(exc)
    async with httpx.AsyncClient(timeout=_HTTP_TIMEOUT) as client:
        data = await _crawl_post(client, [url], priority=8)

        result = _extract_crawl_result(data)
        for landed in {result.get("url"), result.get("redirected_url")} - {None, "", url}:
            if not isinstance(landed, str):
                continue
            try:
                await validators.ensure_public_url(landed)
            except ValueError as exc:
                log.warning("scrape redirect rejected url=%s landed=%s", url, landed)
                return _unsafe_target(exc)
        failure = _crawl_failure_metadata(result)
        if failure:
            return {"content": None, "title": _extract_crawl_title(result), "metadata": failure}
        content = _extract_markdown(result)
        diagnostic = block_diagnostic(content, title=_extract_crawl_title(result))
        if diagnostic:
            return {"content": None, "title": _extract_crawl_title(result), "metadata": {
                "diagnostic": diagnostic, "error": "Origin returned an access challenge instead of the requested document.",
            }}
        final_url = result.get("url") if isinstance(result.get("url"), str) else url
        return {
            "content": content,
            "title": _extract_crawl_title(result),
            "metadata": _build_document_metadata(
                result.get("html"), content, requested_url=url, final_url=final_url,
            ),
        }


async def _scrape(url: str) -> dict:
    """Scrape a URL via Crawl4AI, bounded by REQUEST_TIMEOUT seconds end-to-end.

    Returns {content, title, metadata}. On failure content is None.
    """
    host = urlparse(url).hostname or url
    lock = _host_locks.setdefault(host, asyncio.Lock())

    async def guarded_scrape() -> dict:
        # Serialize requests to one host across search/read calls; other
        # hosts remain parallel. Do not hammer an origin after a 429.
        async with lock:
            remaining = _rate_limits.get(host, 0) - time.monotonic()
            if remaining > 0:
                return {"content": None, "title": None, "metadata": {
                    "diagnostic": "rate_limited", "http_status": 429,
                    "retry_after_seconds": math.ceil(remaining),
                }}
            _rate_limits.pop(host, None)
            result = await _scrape_impl(url)
            metadata = result.get("metadata") or {}
            if metadata.get("http_status") == 429:
                _rate_limits[host] = time.monotonic() + metadata.get("retry_after_seconds", 60)
                _rate_limits.move_to_end(host)
                if len(_rate_limits) > 1024:
                    _rate_limits.popitem(last=False)
            return result

    diagnostic = "fetch_failed"
    try:
        return await asyncio.wait_for(guarded_scrape(), timeout=REQUEST_TIMEOUT)
    except asyncio.TimeoutError:
        diagnostic = "fetch_timeout"
        log.warning("scrape timed out url=%s budget=%ss", url, REQUEST_TIMEOUT)
    except httpx.HTTPError as e:
        log.warning("scrape http error url=%s err=%s", url, e)
    except (ValueError, KeyError) as e:
        log.warning("scrape payload error url=%s err=%s", url, e)
    return {"content": None, "title": None, "metadata": {"diagnostic": diagnostic}}
