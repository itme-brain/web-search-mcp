"""Get search candidates from the configured SearXNG instance."""

import asyncio
import hashlib
import json

import httpx

from trawlr.common import dedup_results, filter_results_by_domain, make_warning
from trawlr.config import freshness as freshness_config
from trawlr.config.settings import SEARXNG_URL, settings
from trawlr.http.validators import is_public_http_url
from trawlr.ranking import source_quality
from trawlr.storage import cache as cache_module


async def search(
    query: str,
    num_results: int = 10,
    time_range: str | None = None,
    pageno: int = 1,
    language: str | None = "en",
    category: str | None = None,
) -> dict:
    """Query SearXNG and return {"results": [...], "unresponsive_engines": [...]}.

    `unresponsive_engines` is SearXNG's per-engine failure report — list of
    [engine_name, error_string] pairs for engines that didn't contribute to
    this response (CAPTCHA'd, rate-limited, timed out, etc).
    """
    params: dict[str, str | int] = {"q": query, "format": "json"}
    if time_range:
        params["time_range"] = time_range.strip('"')
    if pageno > 1:
        params["pageno"] = pageno
    if language:
        params["language"] = language
    if category:
        params["categories"] = category

    async with httpx.AsyncClient(timeout=settings.discovery_timeout) as client:
        resp = await client.get(f"{SEARXNG_URL}/search", params=params)
        resp.raise_for_status()
        data = resp.json()
        return {
            "results": [
                result for result in data.get("results", [])
                if is_public_http_url(result.get("url"))
            ][:num_results],
            "unresponsive_engines": data.get("unresponsive_engines", []),
        }


async def cached_search(
    search_query: str,
    *,
    num_results: int,
    time_range: str | None,
    language: str | None,
    pageno: int,
    max_age_seconds: int | None = None,
    category: str | None = None,
) -> dict:
    """Cached, single-flighted SearXNG call."""
    key_parts = [SEARXNG_URL, search_query.lower().strip(), num_results, time_range, language, pageno]
    if category:
        key_parts.append(category)
    key = hashlib.sha256(json.dumps(key_parts).encode()).hexdigest()

    async def load() -> dict:
        return await search(
            search_query, num_results=num_results, time_range=time_range,
            language=language, pageno=pageno, category=category,
        )

    return await cache_module.searxng_cache.get_or_load(key, load, max_age_seconds=max_age_seconds)


async def collect_candidates(
    *,
    search_query: str,
    candidate_budget: int,
    time_range: str | None,
    language: str | None,
    category: str | None,
    include_domains: list[str] | None,
    exclude_domains: list[str] | None,
    source_types: list[str] | None,
    freshness_policy: freshness_config.FreshnessPolicy,
    retrieval_steps: list[dict],
) -> tuple[list[dict], list, list[dict], bool]:
    """Use one SearXNG response and apply local URL filters."""
    step = {
        "query": search_query, "provider": "searxng", "page": 1, "results": 0,
        "failed": False, "upstream_time_range": time_range,
    }
    if category:
        step["upstream_category"] = category
    retrieval_steps.append(step)
    try:
        async with asyncio.timeout(settings.discovery_timeout):
            page = await cached_search(
                search_query, num_results=candidate_budget,
                time_range=time_range, language=language, pageno=1, category=category,
                max_age_seconds=freshness_policy.search_max_age_seconds,
            )
    except Exception as exc:
        step["failed"] = True
        return [], [], [make_warning("search_failed", "searxng", f"{search_query}: {exc}")], True

    results = page["results"]
    step["results"] = len(results)
    candidates = dedup_results([
        result | {"provider": "searxng"}
        for result in filter_results_by_domain(results, include_domains, exclude_domains)
        if source_quality.matches_source_types(result.get("url", ""), source_types)
    ])
    return candidates, page.get("unresponsive_engines", []), [], False
