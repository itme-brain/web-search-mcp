"""SearXNG discovery: the upstream query and staged candidate collection (SEARCH_MODE=searxng)."""

import hashlib
import json

import httpx

from trawlr.common import _dedup_results, _filter_results_by_domain, _warning
from trawlr.config import freshness as freshness_config
from trawlr.config import routing
from trawlr.config.settings import SEARXNG_URL, _HTTP_TIMEOUT, _MIN_RELEVANCE_SCORE
from trawlr.discovery import federation
from trawlr.http import urls as url_utils
from trawlr.ranking import service as ranking_service
from trawlr.ranking import source_quality
from trawlr.storage import cache as cache_module


async def search(
    query: str,
    num_results: int = 10,
    time_range: str | None = None,
    pageno: int = 1,
    language: str | None = "en",
    engines: tuple[str, ...] | None = None,
) -> dict:
    """Query SearXNG and return {"results": [...], "unresponsive_engines": [...]}.

    `unresponsive_engines` is SearXNG's per-engine failure report — list of
    [engine_name, error_string] pairs for engines that didn't contribute to
    this response (CAPTCHA'd, rate-limited, timed out, etc).
    """
    params: dict = {
        "q": query,
        "format": "json",
        "number_of_results": num_results,
    }
    if time_range:
        params["time_range"] = time_range.strip('"')
    if pageno > 1:
        params["pageno"] = pageno
    if language:
        params["language"] = language
    if engines:
        params["engines"] = ",".join(engines)

    async with httpx.AsyncClient(timeout=_HTTP_TIMEOUT) as client:
        resp = await client.get(f"{SEARXNG_URL}/search", params=params)
        resp.raise_for_status()
        data = resp.json()
        return {
            "results": data.get("results", [])[:num_results],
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
    engines: tuple[str, ...] | None = None,
) -> dict:
    """Cached, single-flighted SearXNG call."""
    key = hashlib.sha256(
        json.dumps(
            [search_query.lower().strip(), num_results, time_range, language, pageno, engines],
            sort_keys=True,
        ).encode()
    ).hexdigest()
    async def load():
        return await search(
            search_query, num_results=num_results, time_range=time_range,
            language=language, pageno=pageno, engines=engines,
        )

    return await cache_module.searxng_cache.get_or_load(key, load, max_age_seconds=max_age_seconds)


async def _coverage_sufficient(
    query: str, results: list[dict], requested: int, *, domain_limit: int,
) -> bool:
    """Require relevant candidates and distinct hosts before skipping fallback."""
    if len(results) < max(4, requested * 2):
        return False
    documents = ["\n".join((r.get("title", ""), r.get("content", ""))) for r in results]
    try:
        scores = await ranking_service._rerank_scored(query, documents)
    except Exception:
        return False  # Uncertain coverage should broaden retrieval.
    relevant = [results[i] for i, score in scores if score >= _MIN_RELEVANCE_SCORE]
    return (
        len(relevant) >= max(4, requested * 2)
        and len({url_utils.domain_from_url(r.get("url", "")) for r in relevant}) >= domain_limit
    )


async def collect_candidates(
    *,
    search_query: str,
    candidate_budget: int,
    time_range: str | None,
    language: str | None,
    include_domains: list[str] | None,
    exclude_domains: list[str] | None,
    source_types: list[str] | None,
    freshness_policy: freshness_config.FreshnessPolicy,
    intent_name: str,
    requested_results: int,
    retrieval_steps: list[dict],
) -> tuple[list[dict], list, list[dict], bool]:
    """Query SearXNG engine groups in bounded stages until coverage is sufficient."""
    warnings: list[dict] = []
    unresponsive_engines: list = []
    stages = routing.engine_stages(intent_name, time_range=time_range)
    groups: list[list[dict]] = []
    candidates: list[dict] = []
    for stage, engines in enumerate(stages):
        upstream_time_range = time_range if engines == ("bing news",) else None
        step = {
            "query": search_query, "engines": list(engines), "page": 1, "results": 0,
            "failed": False, "upstream_time_range": upstream_time_range,
        }
        retrieval_steps.append(step)
        try:
            page = await cached_search(
                search_query, num_results=candidate_budget,
                time_range=upstream_time_range, language=language, pageno=1,
                max_age_seconds=freshness_policy.search_max_age_seconds,
                engines=engines,
            )
        except Exception as exc:
            step["failed"] = True
            warnings.append(_warning("search_failed", "searxng", f"{search_query}: {exc}"))
            continue
        step["results"] = len(page["results"])
        groups.append(page["results"])
        unresponsive_engines.extend(page.get("unresponsive_engines", []))
        candidates = _dedup_results([
            result for result in _filter_results_by_domain(
                federation.interleave(groups), include_domains, exclude_domains,
            )
            if source_quality.matches_source_types(result.get("url", ""), source_types)
        ])
        if freshness_policy.time_range is None and stage + 1 < len(stages) and await _coverage_sufficient(
            search_query, candidates, requested_results,
            domain_limit=min(2, len(include_domains)) if include_domains else 2,
        ):
            break

    return candidates, unresponsive_engines, warnings, not groups
