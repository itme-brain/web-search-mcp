"""Search retrieval implementation.

Each returns a structured dict. `@mcp.tool` wrappers in server.py call
these, then push the result through a formatter in formatters.py to
produce the LLM-facing markdown string.
"""

import asyncio
import hashlib
import json
import logging
import re
import time
import uuid
from collections import defaultdict
from datetime import datetime, timezone
from functools import partial

from trawlr.storage import cache as cache_module
from trawlr.common import (
    _chunk_text,
    _coerce_optional_str,
    _dedup_chunks,
    _dedup_results,
    _dedup_unresponsive_engines,
    _diversify_ranked_entries,
    _domain_from_url,
    _filter_results_by_domain,
    _match_domain,
    _normalize_domains,
    _normalize_time_range,
    _normalize_url,
    _validate_positive_int,
    _validate_query,
    _validate_urls,
    _warning,
)
from trawlr.presentation import models
from trawlr.ranking import evidence
from trawlr.ranking import intent as intent_module
from trawlr.config import search as search_config
from trawlr.config import routing
from trawlr.config.query_dates import query_window
from trawlr.discovery import federation, references, sites
from trawlr.discovery.federation import interleave as _interleave_result_groups
from trawlr.config import freshness as freshness_config
from trawlr.storage import semantic
from trawlr.storage import evidence as evidence_store
from trawlr import observability
from trawlr.ranking import source_quality
from trawlr.config.settings import (
    MAX_RESULTS,
    MAX_SCRAPE,
    RERANK_MODEL,
    settings,
    _CHUNK_GAP,
    _MAX_CONTENT_CHARS,
    _MIN_RELEVANCE_SCORE,
)
from trawlr.ranking.service import RERANK_NAME, _rerank_scored
from trawlr.search_client import _search
from trawlr.storage.pages import _scrape_cached

log = logging.getLogger("trawlr")


_SITE_FILTER = re.compile(r"(?<!\S)site:([a-z0-9][a-z0-9.-]*\.[a-z0-9]+)(?!\S)", re.IGNORECASE)
_SITE_PROVIDERS = {sites.SiteDirectory.name, references.ReferenceDocs.name}
_fetch_reference_page = partial(sites.scrape_site_page, check_robots=False)


def _site_filter(query: str, include_domains: list[str]) -> tuple[str, list[str]]:
    sites = _normalize_domains(_SITE_FILTER.findall(query), field_name="site")
    if not sites:
        return query, include_domains
    if include_domains:
        intersections = []
        for site in sites:
            for domain in include_domains:
                if _match_domain(site, [domain]):
                    intersections.append(site)
                elif _match_domain(domain, [site]):
                    intersections.append(domain)
        sites = intersections
        if not sites:
            raise ValueError("site: and include_domains must share at least one domain")
    return _validate_query(_SITE_FILTER.sub("", query)), list(dict.fromkeys(sites))


async def _searxng_cached(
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
        return await _search(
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
        scores = await _rerank_scored(query, documents)
    except Exception:
        return False  # Uncertain coverage should broaden retrieval.
    relevant = [results[i] for i, score in scores if score >= _MIN_RELEVANCE_SCORE]
    return (
        len(relevant) >= max(4, requested * 2)
        and len({_domain_from_url(r.get("url", "")) for r in relevant}) >= domain_limit
    )


async def _collect_search_candidates(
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
    """Route legacy SearXNG engines in bounded stages."""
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
            page = await _searxng_cached(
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
                _interleave_result_groups(groups), include_domains, exclude_domains,
            )
            if source_quality.matches_source_types(result.get("url", ""), source_types)
        ])
        if freshness_policy.time_range is None and stage + 1 < len(stages) and await _coverage_sufficient(
            search_query, candidates, requested_results,
            domain_limit=min(2, len(include_domains)) if include_domains else 2,
        ):
            break

    return candidates, unresponsive_engines, warnings, not groups


async def _rank_search_candidates(
    query: str,
    results: list[dict],
    intent_profile: intent_module.IntentProfile,
    warnings: list[dict],
) -> tuple[list[dict], bool]:
    """Rerank title/snippet candidates before selecting pages to scrape."""
    if not results:
        return [], False
    documents = [
        "\n".join(filter(None, [
            result.get("title", ""), result.get("content", ""), result.get("url", ""),
        ]))
        for result in results
    ]
    try:
        scored = await _rerank_scored(query, documents)
    except Exception as exc:
        log.warning("candidate rerank failed query=%r err=%s", query, exc)
        warnings.append(_warning("candidate_rerank_failed", RERANK_NAME, str(exc)))
        return results, True
    scores = {idx: score for idx, score in scored}
    entries = results
    ranked = sorted(
        range(len(results)),
        key=lambda idx: source_quality.entry_sort_score(
            idx, entries, scores, intent_profile, query=query,
        ),
        reverse=True,
    )
    ranked = source_quality.diversify_by_source_type(
        _diversify_ranked_entries(ranked, entries), entries,
    )
    return [results[idx] for idx in ranked], False


def _validated_response(model_cls, response: dict) -> dict:
    """Return a model-validated payload without inventing unset keys."""
    return models.dump_response(model_cls, response)


def _empty_search_response(
    *, request_id: str, query: str, window: freshness_config.DateWindow | None,
    include_domains: list[str] | None, exclude_domains: list[str] | None,
    num_results: int, scrape_budget: int, max_passages: int,
    max_chars_per_result: int, search_queries: list[str],
    source_types: list[str] | None, degraded: bool, warnings: list[dict],
    timings_ms: dict, started: float, intent_name: str,
    search_backend: str, retrieval_steps: list[dict],
) -> dict:
    return {
        "query": query,
        "time_range": window.label if window else None,
        "include_domains": include_domains,
        "exclude_domains": exclude_domains,
        "results": [],
        "meta": {
            "request_id": request_id,
            "profile": "search",
            "intent": intent_name,
            "date_filter": freshness_config.filter_dated_entries([], window)[1] if window else None,
            "next_actions": ["No results found; broaden the query or remove filters."],
            "num_results_requested": num_results,
            "num_results_returned": 0,
            "scrape_top": scrape_budget,
            "max_passages": max_passages,
            "max_chars_per_result": max_chars_per_result,
            "search_queries": search_queries,
            "source_types": source_types,
            "search_backend": search_backend,
            "retrieval_steps": retrieval_steps,
            "reranker": {"name": RERANK_NAME, "model": RERANK_MODEL},
            "semantic_hits": 0,
            "degraded": degraded,
            "warnings": warnings or [_warning("no_results", search_backend, query)],
            "timings_ms": {**timings_ms, "total": int((time.monotonic() - started) * 1000)},
        },
    }


async def _scrape_search_entries(
    results: list[dict],
    scrape_budget: int,
    freshness_policy: freshness_config.FreshnessPolicy,
    window: freshness_config.DateWindow | None = None,
    *, reference_only: bool = False, undated_only: bool = False,
) -> tuple[list[dict], int, list[dict]]:
    """Fetch small batches, replacing rejected pages within a hard attempt cap."""
    now = datetime.now(timezone.utc)
    published = [freshness_config.normalized_source_date(result.get("publishedDate") or result.get("published_date")) for result in results]
    dates = [window.parse_date(value) for value in published] if window else [None] * len(results)
    eligible_indices = [
        idx for idx, result in enumerate(results)
        if (not reference_only or references.strong_match(result))
        and (window or not result.get("reference_excerpt"))
        and (dates[idx] is None or (not undated_only and (window is None or window.contains(dates[idx], now))))
    ]
    target = min(scrape_budget, len(eligible_indices))
    attempt_limit = min(len(eligible_indices), MAX_SCRAPE, max(target * 2, target + 2))
    scraped: dict[int, dict] = {}
    failed_fetches: dict[str, int] = defaultdict(int)
    attempted_fetches: dict[str, int] = defaultdict(int)
    accepted = 0
    warnings: list[dict] = []
    clock = asyncio.get_running_loop().time
    deadline = clock() + min(settings.search_fetch_timeout, settings.request_timeout)

    async def scrape_candidate(result: dict) -> dict:
        async with asyncio.timeout_at(deadline):
            provider = result.get("provider")
            if provider:
                try:
                    async with asyncio.timeout(1):
                        await asyncio.to_thread(_validate_urls, [result["url"]], maximum=1)
                except (ValueError, TimeoutError):
                    return {"content": None, "metadata": {"diagnostic": "unsafe_or_unresolved_url"}}
            if provider in _SITE_PROVIDERS:
                reference = provider == references.ReferenceDocs.name
                policy = freshness_config.policy_for("day") if reference else freshness_policy
                return await _scrape_cached(
                    result["url"], cache_module.page_cache,
                    max_age_seconds=policy.page_max_age_seconds,
                    fetch_page=_fetch_reference_page if reference else sites.scrape_site_page,
                )
            return await _scrape_cached(
                result["url"], cache_module.page_cache,
                max_age_seconds=freshness_policy.page_max_age_seconds,
            )

    while accepted < target and len(scraped) < attempt_limit and clock() < deadline:
        # Probe two pages first; then fetch only the remaining deficit.
        remaining = target - accepted
        batch_size = min(remaining, 2 if not scraped else remaining, attempt_limit - len(scraped))
        start = len(scraped)
        indices = eligible_indices[start:start + batch_size]
        batch = await asyncio.gather(*[
            scrape_candidate(results[idx]) for idx in indices
        ], return_exceptions=True)
        for idx, scrape in zip(indices, batch):
            if isinstance(scrape, BaseException):
                if isinstance(scrape, asyncio.CancelledError):
                    raise scrape
                diagnostic = "fetch_timeout" if isinstance(scrape, TimeoutError) else "fetch_failed"
                scrape = {"content": None, "metadata": {"diagnostic": diagnostic}}
            scraped[idx] = scrape
            usable = bool(scrape.get("content"))
            fetcher = "site" if results[idx].get("provider") in _SITE_PROVIDERS else "crawl4ai"
            attempted_fetches[fetcher] += 1
            failed_fetches[fetcher] += not usable
            if usable and window:
                date = dates[idx] or window.parse_date((scrape.get("metadata") or {}).get("date"))
                usable = date is not None and window.contains(date, datetime.now(timezone.utc))
            accepted += usable
            diagnostic = (scrape.get("metadata") or {}).get("diagnostic")
            if diagnostic:
                warnings.append(_warning("content_rejected", fetcher, f"{results[idx]['url']}: {diagnostic}"))
    to_scrape = len(scraped)
    for fetcher, failures in failed_fetches.items():
        if failures:
            warnings.append(_warning("scrape_failed", fetcher, f"{failures} of {attempted_fetches[fetcher]} pages failed"))

    entries: list[dict] = []
    for i, result in enumerate(results):
        scrape = scraped.get(i, {})
        content = scrape.get("content")
        metadata = {k: v for k, v in (scrape.get("metadata") or {}).items() if k != "diagnostic"}
        if published[i] is not None:
            metadata["date"] = published[i]
        if version := result.get("reference_version"):
            metadata["reference_version"] = version
        raw = content[:_MAX_CONTENT_CHARS] if content else None
        entries.append({
            "title": result.get("title", "Untitled"),
            "url": result.get("url", ""),
            "content": raw or result.get("content", ""),
            "full_content": content,
            "scraped": raw is not None,
            "metadata": metadata,
            **({"reference_match": result["reference_match"]} if "reference_match" in result else {}),
            **({"provider": result["provider"]} if result.get("provider") else {}),
        })
    persisted = await asyncio.gather(*[
        evidence_store.persist_document(
            url=entry["url"], title=entry.get("title"),
            content=entry["full_content"], metadata=entry.get("metadata"),
        )
        for entry in entries if entry.get("scraped") and entry.get("full_content")
    ])
    persisted_by_url = {_normalize_url(item["url"]): item for item in persisted}
    for entry in entries:
        manifest = persisted_by_url.get(_normalize_url(entry.get("url", "")))
        if not manifest:
            continue
        entry["document_id"] = manifest["id"]
        entry["resource_uri"] = manifest["uri"]
        chunks = _chunk_text(manifest["content"])
        entry["chunk_refs"] = {
            text: manifest["chunks"][idx] for idx, text in enumerate(chunks)
        }
    return entries, to_scrape, warnings


async def _append_vector_memory_entries(
    *, entries: list[dict], query: str, max_passages: int,
    source_types: list[str] | None, include_domains: list[str],
    exclude_domains: list[str], existing_urls: set[str],
) -> int:
    """Append chunk-level semantic/vector hits from semantic.py."""
    semantic_hits = await semantic.search(query)
    by_cached_url: dict[str, list[dict]] = defaultdict(list)
    for hit in semantic_hits:
        by_cached_url[_normalize_url(hit["url"])].append(hit)
    added = 0
    for normalized, hits in by_cached_url.items():
        if normalized in existing_urls:
            continue
        first = hits[0]
        url = first["url"]
        if (
            not _filter_results_by_domain([first], include_domains, exclude_domains)
            or not source_quality.matches_source_types(url, source_types)
        ):
            continue
        entries.append({
            "title": first.get("title", "Untitled"),
            "url": url,
            "content": _CHUNK_GAP.join(hit["text"] for hit in hits[:max_passages]),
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
    keys = [_normalize_url(r.get("url", "")) for r in results]
    cached_entries = await asyncio.gather(*(cache_module.page_memory_cache.get(key) for key in keys))
    added = 0
    for cached in cached_entries:
        if not cached or not cached.get("content"):
            continue
        normalized = _normalize_url(cached.get("url", ""))
        if (
            normalized in existing_urls
            or not _filter_results_by_domain(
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


async def _merge_memory_entries(
    *, entries: list[dict], results: list[dict], query: str,
    max_passages: int, source_types: list[str] | None,
    include_domains: list[str], exclude_domains: list[str],
    freshness_policy: freshness_config.FreshnessPolicy,
) -> int:
    """Append memory evidence not already present in entries."""
    if not freshness_policy.allow_unverified_memory:
        return 0
    existing_urls = {_normalize_url(entry["url"]) for entry in entries if entry.get("url")}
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


async def _rank_search_entries(
    *, query: str, entries: list[dict], max_passages: int,
    max_chars_per_result: int, num_results: int, warnings: list[dict],
    intent_profile: intent_module.IntentProfile,
) -> tuple[list[int], dict[int, list[tuple[str, float]]], int, bool, bool]:
    """Chunk, rerank, filter, and diversify entries."""
    all_chunks: list[str] = []
    chunk_to_entry: list[int] = []
    for i, entry in enumerate(entries):
        chunks = _chunk_text(entry["content"]) if entry["scraped"] and entry["content"] else ([entry["content"]] if entry["content"] else [])
        for chunk in chunks:
            all_chunks.append(chunk)
            chunk_to_entry.append(i)
    all_chunks, chunk_to_entry = _dedup_chunks(all_chunks, chunk_to_entry)
    documents = [
        f"{entries[index]['title']}\n{chunk}"
        if entries[index].get("provider") and not entries[index]["scraped"] else chunk
        for chunk, index in zip(all_chunks, chunk_to_entry)
    ]

    rerank_failed = False
    degraded = False
    try:
        scored = await _rerank_scored(query, documents)
    except Exception as exc:
        log.warning("rerank failed query=%r err=%s", query, exc)
        warnings.append(_warning("rerank_failed", RERANK_NAME, str(exc)))
        degraded = True
        rerank_failed = True
        scored = []

    entry_chunks: dict[int, list[tuple[str, float]]] = defaultdict(list)
    for chunk_idx, score in scored:
        eidx = chunk_to_entry[chunk_idx]
        entry_chunks[eidx].append((all_chunks[chunk_idx], score))
    for eidx in entry_chunks:
        entry_chunks[eidx].sort(key=lambda x: x[1], reverse=True)
        entry_chunks[eidx] = evidence.limit_passages(entry_chunks[eidx], max_passages, max_chars_per_result)

    entry_best = {eidx: chunks[0][1] for eidx, chunks in entry_chunks.items() if chunks}
    if rerank_failed:
        ranked_entry_idxs = list(range(len(entries)))
    else:
        ranked_entry_idxs = sorted(
            entry_best,
            key=lambda eidx: source_quality.entry_sort_score(
                eidx, entries, entry_best, intent_profile, query=query,
            ),
            reverse=True,
        )
        ranked_entry_idxs.extend(i for i in range(len(entries)) if i not in entry_best)
        noise_count = 0
        filtered_idxs = []
        for eidx in ranked_entry_idxs:
            score = entry_best.get(eidx)
            if score is not None and score < _MIN_RELEVANCE_SCORE and not references.strong_match(entries[eidx]):
                noise_count += 1
                continue
            filtered_idxs.append(eidx)
        ranked_entry_idxs = filtered_idxs
        if noise_count:
            warnings.append(_warning("low_relevance_filtered", RERANK_NAME, f"{noise_count} result(s) dropped below relevance threshold"))
    ranked_entry_idxs.sort(key=lambda idx: references.strong_match(entries[idx]), reverse=True)
    ranked_entry_idxs = source_quality.diversify_by_source_type(
        _diversify_ranked_entries(ranked_entry_idxs, entries), entries
    )[:num_results]
    return ranked_entry_idxs, entry_chunks, len(all_chunks), degraded, rerank_failed


async def _build_structured_search_results(
    *, ranked_entry_idxs: list[int], entries: list[dict], entry_chunks: dict[int, list[tuple[str, float]]],
) -> tuple[list[dict], list[str]]:
    ranked_normalized = [_normalize_url(entries[eidx]["url"]) for eidx in ranked_entry_idxs]
    seen_flags = await asyncio.gather(*(cache_module.seen_urls.contains(u) for u in ranked_normalized))
    structured_results: list[dict] = []
    for rank, (eidx, seen_recently) in enumerate(zip(ranked_entry_idxs, seen_flags), 1):
        top = entry_chunks.get(eidx, [])
        entry = entries[eidx]
        url = entry["url"]
        structured = {
            "rank": rank,
            "title": entry["title"],
            "url": url,
            "domain": _domain_from_url(url),
            "source_type": source_quality.source_type(url),
            "passages": [],
            "scraped": entry["scraped"],
            "seen_recently": seen_recently,
            "retrieval_source": entry.get("retrieval_source", "live_search"),
        }
        if entry.get("provider"):
            structured["provider"] = entry["provider"]
        if not top:
            structured["content"] = entry["content"]
        if entry.get("scraped") is False:
            structured["snippet"] = entry["content"]
        for idx, (chunk, score) in enumerate(top, 1):
            passage = {"citation": f"{rank}.{idx}", "text": chunk, "score": score}
            chunk_ref = (entry.get("chunk_refs") or {}).get(chunk)
            if chunk_ref:
                passage["chunk_id"] = chunk_ref["id"]
                passage["resource_uri"] = chunk_ref["uri"]
            structured["passages"].append(passage)
        if entry.get("document_id"):
            structured["document_id"] = entry["document_id"]
            structured["resource_uri"] = entry["resource_uri"]
        if top:
            structured["best_score"] = top[0][1]
        metadata = entry.get("metadata") or {}
        latest_date = metadata.get("date") if isinstance(metadata, dict) else None
        if latest_date:
            structured["latest_date"] = latest_date
        if metadata:
            structured["metadata"] = metadata
        structured_results.append(structured)
    return structured_results, ranked_normalized


async def _persist_search_memory(
    structured_results: list[dict], normalized_urls: list[str], entries: list[dict], *, index_semantic: bool = True,
) -> None:
    if not normalized_urls:
        return
    writes = [cache_module.seen_urls.set(url, 1) for url in normalized_urls]
    entries_by_url = {
        _normalize_url(entry.get("url", "")): entry for entry in entries
    }
    for result in structured_results:
        entry = entries_by_url.get(_normalize_url(result["url"]), {})
        content = entry.get("full_content") or entry.get("content")
        if result.get("scraped") and content:
            metadata = entry.get("metadata") or result.get("metadata") or {}
            writes.append(cache_module.page_memory_cache.set(_normalize_url(result["url"]), {
                "url": result["url"], "title": result["title"], "domain": result["domain"],
                "source_type": result.get("source_type"), "content": content,
                "metadata": metadata, "updated_at": int(time.time()),
            }))
            if index_semantic:
                writes.append(semantic.index_page(result["url"], result["title"], content, metadata))
    await asyncio.gather(*writes)


async def search_impl(
    query: str,
    num_results: int = 5,
    max_passages: int | None = None,
    max_chars_per_result: int | None = None,
    scrape_limit: int | None = None,
    source_types: list[str] | None = None,
    time_range: str | None = None,
    language: str | None = "en",
    include_domains: list[str] | None = None,
    exclude_domains: list[str] | None = None,
) -> dict:
    """Search the web, scrape top results, and return structured JSON ranked by relevance.

    Pipeline: federated discovery -> candidate rerank -> selective scrape ->
    chunk rerank -> formatted evidence. Scraped pages are split into paragraphs
    and reranked at the chunk level, so only query-relevant excerpts are returned.

    Candidate retrieval is intentionally broader than `num_results`; scraping
    remains bounded by the requested result count and MAX_SCRAPE. Results are backed by shared
    Valkey caches across requests.
    """
    query = _validate_query(query)
    request_id = uuid.uuid4().hex
    num_results = _validate_positive_int("num_results", num_results, maximum=MAX_RESULTS)
    time_range = _normalize_time_range(time_range)
    language = _coerce_optional_str(language)
    include_domains = _normalize_domains(include_domains, field_name="include_domains")
    exclude_domains = _normalize_domains(exclude_domains, field_name="exclude_domains")
    discovery_query, include_domains = _site_filter(query, include_domains)
    now = datetime.now(timezone.utc)
    discovery_query, inferred_window = query_window(discovery_query, now=now, zone=settings.search_timezone)
    search_backend = settings.search_mode
    headline_window = routing.headline_window(discovery_query) if search_backend == "federated" else None
    news_search = search_backend == "federated" and routing.is_news_query(discovery_query)
    time_range = time_range or (headline_window if not inferred_window else None)
    window = freshness_config.rolling_window(time_range, now) if time_range else inferred_window
    freshness_policy = freshness_config.policy_for(time_range, window=window, now=now)
    source_types = source_quality.normalize_source_types(source_types)
    older_headlines = bool(headline_window and window and window.includes_older_dates(now))
    scrape_budget = 0 if headline_window and not older_headlines else min(num_results, MAX_SCRAPE)
    if scrape_limit is not None:
        scrape_budget = min(scrape_budget, scrape_limit)
    max_passages = search_config.validate_optional_positive_int("max_passages", max_passages, maximum=8) or 2
    max_chars_per_result = search_config.validate_optional_positive_int(
        "max_chars_per_result", max_chars_per_result, maximum=8000
    ) or 1800
    started = time.monotonic()
    warnings: list[dict] = []
    degraded = False
    timings_ms = {
        "search": 0, "candidate_rerank": 0,
        "scrape": 0, "semantic": 0, "rerank": 0, "total": 0,
    }
    semantic_hits = 0
    date_filter = None
    intent_profile = intent_module.classify(discovery_query, time_range=time_range)
    search_queries = [discovery_query]
    candidate_budget = search_config.candidate_budget(num_results)
    news_next_actions = ["Use read with a publisher or article URL for more news coverage."]
    if older_headlines:
        news_next_actions = ["Try a publisher archive or an article URL from the requested dates."]

    search_started = time.monotonic()
    retrieval_steps: list[dict] = []
    unresponsive_engines: list = []
    if search_backend == "searxng":
        results, unresponsive_engines, search_warnings, search_degraded = await _collect_search_candidates(
            search_query=discovery_query if inferred_window else query, candidate_budget=candidate_budget,
            time_range=time_range, language=language,
            include_domains=include_domains, exclude_domains=exclude_domains, source_types=source_types,
            freshness_policy=freshness_policy, intent_name=intent_profile.name,
            requested_results=num_results, retrieval_steps=retrieval_steps,
        )
    else:
        results, retrieval_steps, search_warnings, search_degraded = await federation.collect(
            discovery_query, intent=intent_profile.name,
            language=language, time_range=time_range, include_domains=include_domains,
            exclude_domains=exclude_domains, source_types=source_types, candidate_budget=candidate_budget,
            requested=num_results, max_age=freshness_policy.search_max_age_seconds, date_window=window, now=now,
        )
    warnings.extend(search_warnings)
    degraded = degraded or search_degraded
    results = results[:candidate_budget]
    exact_reference = any(map(references.strong_match, results))

    for engine, reason in _dedup_unresponsive_engines(unresponsive_engines):
        detail = f"{engine}: {reason}" if reason else engine
        warnings.append(_warning("engine_unresponsive", "searxng", detail))

    timings_ms["search"] = int((time.monotonic() - search_started) * 1000)

    candidate_rank_degraded = False
    if not headline_window:
        outside_window = []
        if window:
            candidates = []
            ranking_time = datetime.now(timezone.utc)
            for result in results:
                published = window.parse_date(result.get("publishedDate") or result.get("published_date"))
                if published and not window.contains(published, ranking_time):
                    outside_window.append(result)
                else:
                    candidates.append(result)
            results = candidates
        candidate_rerank_started = time.monotonic()
        results, candidate_rank_degraded = await _rank_search_candidates(
            discovery_query, results, intent_profile, warnings,
        )
        results.extend(outside_window)
        timings_ms["candidate_rerank"] = int((time.monotonic() - candidate_rerank_started) * 1000)
        degraded = degraded or candidate_rank_degraded

    scrape_started = time.monotonic()
    reference_only = exact_reference and not window
    entries, to_scrape, scrape_warnings = await _scrape_search_entries(
        results, min(scrape_budget, 2) if reference_only else scrape_budget, freshness_policy,
        window=window, reference_only=reference_only, undated_only=bool(headline_window),
    )
    timings_ms["scrape"] = int((time.monotonic() - scrape_started) * 1000)
    warnings.extend(scrape_warnings)

    if not news_search and not exact_reference:
        semantic_started = time.monotonic()
        semantic_hits = await _merge_memory_entries(
            entries=entries, results=results, query=discovery_query,
            max_passages=max_passages, source_types=source_types,
            include_domains=include_domains, exclude_domains=exclude_domains,
            freshness_policy=freshness_policy,
        )
        timings_ms["semantic"] = int((time.monotonic() - semantic_started) * 1000)

    if not entries:
        response = _empty_search_response(
            request_id=request_id, query=query, window=window,
            include_domains=include_domains, exclude_domains=exclude_domains,
            num_results=num_results, scrape_budget=scrape_budget,
            max_passages=max_passages, max_chars_per_result=max_chars_per_result,
            search_queries=search_queries, source_types=source_types,
            degraded=degraded, warnings=warnings, timings_ms=timings_ms,
            started=started, intent_name=intent_profile.name,
            search_backend=search_backend, retrieval_steps=retrieval_steps,
        )
        if news_search:
            response["meta"]["next_actions"] = news_next_actions
        observability.observe_tool_response("search", response)
        log.info("request_id=%s query=%r results=0 degraded=%s", request_id, query, degraded)
        return _validated_response(models.SearchResponseModel, response)

    if window:
        entries, date_filter = freshness_config.filter_dated_entries(entries, window)
        if date_filter["excluded_undated"] or date_filter["excluded_outside_window"]:
            warnings.append(_warning(
                "date_filter_excluded", "freshness",
                f"Date window ({window.label}): excluded {date_filter['excluded_undated']} undated and "
                f"{date_filter['excluded_outside_window']} out-of-window sources; {len(entries)} eligible. "
                "An empty result set does not imply there are no recent sources on the web.",
            ))

    if headline_window:
        ranked_entry_idxs = list(range(min(num_results, len(entries))))
        entry_chunks, chunk_count, rank_degraded = {}, 0, False
    else:
        rerank_started = time.monotonic()
        ranked_entry_idxs, entry_chunks, chunk_count, rank_degraded, _ = await _rank_search_entries(
            query=discovery_query, entries=entries, max_passages=max_passages,
            max_chars_per_result=max_chars_per_result, num_results=num_results,
            warnings=warnings, intent_profile=intent_profile,
        )
        timings_ms["rerank"] = int((time.monotonic() - rerank_started) * 1000)
        degraded = degraded or rank_degraded

    structured_results, new_urls = await _build_structured_search_results(
        ranked_entry_idxs=ranked_entry_idxs,
        entries=entries,
        entry_chunks=entry_chunks,
    )
    if len(structured_results) >= num_results and search_degraded:
        degraded = candidate_rank_degraded or rank_degraded
    elif len(structured_results) < num_results and any(
        w.get("type") in {"search_failed", "provider_skipped", "scrape_failed"} for w in warnings
    ):
        degraded = True

    next_actions = evidence.next_actions(degraded, structured_results)
    if (headline_window and next_actions) or (news_search and not structured_results):
        next_actions = news_next_actions

    response = {
        "query": query,
        "time_range": window.label if window else None,
        "include_domains": include_domains,
        "exclude_domains": exclude_domains,
        "results": structured_results,
        "meta": {
            "request_id": request_id,
            "profile": "search",
            "intent": intent_profile.name,
            "candidate_pool_size": len(results),
            "date_filter": date_filter,
            "next_actions": next_actions,
            "num_results_requested": num_results,
            "num_results_returned": len(structured_results),
            "scrape_top": to_scrape,
            "max_passages": max_passages,
            "max_chars_per_result": max_chars_per_result,
            "search_queries": search_queries,
            "source_types": source_types,
            "search_backend": search_backend,
            "retrieval_steps": retrieval_steps,
            "reranker": {"name": RERANK_NAME, "model": RERANK_MODEL},
            "semantic_hits": semantic_hits,
            "degraded": degraded,
            "warnings": warnings,
            "timings_ms": {
                **timings_ms,
                "total": int((time.monotonic() - started) * 1000),
            },
        },
    }

    # --- persist to shared cache ---
    await _persist_search_memory(structured_results, new_urls, entries, index_semantic=not exact_reference)

    observability.observe_tool_response("search", response)
    log.info(
        "request_id=%s query=%r chunks=%d pages=%d semantic_hits=%d degraded=%s",
        request_id, query, chunk_count, len(entries), semantic_hits, degraded,
    )

    return _validated_response(models.SearchResponseModel, response)
