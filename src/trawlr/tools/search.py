"""Search tool: orchestrates discovery, ranking, fetching, and memory.

Pipeline: parse query -> discover candidates -> rerank candidates -> fetch top
pages -> merge retrieval memory -> rerank passages -> shape response -> persist.
Each stage lives with its operation (discovery/, ranking/, crawling/,
storage/, presentation/); this module only sequences them.
"""

import logging
import time
import uuid
from datetime import datetime, timezone

from trawlr import observability
from trawlr.common import dedup_unresponsive_engines, make_warning
from trawlr.config import freshness as freshness_config
from trawlr.config import routing
from trawlr.config import search as search_config
from trawlr.config.query_dates import query_window
from trawlr.config.settings import MAX_RESULTS, MAX_SCRAPE, RERANK_MODEL, settings
from trawlr.crawling import search_fetch
from trawlr.discovery import federation, references, searxng
from trawlr.discovery.query import site_filter
from trawlr.http import validators
from trawlr.presentation import models
from trawlr.presentation import search as search_results
from trawlr.ranking import evidence
from trawlr.ranking import intent as intent_module
from trawlr.ranking import search as search_ranking
from trawlr.ranking import source_quality
from trawlr.ranking.service import RERANK_NAME
from trawlr.storage import memory as search_memory

log = logging.getLogger("trawlr")


def _validated_response(model_cls, response: dict) -> dict:
    """Return a model-validated payload without inventing unset keys."""
    return models.dump_response(model_cls, response)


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
    query = validators.validate_query(query)
    request_id = uuid.uuid4().hex
    num_results = validators.validate_positive_int("num_results", num_results, maximum=MAX_RESULTS)
    time_range = validators.normalize_time_range(time_range)
    language = validators.coerce_optional_str(language)
    include_domains = validators.normalize_domains(include_domains, field_name="include_domains")
    exclude_domains = validators.normalize_domains(exclude_domains, field_name="exclude_domains")
    discovery_query, include_domains = site_filter(query, include_domains)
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
        results, unresponsive_engines, search_warnings, search_degraded = await searxng.collect_candidates(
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

    for engine, reason in dedup_unresponsive_engines(unresponsive_engines):
        detail = f"{engine}: {reason}" if reason else engine
        warnings.append(make_warning("engine_unresponsive", "searxng", detail))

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
        results, candidate_rank_degraded = await search_ranking.rank_candidates(
            discovery_query, results, intent_profile, warnings,
        )
        results.extend(outside_window)
        timings_ms["candidate_rerank"] = int((time.monotonic() - candidate_rerank_started) * 1000)
        degraded = degraded or candidate_rank_degraded

    scrape_started = time.monotonic()
    reference_only = exact_reference and not window
    entries, to_scrape, scrape_warnings = await search_fetch.scrape_entries(
        results, min(scrape_budget, 2) if reference_only else scrape_budget, freshness_policy,
        window=window, reference_only=reference_only, undated_only=bool(headline_window),
    )
    timings_ms["scrape"] = int((time.monotonic() - scrape_started) * 1000)
    warnings.extend(scrape_warnings)

    if not news_search and not exact_reference:
        semantic_started = time.monotonic()
        semantic_hits = await search_memory.merge_entries(
            entries=entries, results=results, query=discovery_query,
            max_passages=max_passages, source_types=source_types,
            include_domains=include_domains, exclude_domains=exclude_domains,
            freshness_policy=freshness_policy,
        )
        timings_ms["semantic"] = int((time.monotonic() - semantic_started) * 1000)

    if not entries:
        response = search_results.empty_response(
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
            warnings.append(make_warning(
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
        ranked_entry_idxs, entry_chunks, chunk_count, rank_degraded, _ = await search_ranking.rank_passages(
            query=discovery_query, entries=entries, max_passages=max_passages,
            max_chars_per_result=max_chars_per_result, num_results=num_results,
            warnings=warnings, intent_profile=intent_profile,
        )
        timings_ms["rerank"] = int((time.monotonic() - rerank_started) * 1000)
        degraded = degraded or rank_degraded

    structured_results, new_urls = await search_results.build_results(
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
    await search_memory.persist_results(structured_results, new_urls, entries, index_semantic=not exact_reference)

    observability.observe_tool_response("search", response)
    log.info(
        "request_id=%s query=%r chunks=%d pages=%d semantic_hits=%d degraded=%s",
        request_id, query, chunk_count, len(entries), semantic_hits, degraded,
    )

    return _validated_response(models.SearchResponseModel, response)
