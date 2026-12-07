"""Shape ranked search evidence into the structured search response."""

import asyncio
import time

from trawlr.common import make_warning
from trawlr.config import freshness as freshness_config
from trawlr.config.settings import RERANK_MODEL
from trawlr.http import urls as url_utils
from trawlr.ranking import source_quality
from trawlr.ranking.service import RERANK_NAME
from trawlr.storage import cache as cache_module


def discovery_entries(results: list[dict]) -> list[dict]:
    entries = []
    for result in results:
        metadata = {}
        if date := freshness_config.normalized_source_date(result.get("publishedDate") or result.get("published_date")):
            metadata["date"] = date
        if version := result.get("reference_version"):
            metadata["reference_version"] = version
        entries.append({
            "title": result.get("title") or result.get("url", ""),
            "url": result.get("url", ""),
            "content": result.get("content") or "",
            "scraped": False,
            "metadata": metadata,
            **({"reference_match": result["reference_match"]} if "reference_match" in result else {}),
            **({"provider": result["provider"]} if result.get("provider") else {}),
        })
    return entries


def empty_response(
    *, request_id: str, query: str, window: freshness_config.DateWindow | None,
    include_domains: list[str] | None, exclude_domains: list[str] | None,
    num_results: int, max_passages: int,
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
            "scrape_top": 0,
            "max_passages": max_passages,
            "max_chars_per_result": max_chars_per_result,
            "search_queries": search_queries,
            "source_types": source_types,
            "search_backend": search_backend,
            "retrieval_steps": retrieval_steps,
            "reranker": {"name": RERANK_NAME, "model": RERANK_MODEL},
            "semantic_hits": 0,
            "degraded": degraded,
            "warnings": warnings or [make_warning("no_results", search_backend, query)],
            "timings_ms": {**timings_ms, "total": int((time.monotonic() - started) * 1000)},
        },
    }


async def build_results(
    *, ranked_entry_idxs: list[int], entries: list[dict], entry_chunks: dict[int, list[tuple[str, float]]],
) -> tuple[list[dict], list[str]]:
    ranked_normalized = [url_utils.normalize_url(entries[eidx]["url"]) for eidx in ranked_entry_idxs]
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
            "domain": url_utils.domain_from_url(url),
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
