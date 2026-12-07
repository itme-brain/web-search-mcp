"""Rerank search candidates and the passages extracted from fetched pages."""

from collections import defaultdict
import logging

from trawlr.common import diversify_ranked_entries, make_warning
from trawlr.config.settings import MIN_RELEVANCE_SCORE
from trawlr.discovery import references
from trawlr.extraction import text_utils
from trawlr.http import urls
from trawlr.ranking import evidence
from trawlr.ranking import intent as intent_module
from trawlr.ranking import service as ranking_service
from trawlr.ranking import source_quality
from trawlr.ranking.service import RERANK_NAME

log = logging.getLogger("trawlr")


async def has_candidate_coverage(
    query: str, results: list[dict], *, minimum: int, domain_limit: int,
) -> bool:
    """Check whether relevant snippets cover the requested count and domains."""
    if len(results) < minimum:
        return False
    documents = ["\n".join((result.get("title", ""), result.get("content", ""))) for result in results]
    try:
        scores = await ranking_service.rerank_scored(query, documents)
    except Exception:
        return False
    relevant = [results[index] for index, score in scores if score >= MIN_RELEVANCE_SCORE]
    domains = {urls.domain_from_url(result.get("url", "")) for result in relevant}
    return len(relevant) >= minimum and len(domains) >= domain_limit


async def rank_candidates(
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
        scored = await ranking_service.rerank_scored(query, documents)
    except Exception as exc:
        log.warning("candidate rerank failed query=%r err=%s", query, exc)
        warnings.append(make_warning("candidate_rerank_failed", RERANK_NAME, str(exc)))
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
        diversify_ranked_entries(ranked, entries), entries,
    )
    return [results[idx] for idx in ranked], False


async def rank_passages(
    *, query: str, entries: list[dict], max_passages: int,
    max_chars_per_result: int, num_results: int, warnings: list[dict],
    intent_profile: intent_module.IntentProfile,
) -> tuple[list[int], dict[int, list[tuple[str, float]]], int, bool, bool]:
    """Chunk, rerank, filter, and diversify entries."""
    all_chunks: list[str] = []
    chunk_to_entry: list[int] = []
    for i, entry in enumerate(entries):
        chunks = text_utils.chunk_text(entry["content"]) if entry["scraped"] and entry["content"] else ([entry["content"]] if entry["content"] else [])
        for chunk in chunks:
            all_chunks.append(chunk)
            chunk_to_entry.append(i)
    all_chunks, chunk_to_entry = text_utils.dedup_chunks(all_chunks, chunk_to_entry)
    documents = [
        f"{entries[index]['title']}\n{chunk}"
        if entries[index].get("provider") and not entries[index]["scraped"] else chunk
        for chunk, index in zip(all_chunks, chunk_to_entry)
    ]

    rerank_failed = False
    degraded = False
    try:
        scored = await ranking_service.rerank_scored(query, documents)
    except Exception as exc:
        log.warning("rerank failed query=%r err=%s", query, exc)
        warnings.append(make_warning("rerank_failed", RERANK_NAME, str(exc)))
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
            if score is not None and score < MIN_RELEVANCE_SCORE and not references.strong_match(entries[eidx]):
                noise_count += 1
                continue
            filtered_idxs.append(eidx)
        ranked_entry_idxs = filtered_idxs
        if noise_count:
            warnings.append(make_warning("low_relevance_filtered", RERANK_NAME, f"{noise_count} result(s) dropped below relevance threshold"))
    ranked_entry_idxs.sort(key=lambda idx: references.strong_match(entries[idx]), reverse=True)
    ranked_entry_idxs = source_quality.diversify_by_source_type(
        diversify_ranked_entries(ranked_entry_idxs, entries), entries
    )[:num_results]
    return ranked_entry_idxs, entry_chunks, len(all_chunks), degraded, rerank_failed
