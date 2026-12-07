"""Shared result deduplication, filtering, and warning helpers."""

from collections import defaultdict

from rapidfuzz import fuzz

from trawlr.config.settings import _TITLE_DEDUP_THRESHOLD
from trawlr.http import urls, validators


def _warning(error_type: str, source: str, detail: str) -> dict:
    """Create a structured warning dict for programmatic error handling."""
    return {"type": error_type, "source": source, "detail": detail}


def _dedup_unresponsive_engines(entries: list) -> list[tuple[str, str]]:
    """Normalize SearXNG's unresponsive_engines shapes and dedup by (engine, reason).

    SearXNG ships entries as `[engine_name, error_string]` lists; some
    integrations wrap them as dicts. Return a deduped list of
    `(engine, reason)` tuples in insertion order, dropping empty engine names.
    """
    seen: set[tuple[str, str]] = set()
    out: list[tuple[str, str]] = []
    for entry in entries:
        if isinstance(entry, (list, tuple)) and entry:
            engine = str(entry[0])
            reason = str(entry[1]) if len(entry) > 1 else ""
        elif isinstance(entry, dict):
            engine = str(entry.get("name") or entry.get("engine") or "")
            reason = str(entry.get("error") or entry.get("reason") or "")
        else:
            continue
        if not engine:
            continue
        key = (engine, reason)
        if key in seen:
            continue
        seen.add(key)
        out.append(key)
    return out


# ---------------------------------------------------------------------------
# Result shaping
# ---------------------------------------------------------------------------


def _dedup_results(results: list[dict]) -> list[dict]:
    seen_urls: set[str] = set()
    seen_titles: dict[str, list[str]] = defaultdict(list)
    deduped: list[dict] = []
    for r in results:
        norm = urls.normalize_url(r.get("url", ""))
        domain = urls.domain_from_url(r.get("url", "")).lower()
        title = urls.normalize_title(r.get("title", ""))
        if norm in seen_urls:
            continue
        if title and any(fuzz.ratio(title, seen) >= _TITLE_DEDUP_THRESHOLD for seen in seen_titles[domain]):
            continue
        seen_urls.add(norm)
        if title:
            seen_titles[domain].append(title)
        deduped.append(r)
    return deduped


def _diversify_ranked_entries(ranked_entry_idxs: list[int], entries: list[dict]) -> list[int]:
    """Interleave domains so the top results are not monopolized by one source."""
    by_domain: dict[str, list[int]] = defaultdict(list)
    domain_order: list[str] = []
    for eidx in ranked_entry_idxs:
        domain = urls.domain_from_url(entries[eidx]["url"]).lower() or entries[eidx]["url"]
        if domain not in by_domain:
            domain_order.append(domain)
        by_domain[domain].append(eidx)

    diversified: list[int] = []
    while by_domain:
        next_round: list[str] = []
        for domain in domain_order:
            queue = by_domain.get(domain)
            if not queue:
                continue
            diversified.append(queue.pop(0))
            if queue:
                next_round.append(domain)
            else:
                by_domain.pop(domain, None)
        domain_order = next_round
    return diversified


def _filter_results_by_domain(
    results: list[dict],
    include_domains: list[str],
    exclude_domains: list[str],
) -> list[dict]:
    filtered: list[dict] = []
    for result in results:
        host = urls.canonical_hostname(urls.domain_from_url(result.get("url", "")))
        if include_domains and not validators.match_domain(host, include_domains):
            continue
        if exclude_domains and validators.match_domain(host, exclude_domains):
            continue
        filtered.append(result)
    return filtered
