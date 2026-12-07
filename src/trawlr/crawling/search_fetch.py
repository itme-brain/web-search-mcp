"""Fetch the top search candidates within a page budget and persist their evidence."""

import asyncio
from collections import defaultdict
from datetime import datetime, timezone
from functools import partial

from trawlr.common import make_warning
from trawlr.config import freshness as freshness_config
from trawlr.config.settings import MAX_SCRAPE, MAX_CONTENT_CHARS, settings
from trawlr.discovery import references, sites
from trawlr.extraction import text_utils
from trawlr.http import urls as url_utils
from trawlr.http import validators
from trawlr.storage import cache as cache_module
from trawlr.storage import evidence as evidence_store
from trawlr.storage import pages


_SITE_PROVIDERS = {sites.SiteDirectory.name, references.ReferenceDocs.name}


_fetch_reference_page = partial(sites.scrape_site_page, check_robots=False)


async def scrape_entries(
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
                        await validators.ensure_public_url(result["url"])
                except (ValueError, TimeoutError):
                    return {"content": None, "metadata": {"diagnostic": "unsafe_or_unresolved_url"}}
            if provider in _SITE_PROVIDERS:
                reference = provider == references.ReferenceDocs.name
                policy = freshness_config.policy_for("day") if reference else freshness_policy
                return await pages.scrape_cached(
                    result["url"], cache_module.page_cache,
                    max_age_seconds=policy.page_max_age_seconds,
                    fetch_page=_fetch_reference_page if reference else sites.scrape_site_page,
                )
            return await pages.scrape_cached(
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
                warnings.append(make_warning("content_rejected", fetcher, f"{results[idx]['url']}: {diagnostic}"))
    to_scrape = len(scraped)
    for fetcher, failures in failed_fetches.items():
        if failures:
            warnings.append(make_warning("scrape_failed", fetcher, f"{failures} of {attempted_fetches[fetcher]} pages failed"))

    entries: list[dict] = []
    for i, result in enumerate(results):
        scrape = scraped.get(i, {})
        content = scrape.get("content")
        metadata = {k: v for k, v in (scrape.get("metadata") or {}).items() if k != "diagnostic"}
        if published[i] is not None:
            metadata["date"] = published[i]
        if version := result.get("reference_version"):
            metadata["reference_version"] = version
        raw = content[:MAX_CONTENT_CHARS] if content else None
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
    persisted_by_url = {url_utils.normalize_url(item["url"]): item for item in persisted}
    for entry in entries:
        manifest = persisted_by_url.get(url_utils.normalize_url(entry.get("url", "")))
        if not manifest:
            continue
        entry["document_id"] = manifest["id"]
        entry["resource_uri"] = manifest["uri"]
        chunks = text_utils.chunk_text(manifest["content"])
        entry["chunk_refs"] = {
            text: manifest["chunks"][idx] for idx, text in enumerate(chunks)
        }
    return entries, to_scrape, warnings
