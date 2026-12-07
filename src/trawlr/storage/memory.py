"""Reuse previously read pages and track which search results were shown."""

import asyncio
from collections import defaultdict
import time

from trawlr.config.settings import CHUNK_GAP
from trawlr.http import urls as url_utils
from trawlr.ranking import source_quality
from trawlr.storage import cache as cache_module
from trawlr.storage import semantic


async def enrich_entries(entries: list[dict], *, query: str, max_passages: int) -> int:
    """Add stored passages only to URLs already found by discovery."""
    by_url = {url_utils.normalize_url(entry["url"]): entry for entry in entries}
    hits_by_url = defaultdict(list)
    for hit in await semantic.search(query):
        url = url_utils.normalize_url(hit["url"])
        if url in by_url and len(hits_by_url[url]) < max_passages:
            hits_by_url[url].append(hit)

    for url, hits in hits_by_url.items():
        entry = by_url[url]
        entry.update(
            content=CHUNK_GAP.join(hit["text"] for hit in hits),
            scraped=True,
            metadata={**(hits[0].get("metadata") or {}), **entry["metadata"]},
            retrieval_source="semantic_memory",
        )
    return len(hits_by_url)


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
