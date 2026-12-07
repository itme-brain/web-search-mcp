"""Targeted expansion for durable document and chunk evidence handles."""

import asyncio
import logging
import time

from trawlr import observability
from trawlr.extraction import text_utils
from trawlr.http import validators
from trawlr.extraction import documents
from trawlr.presentation import models
from trawlr.storage import cache
from trawlr.storage import evidence as evidence_store
from trawlr.storage import memory

log = logging.getLogger(__name__)


async def read_evidence_impl(
    reference: str,
    *,
    chunk_start: int | None = None,
    max_chunks: int | None = None,
) -> dict:
    if chunk_start is not None and chunk_start < 0:
        raise ValueError("chunk_start must be non-negative")
    if max_chunks is not None and not 1 <= max_chunks <= 10:
        raise ValueError("max_chunks must be between 1 and 10")

    record = await evidence_store.resolve(reference)
    return await _read_record(record, reference, chunk_start=chunk_start, max_chunks=max_chunks)


async def read_url_impl(url: str, *, chunk_start: int | None = None) -> dict:
    """Open a URL and return the first window of its cached document snapshot."""
    if chunk_start is not None and chunk_start < 0:
        raise ValueError("chunk_start must be non-negative")
    url = validators.validate_urls([url], maximum=1)[0]
    started = time.monotonic()
    try:
        await validators.ensure_public_url(url)
    except validators.UnresolvableHostError as exc:
        # A host with no DNS answer is often a dead site; the archive may still have it.
        document = await documents.fetch_archived_document(url, live_error=str(exc))
        if document is None:
            raise
    else:
        document = await documents.fetch_document(url, cache.page_cache)
    if document["status"] == "ok":
        content = document["content"]
        metadata = document.get("metadata") or {}
        chunks = text_utils.chunk_text(content)
        record = await evidence_store.persist_document(
            url=url, title=document.get("title"), content=content,
            metadata=metadata, chunks=chunks,
        )
        if not document.get("cached") and metadata.get("source") != "wayback":
            try:
                await memory.remember_document(url=url, title=document.get("title"), content=content, metadata=metadata)
            except Exception as exc:
                log.warning("Could not remember read document url=%s error=%s", url, exc)
        response = await _read_record(
            record, url, chunk_start=chunk_start, max_chunks=None, chunk_texts=chunks,
            cached=document.get("cached", False),
        )
    else:
        response = models.dump_response(models.EvidenceReadResponseModel, {
            "status": document["status"], "reference": url, "url": url,
            "kind": "document", "title": document.get("title"), "content": "",
            "error": document.get("error"), "metadata": document.get("metadata") or None,
            "cached": document.get("cached", False),
        })
    observability.observe_tool_response("read", {
        "meta": {"degraded": response["status"] != "ok", "timings_ms": {
            "total": round((time.monotonic() - started) * 1000),
        }},
    })
    return response


async def _read_record(
    record: dict, reference: str, *, chunk_start: int | None, max_chunks: int | None,
    chunk_texts: list[str] | None = None, cached: bool = True,
) -> dict:
    is_document = record["kind"] == "document"
    if not is_document and (chunk_start is not None or max_chunks is not None):
        raise ValueError("chunk_start and max_chunks apply only to document references")

    document_id = record["id"] if is_document else record["document_id"]
    resource_uri = (
        evidence_store.document_uri(record["id"])
        if is_document else evidence_store.chunk_uri(record["id"])
    )
    content = record["content"] if is_document else record["text"]
    chunk_resource_uris: list[str] = []
    resolved_start: int | None = None
    chunks_returned: int | None = None
    total_chunks: int | None = None
    next_chunk_start: int | None = None
    truncated = False

    if is_document:
        chunks = record.get("chunks", [])
        total_chunks = len(chunks)
        resolved_start = chunk_start or 0
        limit = max_chunks or 3
        if resolved_start >= total_chunks and (total_chunks or resolved_start):
            raise ValueError(f"chunk_start must be less than total_chunks ({total_chunks})")
        selected = chunks[resolved_start:resolved_start + limit]
        if chunk_texts is not None:
            content = "\n\n".join(chunk_texts[resolved_start:resolved_start + limit])
        elif selected:
            chunk_records = await asyncio.gather(
                *(evidence_store.get_chunk(spec["id"]) for spec in selected),
            )
            if any(item is None for item in chunk_records):
                raise ValueError("one or more evidence chunks are missing or expired")
            content = "\n\n".join(item["text"] for item in chunk_records)
        chunk_resource_uris = [evidence_store.chunk_uri(spec["id"]) for spec in selected]
        chunks_returned = len(selected)
        end = resolved_start + chunks_returned
        next_chunk_start = end if end < total_chunks else None
        truncated = resolved_start > 0 or next_chunk_start is not None

    payload = {
        "reference": reference,
        "status": "ok",
        "cached": cached,
        "metadata": record.get("metadata") or None,
        "kind": record["kind"],
        "document_id": document_id,
        "chunk_id": None if is_document else record["id"],
        "url": record["url"],
        "title": record.get("title"),
        "content": content,
        "resource_uri": resource_uri if cache.EVIDENCE_TTL_S else None,
        "chunk_start": resolved_start,
        "chunks_returned": chunks_returned,
        "total_chunks": total_chunks,
        "next_chunk_start": next_chunk_start,
        "truncated": truncated,
        "chunk_resource_uris": chunk_resource_uris if cache.EVIDENCE_TTL_S else [],
    }
    return models.dump_response(models.EvidenceReadResponseModel, payload)
