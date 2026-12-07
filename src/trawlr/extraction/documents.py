"""Local and provider-backed document extraction."""

import logging
import mimetypes

import httpx
import magic

from trawlr.config.settings import (
    SNIFF_MAX_BYTES, HTTP_TIMEOUT, MAX_TEXT_BYTES, REQUEST_TIMEOUT,
)
from trawlr.crawling.operations import scrape_page
from trawlr.extraction.file_types import content_type_without_charset, guess_file_type
from trawlr.extraction.pdf import extract_pdf_document
from trawlr.extraction.providers import wayback, wikimedia
from trawlr.extraction.blocks import block_diagnostic
from trawlr.http import policy as http_policy
from trawlr.http import public, validators
from trawlr.storage.cache import KVCache
from trawlr.storage.pages import page_entry, page_get, page_set

log = logging.getLogger("trawlr")


async def _head_content_type(url: str) -> str | None:
    try:
        async with public.open_stream(
            url, method="HEAD", timeout=HTTP_TIMEOUT,
            headers=http_policy.browser_compatible_headers(),
        ) as (resp, _final_url):
            resp.raise_for_status()
            return resp.headers.get("content-type")
    except (httpx.HTTPError, ValueError):
        # An unsafe hop is rejected again by the extractor that fetches the body.
        return None


async def _sniff_content_type(url: str) -> str | None:
    try:
        async with public.open_stream(
            url, timeout=HTTP_TIMEOUT,
            headers={
                **http_policy.identity_headers(),
                "Range": f"bytes=0-{SNIFF_MAX_BYTES - 1}",
            },
        ) as (resp, _final_url):
            resp.raise_for_status()
            if resp.status_code != httpx.codes.PARTIAL_CONTENT:
                return None
            try:
                data = await public.read_bounded(resp, max_bytes=SNIFF_MAX_BYTES)
            except public.ResponseTooLarge:
                return None
        if not data:
            return None
        detected = magic.from_buffer(data, mime=True)
        return content_type_without_charset(detected)
    except (httpx.HTTPError, OSError, ValueError):
        return None


async def _detect_file_type(url: str) -> tuple[str, str | None]:
    header_content_type = await _head_content_type(url)
    content_type = content_type_without_charset(header_content_type)
    guessed_content_type = content_type_without_charset(mimetypes.guess_type(url)[0])
    if content_type in {None, "application/octet-stream"}:
        content_type = guessed_content_type or content_type
    if content_type in {None, "application/octet-stream"}:
        content_type = await _sniff_content_type(url) or content_type
    return guess_file_type(url, content_type), content_type


# ---------------------------------------------------------------------------
# Per-file-type extractors
# ---------------------------------------------------------------------------
_LOCAL_EXTRACT_TYPES = {"text", "markdown", "json", "yaml", "xml", "csv"}


def _unsupported_file_document(url: str, file_type: str, content_type: str | None) -> dict:
    return {
        "status": "unsupported",
        "url": url,
        "content_type": content_type,
        "file_type": file_type,
        "title": None,
        "content": "",
        "total_chars": 0,
        "metadata": {},
        "error": f"local {file_type} extraction is not supported yet",
    }


async def _extract_web_document(url: str) -> dict:
    result = await scrape_page(url)
    content = result["content"]
    diagnostic = block_diagnostic(content, title=result.get("title"))
    if not content or diagnostic:
        metadata = result.get("metadata") or {}
        if diagnostic:
            metadata = {**metadata, "diagnostic": diagnostic}
        return {
            "status": "error",
            "url": url,
            "content_type": "text/html",
            "file_type": "html",
            "title": None,
            "content": "",
            "total_chars": 0,
            "metadata": metadata,
            "error": metadata.get("error") or metadata.get("diagnostic") or "extraction failed",
        }
    return {
        "status": "ok",
        "url": url,
        "content_type": "text/html",
        "file_type": "html",
        "title": result.get("title"),
        "content": content,
        "total_chars": len(content),
        "metadata": result.get("metadata") or {},
    }


async def _extract_text_document(url: str, file_type: str) -> dict:
    async with public.open_stream(
        url, timeout=REQUEST_TIMEOUT,
        headers=http_policy.browser_compatible_headers(accept="text/plain,text/*;q=0.9,*/*;q=0.5"),
    ) as (resp, _final_url):
        resp.raise_for_status()
        body = await public.read_bounded(resp, max_bytes=MAX_TEXT_BYTES)
        # `body` is already content-decoded; apply only the declared charset.
        text = body.decode(resp.encoding or "utf-8", errors="replace")
        return {
            "status": "ok",
            "url": url,
            "content_type": content_type_without_charset(resp.headers.get("content-type"))
            or mimetypes.guess_type(url)[0]
            or "text/plain",
            "file_type": file_type,
            "title": None,
            "content": text,
            "total_chars": len(text),
            "metadata": {"word_count": len(text.split())} if text else {},
        }


def _error_document(url: str, file_type: str, content_type: str | None, error: str) -> dict:
    return {
        "status": "error",
        "url": url,
        "content_type": content_type,
        "file_type": file_type,
        "title": None,
        "content": "",
        "total_chars": 0,
        "metadata": {},
        "error": error,
    }


async def _extract(url: str) -> tuple[dict, bool]:
    """Detect the file type and extract `url`.

    Returns the document and whether an archived copy may stand in when it
    failed. Never for unsafe targets (a redirect or browser landing in private
    address space) or oversized bodies: an archive copy would not change those.
    """
    file_type = "unknown"
    content_type = None
    try:
        file_type, content_type = await _detect_file_type(url)
        if file_type == "html":
            document = await _extract_web_document(url)
            unsafe = (document.get("metadata") or {}).get("diagnostic") == "unsafe_target"
            return document, not unsafe
        if file_type == "pdf":
            return await extract_pdf_document(url, content_type), True
        if file_type in _LOCAL_EXTRACT_TYPES:
            return await _extract_text_document(url, file_type), True
        return _unsupported_file_document(url, file_type, content_type), False
    except Exception as exc:
        archivable = not isinstance(exc, (validators.UnsafeTargetError, public.ResponseTooLarge))
        return _error_document(url, file_type, content_type, str(exc)), archivable


async def fetch_archived_document(url: str, *, live_error: str | None) -> dict | None:
    """Return the Internet Archive's latest capture of `url`, labelled as archived.

    Archived copies are never written to the shared page cache, so later
    searches and reads still try the live page first.
    """
    try:
        snapshot = await wayback.closest_snapshot(url)
    except (httpx.HTTPError, ValueError) as exc:
        log.info("wayback lookup failed url=%s err=%s", url, exc)
        return None
    if snapshot is None:
        return None
    document, _ = await _extract(snapshot.raw_url)
    if document["status"] != "ok":
        log.info("wayback snapshot unreadable url=%s snapshot=%s", url, snapshot.view_url)
        return None
    metadata = {
        key: value for key, value in (document.get("metadata") or {}).items() if key != "final_url"
    }
    metadata.update(
        source="wayback", archived_at=snapshot.archived_at, archive_url=snapshot.view_url,
        live_error=(live_error or "")[:500] or None,
    )
    return {**document, "url": url, "metadata": metadata, "cached": False}


async def fetch_document(url: str, cache: KVCache) -> dict:
    """Fetch or reuse the complete cleaned document, falling back to an archived copy."""
    cached = await page_get(url, cache)
    if cached is not None:
        return {**cached, "cached": True}

    extracted = await wikimedia.extract_document(url)
    if extracted is None:
        extracted, archivable = await _extract(url)
        if extracted["status"] == "error" and archivable:
            live_error = extracted.get("error") or (extracted.get("metadata") or {}).get("diagnostic")
            if archived := await fetch_archived_document(url, live_error=live_error):
                return archived

    if extracted["status"] == "ok":
        # Cache successful local extracts so repeated calls do not
        # re-sniff/reclassify the same resource.
        raw = extracted.get("content", "")
        total_chars = extracted.get("total_chars", len(raw))
        cached_entry = page_entry(
            url=url,
            content=raw,
            title=extracted.get("title"),
            metadata=extracted.get("metadata") or {},
            content_type=extracted.get("content_type") or "text/html",
            file_type=extracted.get("file_type") or "html",
            status=extracted["status"],
        )
        # Preserve the upstream's total_chars (e.g. local text documents
        # that know their own length) rather than deriving from content.
        cached_entry["total_chars"] = total_chars
        await page_set(url, cached_entry, cache)
        extracted["total_chars"] = total_chars

    extracted.setdefault("total_chars", 0)
    return {**extracted, "cached": False}
