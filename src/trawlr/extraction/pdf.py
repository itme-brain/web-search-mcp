"""PDF download and text extraction."""

from io import BytesIO


from trawlr.http import urls as url_utils
from trawlr.config.settings import MAX_PDF_BYTES, REQUEST_TIMEOUT, DOWNLOAD_CHUNK_BYTES
from trawlr.extraction.text_utils import WHITESPACE
from trawlr.extraction.file_types import content_type_without_charset
from trawlr.extraction.html import detect_language
from trawlr.http import policy as http_policy
from trawlr.http import public

PdfReader = None
def _clean_pdf_metadata_value(value) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _build_pdf_metadata(reader, content: str) -> dict:
    metadata: dict = {
        "page_count": len(reader.pages),
        "word_count": len(content.split()) if content else 0,
    }
    document_info = reader.metadata
    if document_info:
        for source_key, target_key in (
            ("title", "title"),
            ("author", "author"),
            ("subject", "description"),
            ("creator", "creator"),
            ("producer", "producer"),
        ):
            value = _clean_pdf_metadata_value(getattr(document_info, source_key, None))
            if value:
                metadata[target_key] = value
    language = detect_language(content)
    if language:
        metadata["language"] = language
    return {k: v for k, v in metadata.items() if v is not None}

async def _download_document_bytes(url: str, *, max_bytes: int) -> tuple[bytes, str | None, str]:
    """Fetch a bounded binary document into memory for local extraction."""
    async with public.open_stream(
        url, timeout=REQUEST_TIMEOUT, headers=http_policy.identity_headers(),
    ) as (resp, final_url):
        resp.raise_for_status()
        data = await public.read_bounded(resp, max_bytes=max_bytes, chunk_size=DOWNLOAD_CHUNK_BYTES)
        return data, content_type_without_charset(resp.headers.get("content-type")), final_url


def _get_pdf_reader_cls():
    """Import pypdf only when PDF extraction is actually used."""
    global PdfReader
    if PdfReader is None:
        from pypdf import PdfReader as _PdfReader
        PdfReader = _PdfReader
    return PdfReader


def _extract_pdf_markdown(reader) -> str:
    page_sections: list[str] = []
    for index, page in enumerate(reader.pages, start=1):
        try:
            page_text = page.extract_text(
                extraction_mode="layout",
                layout_mode_space_vertically=False,
            )
        except TypeError:
            page_text = page.extract_text()
        if not page_text:
            continue
        page_text = WHITESPACE.sub(" ", page_text).strip()
        if page_text:
            page_sections.append(f"## Page {index}\n\n{page_text}")
    return "\n\n".join(page_sections)


async def extract_pdf_document(url: str, content_type: str | None) -> dict:
    pdf_bytes, response_content_type, final_url = await _download_document_bytes(
        url, max_bytes=MAX_PDF_BYTES,
    )
    reader = _get_pdf_reader_cls()(BytesIO(pdf_bytes), strict=False)
    if reader.is_encrypted:
        try:
            decrypted = reader.decrypt("")
        except Exception:
            decrypted = 0
        if not decrypted:
            return {
                "status": "error",
                "url": url,
                "content_type": response_content_type or content_type or "application/pdf",
                "file_type": "pdf",
                "title": None,
                "content": "",
                "total_chars": 0,
                "metadata": {},
                "error": "encrypted pdf requires a password",
            }

    content = _extract_pdf_markdown(reader)
    if not content:
        return {
            "status": "error",
            "url": url,
            "content_type": response_content_type or content_type or "application/pdf",
            "file_type": "pdf",
            "title": None,
            "content": "",
            "total_chars": 0,
            "metadata": {"page_count": len(reader.pages)},
            "error": "no extractable text found in pdf",
        }

    metadata = _build_pdf_metadata(reader, content)
    if final_url and url_utils.normalize_url(final_url) != url_utils.normalize_url(url):
        metadata["final_url"] = final_url
    title = metadata.get("title")
    return {
        "status": "ok",
        "url": url,
        "content_type": response_content_type or content_type or "application/pdf",
        "file_type": "pdf",
        "title": title,
        "content": content,
        "total_chars": len(content),
        "metadata": metadata,
    }
