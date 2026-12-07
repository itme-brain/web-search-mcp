from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import httpx
import pytest

from trawlr.extraction import documents
from trawlr.storage import cache as cache_module
from trawlr.extraction.providers import wikimedia
from tests.conftest import mock_transport, server_module
from trawlr.http import urls as url_utils


pytestmark = pytest.mark.usefixtures("searxng_mode")

PATCH_EXTRACT_URL_DOCUMENT = "trawlr.extraction.documents._extract_url_document"


class _FakePdfPage:
    def __init__(self, text: str):
        self.text = text

    def extract_text(self, **_kwargs):
        return self.text


class _FakePdfReader:
    def __init__(self, *_args, **_kwargs):
        self.pages = [
            _FakePdfPage("Production PDF extraction works."),
            _FakePdfPage("Self hosted search can read local papers."),
        ]
        self.metadata = SimpleNamespace(
            title="PDF Manual",
            author="Example Author",
            subject="PDF extraction test",
            creator=None,
            producer=None,
        )
        self.is_encrypted = False


@pytest.mark.asyncio
async def test_read_rejects_invalid_evidence_references():
    for target in ("", "notaurl"):
        with pytest.raises(ValueError, match="invalid evidence id"):
            await server_module.read.fn(target)


@pytest.mark.asyncio
async def test_extract_urls_single_url_returns_markdown():
    extract_mock = AsyncMock(return_value={
        "status": "unsupported",
        "url": "https://example.com/file.docx",
        "content_type": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        "file_type": "docx",
        "title": None,
        "content": "",
        "top_chunks": [],
        "cached": False,
        "error": "local docx extraction is not supported yet",
    })

    with patch("trawlr.extraction.documents.fetch_document", extract_mock):
        payload = await server_module.read.fn("https://example.com/file.docx")
    payload_text = payload.content[0].text

    assert "https://example.com/file.docx" in payload_text
    assert "Unsupported" in payload_text
    assert "local docx extraction is not supported" in payload_text


@pytest.mark.asyncio
async def test_single_extract_markdown_omits_redundant_success_header():
    extract_mock = AsyncMock(return_value={
        "status": "ok",
        "url": "https://example.com/page",
        "content_type": "text/html",
        "file_type": "html",
        "title": "Example Page",
        "content": "# Example\n\nUseful extracted content.",
        "total_chars": 28,
        "total_chunks": 3,
        "shown_chunk_ids": [0, 1, 2],
        "chunk_mode": "document",
        "top_chunks": [],
        "cached": False,
    })

    with patch("trawlr.extraction.documents.fetch_document", extract_mock):
        payload = await server_module.read.fn("https://example.com/page")

    payload_text = payload.content[0].text
    assert not payload_text.startswith("succeeded:")
    assert "[Example Page](https://example.com/page)" in payload_text


@pytest.mark.asyncio
async def test_fetch_document_extracts_pdf_text():
    with (
        patch("trawlr.extraction.documents._detect_file_type", AsyncMock(return_value=("pdf", "application/pdf"))),
        patch(
            "trawlr.extraction.pdf._download_document_bytes",
            AsyncMock(return_value=(b"%PDF fixture", "application/pdf", "https://example.com/manual.pdf")),
        ),
        patch("trawlr.extraction.pdf.PdfReader", _FakePdfReader),
    ):
        result = await documents.fetch_document("https://example.com/manual.pdf", cache_module.page_cache)

    assert result["status"] == "ok"
    assert result["file_type"] == "pdf"
    assert result["content_type"] == "application/pdf"
    assert result["title"] == "PDF Manual"
    assert "## Page 1" in result["content"]
    assert "Production PDF extraction works." in result["content"]
    assert result["metadata"]["page_count"] == 2
    assert result["metadata"]["author"] == "Example Author"


@pytest.mark.asyncio
async def test_fetch_document_cache_hit_preserves_pdf_metadata():
    await cache_module.page_cache.set("https://example.com/manual.pdf", {
        "status": "ok",
        "url": "https://example.com/manual.pdf",
        "content_type": "application/pdf",
        "file_type": "pdf",
        "title": "PDF Manual",
        "content": "Production PDF extraction works.",
        "total_chars": 32,
        "metadata": {"page_count": 1, "word_count": 4},
    })

    result = await documents.fetch_document("https://example.com/manual.pdf", cache_module.page_cache)

    assert result["cached"] is True
    assert result["status"] == "ok"
    assert result["file_type"] == "pdf"
    assert result["metadata"]["page_count"] == 1
    assert "Production PDF extraction works." in result["content"]


def test_parse_wikipedia_article_url_normalizes_article_target():
    article = wikimedia.parse_wikipedia_article_url(
        "https://en.wikipedia.org/wiki/Artificial_intelligence?oldformat=true#History",
    )

    assert article is not None
    assert article.api_url == "https://en.wikipedia.org/w/api.php"
    assert article.article_url == "https://en.wikipedia.org/wiki/Artificial_intelligence"
    assert article.title == "Artificial intelligence"
    assert article.language == "en"


def test_parse_wikipedia_article_url_rejects_non_articles():
    assert wikimedia.parse_wikipedia_article_url("https://example.com/wiki/Page") is None
    assert wikimedia.parse_wikipedia_article_url("https://en.wikipedia.org/w/api.php") is None


@pytest.mark.asyncio
async def test_fetch_document_prefers_wikimedia_api_before_type_detection():
    api_result = {
        "status": "ok",
        "url": "https://en.wikipedia.org/wiki/Artificial_intelligence",
        "content_type": "text/html",
        "file_type": "html",
        "title": "Artificial intelligence",
        "content": "# Artificial intelligence\n\nArtificial intelligence is useful text.",
        "total_chars": 64,
        "metadata": {"source": "wikimedia_api"},
    }

    with (
        patch("trawlr.extraction.documents.wikimedia.extract_document", AsyncMock(return_value=api_result)) as api_mock,
        patch("trawlr.extraction.documents._detect_file_type", AsyncMock(return_value=("unknown", None))) as detect_mock,
    ):
        result = await documents.fetch_document("https://en.wikipedia.org/wiki/Artificial_intelligence", cache_module.page_cache)

    api_mock.assert_awaited_once()
    detect_mock.assert_not_awaited()
    assert result["status"] == "ok"
    assert result["metadata"]["source"] == "wikimedia_api"
    assert result["file_type"] == "html"
    assert "Artificial intelligence is useful text." in result["content"]


@pytest.mark.asyncio
async def test_read_wikipedia_uses_action_api():
    class _FakeResponse:
        def raise_for_status(self):
            return None

        def json(self):
            return {
                "query": {
                    "pages": [{
                        "pageid": 123,
                        "title": "Artificial intelligence",
                        "fullurl": "https://en.wikipedia.org/wiki/Artificial_intelligence",
                        "extract": "Artificial intelligence is intelligence exhibited by machines.",
                    }],
                },
            }

    class _FakeClient:
        last_request = None

        def __init__(self, *args, **kwargs):
            self.headers = kwargs.get("headers") or {}

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def get(self, url, params=None):
            _FakeClient.last_request = (url, params, self.headers)
            return _FakeResponse()

    with patch("trawlr.extraction.providers.wikimedia.httpx.AsyncClient", _FakeClient):
        response = await server_module.read.fn("https://en.wikipedia.org/wiki/Artificial_intelligence")
        result = response.structured_content

    url, params, headers = _FakeClient.last_request
    assert url == "https://en.wikipedia.org/w/api.php"
    assert params["prop"] == "extracts|info"
    assert params["explaintext"] == "1"
    assert params["titles"] == "Artificial intelligence"
    assert "User-Agent" in headers
    assert result["status"] == "ok"
    assert result["title"] == "Artificial intelligence"
    assert result["metadata"]["source"] == "wikimedia_api"
    assert result["metadata"]["pageid"] == 123
    assert "Artificial intelligence is intelligence exhibited by machines." in result["content"]


def test_guess_file_type_supports_binary_and_text_formats():
    assert server_module.guess_file_type(
        "https://example.com/file.docx",
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    ) == "docx"
    assert server_module.guess_file_type(
        "https://example.com/slides.pptx",
        "application/vnd.openxmlformats-officedocument.presentationml.presentation",
    ) == "pptx"
    assert server_module.guess_file_type(
        "https://example.com/sheet.xlsx",
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    ) == "xlsx"
    assert server_module.guess_file_type("https://example.com/data.json", "application/json") == "json"
    assert server_module.guess_file_type("https://example.com/config.yaml", "application/yaml") == "yaml"
    assert server_module.guess_file_type("https://example.com/notes.txt", "text/plain; charset=utf-8") == "text"


@pytest.mark.asyncio
async def test_detect_file_type_prefers_head_content_type_when_specific():
    with (
        patch("trawlr.extraction.documents._head_content_type", AsyncMock(return_value="text/html")),
        patch("trawlr.extraction.documents._sniff_content_type", AsyncMock(return_value="application/pdf")),
    ):
        file_type, content_type = await server_module._detect_file_type("https://example.com/download")

    assert file_type == "html"
    assert content_type == "text/html"


@pytest.mark.asyncio
async def test_detect_file_type_falls_back_to_head_content_type():
    with (
        patch("trawlr.extraction.documents._sniff_content_type", AsyncMock(return_value=None)),
        patch("trawlr.extraction.documents._head_content_type", AsyncMock(return_value="text/plain; charset=utf-8")),
    ):
        file_type, content_type = await server_module._detect_file_type("https://example.com/notes")

    assert file_type == "text"
    assert content_type == "text/plain"


@pytest.mark.asyncio
async def test_detect_file_type_sniffs_when_head_is_generic():
    with (
        patch("trawlr.extraction.documents._head_content_type", AsyncMock(return_value="application/octet-stream")),
        patch("trawlr.extraction.documents._sniff_content_type", AsyncMock(return_value="application/pdf")),
    ):
        file_type, content_type = await server_module._detect_file_type("https://example.com/download")

    assert file_type == "pdf"
    assert content_type == "application/pdf"


@pytest.mark.asyncio
async def test_sniff_content_type_bails_when_range_is_ignored():
    def handler(request):
        return httpx.Response(200, headers={"content-length": "8"}, content=b"%PDF-1.7")

    with mock_transport(handler):
        assert await server_module._sniff_content_type("https://example.com/file.pdf") is None


@pytest.mark.asyncio
async def test_fetch_document_reports_unknown_types_unsupported_by_default():
    with patch("trawlr.extraction.documents._detect_file_type", AsyncMock(return_value=("unknown", "application/octet-stream"))):
        result = await documents.fetch_document("https://example.com/blob.bin", cache_module.page_cache)

    assert result["status"] == "unsupported"
    assert result["file_type"] == "unknown"
    assert "local unknown extraction" in result["error"]


# ---------------------------------------------------------------------------
# Chunk-aware extract presentation
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_failure_entries_get_short_ttl():
    """Rejected/failed page entries expire in FAILURE_TTL_S, not the
    default 3600s, so transient upstream issues recover quickly."""
    url = "https://example.com/failed"
    fake_scrape = AsyncMock(return_value={"content": None, "title": None, "metadata": {}})
    with patch("trawlr.storage.pages.scrape_page", fake_scrape):
        await server_module.scrape_cached(url, cache_module.page_cache)

    # Inspect the raw Valkey TTL on the key.
    normalized = url_utils.normalize_url(url)
    client = cache_module.get_client()
    ttl_seconds = await client.ttl(f"trawlr:page:{normalized}")
    assert 0 < ttl_seconds <= cache_module.FAILURE_TTL_S


@pytest.mark.asyncio
async def test_success_entries_get_default_ttl():
    """Successful page entries keep the full default TTL."""
    url = "https://example.com/success"
    content = (
        "# OK\n\nA useful page with enough content to clear the "
        "minimum word count floor applied at cache admission time "
        "so this entry becomes a full successful cache write."
    )
    fake_scrape = AsyncMock(return_value={"content": content, "title": "OK", "metadata": {}})
    with patch("trawlr.storage.pages.scrape_page", fake_scrape):
        await server_module.scrape_cached(url, cache_module.page_cache)

    normalized = url_utils.normalize_url(url)
    client = cache_module.get_client()
    ttl_seconds = await client.ttl(f"trawlr:page:{normalized}")
    assert ttl_seconds > cache_module.FAILURE_TTL_S
    # And under the page-cache default to account for any small elapsed time.
    assert ttl_seconds <= cache_module.PAGE_CACHE_TTL_S


@pytest.mark.asyncio
async def test_scrape_cache_rejects_under_length_floor():
    """Speculative scrape (search path) caches short content as a failure.

    CAPTCHA walls and 404 shells typically come back as <20-word
    responses. The cache treats these as misses so search doesn't
    surface them and extract doesn't thrash re-fetching them.
    """
    url = "https://captcha.example.com/blocked"
    fake_scrape = AsyncMock(return_value={
        "content": "Please verify you are human.",  # 5 words
        "title": "Access Blocked",
        "metadata": {},
    })
    with patch("trawlr.storage.pages.scrape_page", fake_scrape):
        envelope = await server_module.scrape_cached(url, cache_module.page_cache)

    # Short content rejected at write time → cached as failure.
    assert envelope["status"] == "error"
    assert envelope["content"] is None


@pytest.mark.asyncio
async def test_scrape_cache_rejects_login_wall():
    """Scrape returns the login wall UI rather than the post/article.

    Pages dense with `Log In` / `Forgot password` / `Create account`
    phrases are auth chrome, not content. Without this gate they score
    well at rerank (the post title still matches the query) and
    pollute search results — see the Facebook post case."""
    url = "https://www.facebook.com/groups/123/posts/456/"
    facebook_wall = (
        "Facebook\nLog In\nLog In\nForgot Account?\n"
        "Artificial intelligence, Machine learning, Deep learning\n"
        "Machine Learning Algorithms\n"
        "Email or phone number\nPassword\nLog In\n"
        "Forgot password?\nor\nCreate new account"
    )
    fake_scrape = AsyncMock(return_value={
        "content": facebook_wall, "title": "Facebook", "metadata": {},
    })
    with patch("trawlr.storage.pages.scrape_page", fake_scrape):
        envelope = await server_module.scrape_cached(url, cache_module.page_cache)

    assert envelope["status"] == "error"
    assert envelope["content"] is None


def test_is_login_wall_heuristic():
    wall = (
        "Log In\nForgot password?\nCreate new account\n"
        "Email or phone number\nPassword\nLog In"
    )
    assert server_module._is_login_wall(wall) is True
    # A real article that mentions login once or twice is not a wall.
    article = (
        "To sign up for the newsletter, enter your email. "
        + "Body content. " * 200  # pushes past the 400-word cap
    )
    assert server_module._is_login_wall(article) is False
    # Empty / None / no auth phrases at all.
    assert server_module._is_login_wall("") is False
    assert server_module._is_login_wall(None) is False
    assert server_module._is_login_wall("A short unrelated blurb.") is False


@pytest.mark.asyncio
async def test_content_hash_alias_collapses_duplicate_content_at_different_urls():
    """Two URLs with byte-identical content share one full entry.

    Writes the second URL as an alias; reads through the alias return
    the canonical's content.
    """
    content = (
        "# Canonical\n\nOne paragraph of genuinely useful content that "
        "clears the minimum word count floor applied at cache admission "
        "time so the entry becomes a full write and the dedup alias path "
        "through content_hash gets exercised by this test without hitting "
        "the speculative-admission rejection branch that we also test."
    )
    fake_scrape = AsyncMock(return_value={
        "content": content,
        "title": "Canonical",
        "metadata": {},
    })
    with patch("trawlr.storage.pages.scrape_page", fake_scrape):
        # First URL writes the canonical entry.
        await server_module.scrape_cached(
            "https://example.com/canonical", cache_module.page_cache,
        )
        # Second URL scrapes identical content.
        aliased = await server_module.scrape_cached(
            "https://example.com/mirror", cache_module.page_cache,
        )

    assert aliased["content"] == content

    # Raw Valkey peek: the alias entry is light, the canonical is full.
    raw_alias = await cache_module.page_cache.get(
        url_utils.normalize_url("https://example.com/mirror")
    )
    raw_canonical = await cache_module.page_cache.get(
        url_utils.normalize_url("https://example.com/canonical")
    )
    assert "alias" in raw_alias
    assert raw_alias["alias"] == url_utils.normalize_url("https://example.com/canonical")
    assert raw_canonical.get("content") == content

    # Dereferenced read returns the canonical content but keeps the
    # requested URL in the returned envelope.
    resolved = await server_module.page_get(
        "https://example.com/mirror", cache_module.page_cache,
    )
    assert resolved["content"] == content
    assert resolved["url"] == "https://example.com/mirror"


@pytest.mark.asyncio
async def test_dangling_alias_treated_as_miss():
    """If the canonical disappears, the alias returns None (re-scrape)."""
    content = (
        "# Page\n\nGenuine content body with at least enough prose to "
        "comfortably pass the cache admission floor used in the scrape "
        "path so we are exercising the happy-path aliasing logic and "
        "not the short-content rejection branch in this test scenario."
    )
    fake_scrape = AsyncMock(return_value={
        "content": content, "title": "T", "metadata": {},
    })
    with patch("trawlr.storage.pages.scrape_page", fake_scrape):
        await server_module.scrape_cached(
            "https://example.com/canonical", cache_module.page_cache,
        )
        await server_module.scrape_cached(
            "https://example.com/mirror", cache_module.page_cache,
        )

    # Simulate the canonical being evicted.
    await cache_module.page_cache.delete(
        url_utils.normalize_url("https://example.com/canonical")
    )

    resolved = await server_module.page_get(
        "https://example.com/mirror", cache_module.page_cache,
    )
    assert resolved is None


@pytest.mark.asyncio
async def test_read_sees_search_scrape_as_cache_hit():
    """Unified trawlr:page cache — search's scrape is a read cache hit.

    search_impl calls scrape_cached which writes the full page-envelope
    shape. read later reads that entry and must get cached=True,
    full content, and no re-scrape.
    """
    url = "https://docs.example.com/shared"
    # Populate via scrape_cached the way search_impl does.
    fake_scrape = AsyncMock(return_value={
        "content": "# Shared\n\nthis is the shared page body used by both the search path and the read path; it needs enough words to clear the cache admission floor for test purposes.",
        "title": "Shared",
        "metadata": {"word_count": 32},
    })
    with patch("trawlr.storage.pages.scrape_page", fake_scrape):
        envelope = await server_module.scrape_cached(url, cache_module.page_cache)

    assert envelope["_schema_version"] == 1
    assert envelope["status"] == "ok"
    assert envelope["file_type"] == "html"

    # Now extract_url_document on the same URL should hit the cache
    # without calling scrape_page or _detect_file_type again.
    extract_scrape = AsyncMock(side_effect=AssertionError("should not re-scrape"))
    extract_detect = AsyncMock(side_effect=AssertionError("should not re-detect"))
    with (
        patch("trawlr.storage.pages.scrape_page", extract_scrape),
        patch("trawlr.extraction.documents._detect_file_type", extract_detect),
    ):
        result = await documents.fetch_document(url, cache_module.page_cache)

    assert result["cached"] is True
    assert result["status"] == "ok"
    assert "shared page body" in result["content"]


@pytest.mark.asyncio
async def test_page_cache_collapses_url_variants():
    """www./trailing-slash variants must share one cache entry.

    Caching on raw URL strings means equivalent requests miss each other.
    Normalized-URL cache keys collapse them so search's scrape cache and
    a later read can share hits.
    """
    content = "Once cached, any variant of this URL should hit."
    # Pre-populate with the canonical form.
    canonical = "https://example.com/docs/page"
    await cache_module.page_cache.set(canonical, {
        "status": "ok",
        "url": canonical,
        "content_type": "text/html",
        "file_type": "html",
        "title": "Shared",
        "content": content,
        "total_chars": len(content),
    })

    variants = [
        "https://www.example.com/docs/page",
        "https://example.com/docs/page/",
        "https://example.com/docs/page?utm_source=nope",
    ]
    for variant in variants:
        result = await documents.fetch_document(variant, cache_module.page_cache)
        assert result["cached"] is True, f"variant missed cache: {variant!r}"
        assert result["title"] == "Shared"
