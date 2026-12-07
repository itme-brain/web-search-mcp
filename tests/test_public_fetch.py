"""SSRF regressions: every fetch hop must resolve to public address space."""

import gzip

import httpx
import pytest

from tests.conftest import PUBLIC_TEST_IP, mock_transport
from trawlr.crawling import operations
from trawlr.extraction import documents, pdf
from trawlr.http import public, validators
from trawlr.tools import evidence as evidence_tool


def _redirecting(location: str, *, body: bytes = b"hello"):
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if request.headers["host"] == "public.example":
            return httpx.Response(302, headers={"location": location})
        return httpx.Response(200, headers={"content-type": "text/plain"}, content=body)

    return handler, seen


@pytest.mark.asyncio
@pytest.mark.parametrize("location", [
    "http://169.254.169.254/latest/meta-data/",
    "http://127.0.0.1:8000/mcp",
    "http://localhost/",
])
async def test_text_fetch_refuses_redirect_to_literal_private_target(location):
    handler, seen = _redirecting(location)
    with mock_transport(handler), pytest.raises(validators.UnsafeTargetError):
        await documents._extract_text_document("https://public.example/notes.txt", "text")
    assert len(seen) == 1  # the private hop is never requested


@pytest.mark.asyncio
async def test_pdf_download_refuses_redirect_to_hostname_resolving_private(fake_dns):
    fake_dns["trawlr"] = "172.18.0.4"
    handler, seen = _redirecting("http://trawlr:8000/")
    with mock_transport(handler), pytest.raises(validators.UnsafeTargetError):
        await pdf._download_document_bytes("https://public.example/a.pdf", max_bytes=1024)
    assert len(seen) == 1


@pytest.mark.asyncio
async def test_read_reports_error_for_redirect_into_private_network(fake_dns):
    fake_dns["metadata.internal.example"] = "169.254.169.254"

    def handler(request):
        if request.method == "HEAD":
            return httpx.Response(200, headers={"content-type": "text/plain"})
        if request.headers["host"] == "public.example":
            return httpx.Response(301, headers={"location": "http://metadata.internal.example/"})
        return httpx.Response(200, content=b"SECRET")

    with mock_transport(handler):
        response = await evidence_tool.read_url_impl("https://public.example/redirect.txt")
    assert response["status"] == "error"
    assert "private or reserved target" in response["error"]
    assert "SECRET" not in str(response)


@pytest.mark.asyncio
async def test_public_redirects_are_followed_and_pinned(fake_dns):
    fake_dns["cdn.example"] = "8.8.4.4"
    handler, seen = _redirecting("https://cdn.example/notes.txt", body=b"public body")
    with mock_transport(handler):
        result = await documents._extract_text_document("https://public.example/notes.txt", "text")
    assert result["content"] == "public body"
    assert [r.url.host for r in seen] == [PUBLIC_TEST_IP, "8.8.4.4"]
    assert [r.headers["host"] for r in seen] == ["public.example", "cdn.example"]
    assert seen[1].extensions["sni_hostname"] == "cdn.example"


@pytest.mark.asyncio
async def test_text_download_is_size_capped(monkeypatch):
    monkeypatch.setattr(documents, "MAX_TEXT_BYTES", 16)

    def handler(request):
        return httpx.Response(200, headers={"content-type": "text/plain"}, content=b"x" * 64)

    with mock_transport(handler), pytest.raises(public.ResponseTooLarge):
        await documents._extract_text_document("https://public.example/huge.txt", "text")


@pytest.mark.asyncio
async def test_too_many_redirects():
    def handler(request):
        return httpx.Response(302, headers={"location": "https://public.example/loop"})

    with mock_transport(handler), pytest.raises(httpx.TooManyRedirects):
        async with public.open_stream("https://public.example/loop", timeout=5):
            pass


@pytest.mark.asyncio
async def test_crawl4ai_result_that_landed_on_private_target_is_discarded(monkeypatch):
    async def crawl_post(client, urls, **kwargs):
        return {"results": [{
            "url": urls[0], "redirected_url": "http://169.254.169.254/latest/meta-data/",
            "success": True, "markdown": "ami-id\ninstance-id\nSECRET",
        }]}

    monkeypatch.setattr(operations, "_crawl_post", crawl_post)
    result = await operations._scrape_impl("https://public.example/article")
    assert result["content"] is None
    assert result["metadata"]["diagnostic"] == "unsafe_target"


@pytest.mark.asyncio
async def test_crawl4ai_is_not_asked_to_fetch_private_targets(monkeypatch, fake_dns):
    fake_dns["valkey"] = "172.18.0.3"
    calls = []

    async def crawl_post(client, urls, **kwargs):
        calls.append(urls)
        return {"results": []}

    monkeypatch.setattr(operations, "_crawl_post", crawl_post)
    result = await operations._scrape_impl("http://valkey:6379/")
    assert result["metadata"]["diagnostic"] == "unsafe_target"
    assert calls == []


@pytest.mark.asyncio
async def test_gzip_text_is_decoded_once_with_declared_charset():
    body = gzip.compress("café".encode("latin-1"))

    def handler(request):
        return httpx.Response(200, headers={
            "content-type": "text/plain; charset=latin-1", "content-encoding": "gzip",
        }, content=body)

    with mock_transport(handler):
        result = await documents._extract_text_document("https://public.example/a.txt", "text")
    assert result["content"] == "café"
