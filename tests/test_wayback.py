"""Archived copies stand in for pages that are blocked, broken, or gone."""

from unittest.mock import AsyncMock, patch

import httpx
import pytest

from tests.conftest import mock_transport
from trawlr import server
from trawlr.extraction import documents
from trawlr.extraction.providers import wayback
from trawlr.storage import cache as cache_module
from trawlr.storage.pages import page_get
from trawlr.tools import evidence as evidence_tool

LIVE = "https://news.example/story"
SNAPSHOT = wayback.Snapshot(
    raw_url=f"https://web.archive.org/web/20240102030405id_/{LIVE}",
    view_url=f"https://web.archive.org/web/20240102030405/{LIVE}",
    archived_at="2024-01-02T03:04:05+00:00",
)
ARCHIVED_BODY = "# Story\n\n" + "The archived article text survives in the Internet Archive. " * 12


def _scrape(*, live: dict):
    async def scrape(url):
        if url.startswith("https://web.archive.org/"):
            return {"content": ARCHIVED_BODY, "title": "Story", "metadata": {"final_url": url}}
        return live
    return scrape


BLOCKED = {"content": None, "title": None, "metadata": {"diagnostic": "access_denied", "http_status": 403}}


@pytest.mark.asyncio
async def test_closest_snapshot_parses_availability_response():
    def handler(request):
        assert request.headers["host"] == "archive.org"
        return httpx.Response(200, json={"archived_snapshots": {"closest": {
            "available": True, "status": "200", "timestamp": "20240102030405",
            "url": f"http://web.archive.org/web/20240102030405/{LIVE}",
        }}})

    with mock_transport(handler):
        snapshot = await wayback.closest_snapshot(LIVE)
    assert snapshot == SNAPSHOT


@pytest.mark.asyncio
@pytest.mark.parametrize("payload", [
    {"archived_snapshots": {}},
    {"archived_snapshots": {"closest": {"available": True, "status": "404", "timestamp": "20240102030405"}}},
    {"archived_snapshots": {"closest": {"available": True, "status": "200", "timestamp": "2024"}}},
])
async def test_closest_snapshot_ignores_missing_or_failed_captures(payload):
    with mock_transport(lambda request: httpx.Response(200, json=payload)):
        assert await wayback.closest_snapshot(LIVE) is None


@pytest.mark.asyncio
async def test_blocked_page_falls_back_to_labelled_archive_without_caching_it():
    with (
        patch("trawlr.extraction.documents._detect_file_type", AsyncMock(return_value=("html", "text/html"))),
        patch("trawlr.extraction.documents.scrape_page", _scrape(live=BLOCKED)),
        patch("trawlr.extraction.providers.wayback.closest_snapshot", AsyncMock(return_value=SNAPSHOT)),
    ):
        document = await documents.fetch_document(LIVE, cache_module.page_cache)

    assert document["status"] == "ok"
    assert document["url"] == LIVE
    assert "archived article text" in document["content"]
    metadata = document["metadata"]
    assert metadata["source"] == "wayback"
    assert metadata["archived_at"] == SNAPSHOT.archived_at
    assert metadata["archive_url"] == SNAPSHOT.view_url
    assert metadata["live_error"]
    assert "final_url" not in metadata
    # The snapshot must not pose as the live page for later searches or reads.
    assert await page_get(LIVE, cache_module.page_cache) is None


@pytest.mark.asyncio
async def test_no_archive_fallback_when_browser_landed_on_private_target():
    unsafe = {"content": None, "title": None, "metadata": {"diagnostic": "unsafe_target", "error": "private"}}
    lookup = AsyncMock(return_value=SNAPSHOT)
    with (
        patch("trawlr.extraction.documents._detect_file_type", AsyncMock(return_value=("html", "text/html"))),
        patch("trawlr.extraction.documents.scrape_page", _scrape(live=unsafe)),
        patch("trawlr.extraction.providers.wayback.closest_snapshot", lookup),
    ):
        document = await documents.fetch_document(LIVE, cache_module.page_cache)
    assert document["status"] == "error"
    lookup.assert_not_awaited()


@pytest.mark.asyncio
async def test_live_error_is_returned_when_archive_has_no_copy():
    with (
        patch("trawlr.extraction.documents._detect_file_type", AsyncMock(return_value=("html", "text/html"))),
        patch("trawlr.extraction.documents.scrape_page", _scrape(live=BLOCKED)),
        patch("trawlr.extraction.providers.wayback.closest_snapshot", AsyncMock(return_value=None)),
    ):
        document = await documents.fetch_document(LIVE, cache_module.page_cache)
    assert document["status"] == "error"
    assert (document.get("metadata") or {}).get("source") != "wayback"


@pytest.mark.asyncio
async def test_read_of_dead_domain_uses_archive_and_labels_it(fake_dns):
    fake_dns["news.example"] = OSError("NXDOMAIN")
    with (
        patch("trawlr.extraction.documents._detect_file_type", AsyncMock(return_value=("html", "text/html"))),
        patch("trawlr.extraction.documents.scrape_page", _scrape(live=BLOCKED)),
        patch("trawlr.extraction.providers.wayback.closest_snapshot", AsyncMock(return_value=SNAPSHOT)),
    ):
        response = await evidence_tool.read_url_impl(LIVE)
        tool_result = await server.read.fn(LIVE)

    assert response["status"] == "ok"
    assert response["metadata"]["source"] == "wayback"
    assert "could not resolve host" in response["metadata"]["live_error"]
    text = tool_result.content[0].text
    assert "Archived copy captured 2024-01-02 by the Internet Archive" in text
    assert SNAPSHOT.view_url in text


@pytest.mark.asyncio
async def test_read_of_dead_domain_without_archive_still_fails_closed(fake_dns):
    fake_dns["news.example"] = OSError("NXDOMAIN")
    with (
        patch("trawlr.extraction.providers.wayback.closest_snapshot", AsyncMock(return_value=None)),
        pytest.raises(ValueError, match="could not resolve host"),
    ):
        await evidence_tool.read_url_impl(LIVE)
