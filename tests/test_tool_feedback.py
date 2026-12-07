"""Regressions for real model feedback: strict dates and honest failure signals."""
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock

import pytest

from tests.conftest import make_search_results
from trawlr.config.freshness import filter_dated_entries
from trawlr.crawling import operations
from trawlr.extraction.blocks import block_diagnostic
from trawlr.presentation.formatters import format_search_results
from trawlr.storage import cache
from trawlr.tools import search
from trawlr.tools import evidence as evidence_tool
from trawlr.discovery import searxng


BLOCK = "# Sorry, you have been blocked\nYou are unable to access example.com. Cloudflare Ray ID: abc123. Performance & security by Cloudflare."


def test_strict_date_window_excludes_old_unknown_and_future_sources():
    now = datetime(2026, 10, 16, 12, tzinfo=timezone.utc)
    entries = [{"url": name, "metadata": {"date": value}} for name, value in [
        ("recent", "2026-10-16T10:00:00+02:00"), ("old", "2024-01-01"),
        ("future", "2026-11-01"), ("unknown", None), ("invalid", "yesterday maybe"),
        ("rfc822", "Thu, 15 Oct 2026 12:00:00 GMT"),
    ]]
    eligible, report = filter_dated_entries(entries, "week", now=now)
    assert [e["url"] for e in eligible] == ["recent", "rfc822"]
    assert report["excluded_undated"] == report["excluded_outside_window"] == 2


@pytest.mark.asyncio
async def test_dated_search_filters_partial_results_from_searxng(monkeypatch):
    now = datetime.now(timezone.utc)
    payload = make_search_results([f"https://source{i}.example/doc" for i in range(4)])
    for item, date in zip(payload["results"], [now - timedelta(hours=1), now - timedelta(days=100), None, now + timedelta(days=3)]):
        item["publishedDate"] = date.isoformat() if date else None
    payload["unresponsive_engines"] = [["example engine", "CAPTCHA"]]
    upstream = AsyncMock(return_value=payload)
    monkeypatch.setattr(searxng, "search", upstream)
    result = await search.search_impl("latest Python announcement", num_results=1, time_range="week")
    assert [r["url"] for r in result["results"]] == ["https://source0.example/doc"]
    upstream.assert_awaited_once()
    assert upstream.call_args.kwargs["time_range"] == "week"
    assert result["meta"]["date_filter"]["policy"] == "strict"
    assert not result["meta"]["degraded"]
    assert any(warning["type"] == "engine_unresponsive" for warning in result["meta"]["warnings"])


@pytest.mark.asyncio
async def test_underfilled_engine_failure_is_reported_without_another_request(monkeypatch):
    upstream = AsyncMock(return_value=make_search_results(
        ["https://docs.example/a"], unresponsive_engines=[["example engine", "rate limited"]],
    ))
    monkeypatch.setattr(searxng, "search", upstream)
    result = await search.search_impl("Python asyncio documentation", num_results=3)
    upstream.assert_awaited_once()
    assert len(result["results"]) == 1
    assert result["meta"]["degraded"]


@pytest.mark.asyncio
async def test_cloudflare_http200_shell_is_not_a_document(monkeypatch):
    monkeypatch.setattr(operations, "_crawl_post", AsyncMock(return_value={"results": [{
        "success": True, "status_code": 200, "markdown": BLOCK,
    }]}))
    result = await operations._scrape_impl("https://blocked.example/a")
    assert result["content"] is None
    assert result["metadata"]["diagnostic"] == "cloudflare_challenge"


@pytest.mark.asyncio
@pytest.mark.parametrize("status", ["ok", "error"])
async def test_cached_cloudflare_body_never_appears_as_content_or_error_none(status):
    url = "https://blocked.example/cached"
    await cache.page_cache.set(url, {"status": status, "url": url, "content": BLOCK,
                                    "title": "Attention Required! | Cloudflare", "metadata": {}, "error": None})
    result = await evidence_tool.read_url_impl(url)
    assert result["status"] == "error"
    assert result["content"] == ""
    assert result["error"]
    assert "Cloudflare Ray ID" not in str(result)


def test_articles_about_cloudflare_are_not_rejected():
    assert block_diagnostic("Cloudflare troubleshooting guide. Example errors contain Cloudflare Ray ID and say 'Sorry, you have been blocked'. " * 20,
                            title="Cloudflare troubleshooting guide") is None


def test_search_passages_from_snippets_are_labelled_as_snippets():
    text = format_search_results({"query": "test", "meta": {}, "results": [{
        "title": "Article", "url": "https://example.com", "rank": 1,
        "scraped": False, "passages": [{"text": "Search snippet evidence", "citation": "1.1"}],
    }]})
    assert "snippet" in text
    assert "scraped" not in text
