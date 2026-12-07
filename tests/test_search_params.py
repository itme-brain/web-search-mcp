from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

from tests.conftest import URLS_A, make_search_results
from trawlr.discovery import searxng
from trawlr.http import validators
from trawlr import common
from trawlr.tools import search as search_tool


PATCH_SEARCH = "trawlr.discovery.searxng.search"
PATCH_SCRAPE = "trawlr.storage.pages.scrape_page"
PATCH_RERANK = "trawlr.ranking.service.rerank_scored"


def _identity_rerank(_query: str, documents: list[str]) -> list[tuple[int, float]]:
    return [(i, 0.5) for i in range(len(documents))]


# ---------------------------------------------------------------------------
# searxng.search() threads minimal params to SearXNG
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_search_passes_time_range_and_pageno_to_searxng():
    mock_resp = MagicMock()
    mock_resp.json.return_value = {"results": []}
    mock_resp.raise_for_status = MagicMock()

    mock_client = AsyncMock()
    mock_client.get = AsyncMock(return_value=mock_resp)
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=None)

    with patch("trawlr.extraction.documents.httpx.AsyncClient", return_value=mock_client):
        await searxng.search("test", num_results=5, time_range="week", pageno=2)

    call_kwargs = mock_client.get.call_args
    params = call_kwargs[1]["params"] if "params" in call_kwargs[1] else call_kwargs[0][1]
    assert params.get("q") == "test"
    assert params.get("time_range") == "week"
    assert params.get("pageno") == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("status, urls", [(200, []), (200, URLS_A[:1]), (429, [])])
async def test_search_leaves_engines_to_searxng_and_does_not_retry(monkeypatch, status, urls):
    requests = []

    def respond(request):
        requests.append(request)
        return httpx.Response(status, json=make_search_results(urls))

    client = httpx.AsyncClient(transport=httpx.MockTransport(respond))
    monkeypatch.setattr(searxng.httpx, "AsyncClient", lambda **kwargs: client)
    result = await search_tool.search_impl(query="test", num_results=3)

    request, = requests
    assert request.method == "GET"
    assert request.url.path == "/search"
    assert dict(request.url.params) == {"q": "test", "format": "json", "language": "en"}
    assert [item["url"] for item in result["results"]] == urls
    step, = result["meta"]["retrieval_steps"]
    assert step["provider"] == "searxng"
    assert step["failed"] == (status == 429)
    assert result["meta"]["degraded"] == (status == 429)


@pytest.mark.asyncio
async def test_dated_news_roundup_uses_searxng_news_category(monkeypatch):
    requests = []
    payload = make_search_results(URLS_A)
    payload["results"][0]["publishedDate"] = "2025-01-15"
    payload["results"][1]["publishedDate"] = "2025-01-13"

    def respond(request):
        requests.append(request)
        return httpx.Response(200, json=payload)

    client = httpx.AsyncClient(transport=httpx.MockTransport(respond))
    monkeypatch.setattr(searxng.httpx, "AsyncClient", lambda **kwargs: client)
    result = await search_tool.search_impl("top news on January 15, 2025", num_results=2)

    request, = requests
    assert dict(request.url.params) == {
        "q": "top news", "format": "json", "language": "en", "categories": "news",
    }
    assert [item["url"] for item in result["results"]] == URLS_A[:1]
    assert result["meta"]["date_filter"]["excluded_undated"] == 1
    assert result["meta"]["date_filter"]["excluded_outside_window"] == 1


@pytest.mark.asyncio
async def test_documentation_date_filter_keeps_topic_and_excludes_unknown_dates():
    upstream = AsyncMock(return_value=make_search_results(URLS_A))
    with patch(PATCH_SEARCH, upstream):
        result = await search_tool.search_impl("Python asyncio API documentation", num_results=2, time_range="month")

    upstream.assert_awaited_once()
    assert result["meta"]["intent"] == "technical_documentation"
    assert result["results"] == []
    assert result["meta"]["date_filter"]["excluded_undated"] == len(URLS_A)


# ---------------------------------------------------------------------------
# Cache key differentiates on retained params
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_cache_key_includes_time_range():
    search_mock = AsyncMock(return_value=make_search_results(URLS_A[:1]))
    scrape_mock = AsyncMock(return_value={"content": "# Page\n\nfull page body text with at least enough words to clear the speculative cache admission floor for tests.", "title": None, "screenshot": None})
    rerank_mock = AsyncMock(side_effect=_identity_rerank)

    with (
        patch(PATCH_SEARCH, search_mock),
        patch(PATCH_SCRAPE, scrape_mock),
        patch(PATCH_RERANK, rerank_mock),
    ):
        await search_tool.search_impl(query="test", num_results=1)
        assert search_mock.call_count == 1

        # same query, different time_range — should NOT hit cache
        await search_tool.search_impl(query="test", num_results=1, time_range="week")
        assert search_mock.call_count == 2


# ---------------------------------------------------------------------------
# SearXNG unresponsive_engines is surfaced as per-engine warnings
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_unresponsive_engines_emitted_as_warnings():
    """Engines that CAPTCHA'd or errored at SearXNG should show up named."""
    search_mock = AsyncMock(return_value=make_search_results(
        URLS_A[:2],
        unresponsive_engines=[["google", "CAPTCHA"], ["brave", "HTTP 503"]],
    ))
    scrape_mock = AsyncMock(return_value={"content": "# Page\n\nfull page body text with at least enough words to clear the speculative cache admission floor for tests.", "title": None, "screenshot": None})
    rerank_mock = AsyncMock(side_effect=_identity_rerank)

    with (
        patch(PATCH_SEARCH, search_mock),
        patch(PATCH_SCRAPE, scrape_mock),
        patch(PATCH_RERANK, rerank_mock),
    ):
        payload = await search_tool.search_impl(query="test", num_results=2)

    # Per-engine failures should NOT flip degraded — multi-engine hedge
    # means one upstream CAPTCHAing is business as usual.
    assert payload["meta"]["degraded"] is False
    warnings = payload["meta"]["warnings"]
    engine_warnings = [w for w in warnings if w["type"] == "engine_unresponsive"]
    details = [w["detail"] for w in engine_warnings]
    assert "google: CAPTCHA" in details
    assert "brave: HTTP 503" in details


@pytest.mark.asyncio
async def test_search_surfaces_provider_publication_date():
    results = make_search_results(URLS_A[:1])
    results["results"][0]["publishedDate"] = "2024-03-15"
    search_mock = AsyncMock(return_value=results)
    rerank_mock = AsyncMock(side_effect=_identity_rerank)

    with (
        patch(PATCH_SEARCH, search_mock),
        patch(PATCH_RERANK, rerank_mock),
    ):
        payload = await search_tool.search_impl(query="topic", num_results=1)

    assert payload["results"][0]["latest_date"] == "2024-03-15"
    assert payload["results"][0]["metadata"] == {"date": "2024-03-15"}


@pytest.mark.asyncio
async def test_search_omits_metadata_when_empty():
    search_mock = AsyncMock(return_value=make_search_results(URLS_A[:1]))
    scrape_mock = AsyncMock(return_value={
        "content": "Body content.",
        "title": "Result 1",
        "metadata": {},
    })
    rerank_mock = AsyncMock(side_effect=_identity_rerank)

    with (
        patch(PATCH_SEARCH, search_mock),
        patch(PATCH_SCRAPE, scrape_mock),
        patch(PATCH_RERANK, rerank_mock),
    ):
        payload = await search_tool.search_impl(query="topic", num_results=1)

    assert "metadata" not in payload["results"][0]


@pytest.mark.parametrize("raw,expected", [
    ('"day"', "day"),
    ("'week'", "week"),
    ("  MONTH  ", "month"),
    ('"year"', "year"),
    (None, None),
    ("", None),
    ("null", None),
    ("none", None),
])
def test_normalize_time_range_strips_json_quoting(raw, expected):
    """Buggy MCP clients sometimes JSON-quote enum args or pass the literal
    string "null". _normalize_time_range unwraps both."""
    assert validators.normalize_time_range(raw) == expected


@pytest.mark.asyncio
async def test_search_impl_accepts_json_quoted_time_range():
    """End-to-end: `'"day"'` must reach SearXNG as `day`, not `'"day"'`."""
    mock_resp = MagicMock()
    mock_resp.json.return_value = {"results": []}
    mock_resp.raise_for_status = MagicMock()

    mock_client = AsyncMock()
    mock_client.get = AsyncMock(return_value=mock_resp)
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=None)

    with patch("trawlr.extraction.documents.httpx.AsyncClient", return_value=mock_client):
        await search_tool.search_impl(query="test", num_results=1, time_range='"day"')

    params = mock_client.get.call_args_list[0][1]["params"]
    assert params.get("time_range") == "day"


@pytest.mark.asyncio
async def test_search_impl_treats_null_string_language_as_none():
    """`language="null"` from a buggy client must become an omitted param,
    not a literal `language=null` query string that SearXNG 400s on."""
    mock_resp = MagicMock()
    mock_resp.json.return_value = {"results": []}
    mock_resp.raise_for_status = MagicMock()

    mock_client = AsyncMock()
    mock_client.get = AsyncMock(return_value=mock_resp)
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=None)

    with patch("trawlr.extraction.documents.httpx.AsyncClient", return_value=mock_client):
        await search_tool.search_impl(query="test", num_results=1, language="null")

    params = mock_client.get.call_args[1]["params"]
    assert "language" not in params


@pytest.mark.asyncio
async def test_search_impl_strips_json_quoted_language():
    """`language='"en"'` must reach SearXNG as `en`."""
    mock_resp = MagicMock()
    mock_resp.json.return_value = {"results": []}
    mock_resp.raise_for_status = MagicMock()

    mock_client = AsyncMock()
    mock_client.get = AsyncMock(return_value=mock_resp)
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=None)

    with patch("trawlr.extraction.documents.httpx.AsyncClient", return_value=mock_client):
        await search_tool.search_impl(query="test", num_results=1, language='"en"')

    params = mock_client.get.call_args[1]["params"]
    assert params.get("language") == "en"


def test_dedup_unresponsive_engines_handles_list_and_dict_shapes():
    """SearXNG sometimes ships list pairs, sometimes dicts, sometimes dupes."""
    entries = [
        ["google", "CAPTCHA"],
        ("brave", "HTTP 503"),
        {"name": "duckduckgo", "error": "timeout"},
        {"engine": "bing", "reason": "timeout"},
        ["google", "CAPTCHA"],  # dup of first
        [""],                    # empty engine, skip
        "not-a-shape",           # not a list/tuple/dict, skip
    ]
    result = common.dedup_unresponsive_engines(entries)
    assert result == [
        ("google", "CAPTCHA"),
        ("brave", "HTTP 503"),
        ("duckduckgo", "timeout"),
        ("bing", "timeout"),
    ]
