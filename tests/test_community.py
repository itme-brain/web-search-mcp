from datetime import datetime, timezone

import httpx
import pytest

from trawlr.config import freshness, routing
from trawlr.config.query_dates import query_window
from trawlr.discovery import community, federation
from trawlr.discovery.provider import SearchRequest
from trawlr.ranking import source_quality

pytestmark = pytest.mark.asyncio

HIT = {
    "objectID": "26219668", "title": "Tokio 1.0 – async runtime for Rust", "url": "https://tokio.rs/blog/2020-12-tokio-1-0",
    "points": 769, "num_comments": 402, "created_at": "2020-12-23T18:00:00Z",
}


async def _search(request: SearchRequest, hits=(HIT,)):
    seen = []

    def handler(req):
        seen.append(req)
        return httpx.Response(200, json={"hits": list(hits)})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        response = await community.HackerNews().run(client, request, timeout=1)
    return response["results"], seen[0]


async def test_hacker_news_links_the_discussion_and_names_the_article():
    results, request = await _search(SearchRequest("tokio runtime", 5))
    result = results[0]
    assert result["url"] == "https://news.ycombinator.com/item?id=26219668"
    assert result["title"] == HIT["title"]
    assert "769 points" in result["content"] and "402 comments" in result["content"]
    assert "links to https://tokio.rs/blog/2020-12-tokio-1-0" in result["content"]
    assert result["publishedDate"].startswith("2020-12-23")
    assert source_quality.source_type(result["url"]) == "forum"
    assert request.url.params["tags"] == "story"
    assert request.url.params["numericFilters"] == "num_comments>=3"


async def test_hacker_news_sends_date_window_upstream():
    now = datetime(2026, 12, 7, tzinfo=timezone.utc)
    rolling = freshness.rolling_window("month", now)
    _, request = await _search(SearchRequest("tokio", 5, date_window=rolling))
    filters = request.url.params["numericFilters"].split(",")
    assert f"created_at_i>={int(rolling.start.timestamp())}" in filters
    assert not any(f.startswith("created_at_i<") for f in filters)

    _, calendar = query_window("tokio last month", now=now, zone=timezone.utc)
    _, request = await _search(SearchRequest("tokio", 5, date_window=calendar))
    filters = request.url.params["numericFilters"].split(",")
    assert f"created_at_i>={int(calendar.start.timestamp())}" in filters
    assert f"created_at_i<{int(calendar.end.timestamp())}" in filters


async def test_hacker_news_skips_hits_without_numeric_ids():
    results, _ = await _search(SearchRequest("x", 5), hits=({**HIT, "objectID": "../admin"},))
    assert results == []


async def test_explicit_hn_queries_route_to_hacker_news_first():
    categories = routing.provider_categories("hn discussion of tokio", "general_web_research")
    assert categories[0] == "discussion"
    request = SearchRequest("hn discussion of tokio", 5)
    ordered = federation._routes(request, categories, include=[], exclude=[])
    assert [p.name for p in ordered if p.name != "reference_docs"][0] == "hackernews"


async def test_programming_queries_keep_direct_answers_ahead_of_hacker_news():
    categories = routing.provider_categories("rust async runtime", "technical_documentation")
    names = [p.name for p in federation._routes(SearchRequest("rust async runtime", 5), categories, include=[], exclude=[])]
    assert names.index("github") < names.index("hackernews")
    assert names.index("stackexchange") < names.index("hackernews")


async def test_routing_cue_words_are_not_sent_to_algolia():
    _, request = await _search(SearchRequest("hn discussion about rust async runtime", 5))
    assert request.url.params["query"] == "rust async runtime"
    _, request = await _search(SearchRequest("hacker news", 5))
    assert request.url.params["query"] == "hacker news"  # nothing left: send the query as given
