"""Regressions for provider isolation and the federated MCP search path."""

import asyncio
from datetime import datetime, timedelta, timezone
from email.utils import format_datetime
from unittest.mock import AsyncMock

import httpx
import pytest
from fastmcp import Client

from trawlr import server
from trawlr.discovery import catalogs, federation, publications, references
from trawlr.discovery.provider import Provider, ProviderError, SearchRequest
from trawlr.discovery.yacy import YaCy
from trawlr.tools import search
from trawlr.ranking import service as ranking_service
from trawlr.storage import pages
from trawlr.storage import semantic


class StubProvider(Provider):
    categories = ("general",)
    filters = ("language", "time_range")
    min_interval = 0

    def __init__(self, name, domain, handler=None):
        super().__init__()
        self.name = name
        self.domains = (domain,)
        self.calls = 0
        self.handler = handler

    async def search(self, client, request):
        self.calls += 1
        if self.handler:
            await self.handler(request)
        return [
            self.result(f"https://{self.domains[0]}/topic", f"{self.name} {request.query}", "Relevant excerpt")
        ]


async def collect(**overrides):
    args = {
        "query": "solar panels", "intent": "factual_lookup",
        "language": "en", "time_range": None, "include_domains": [],
        "exclude_domains": [], "source_types": None, "candidate_budget": 12,
        "requested": 1, "max_age": None,
    }
    return await federation.collect(**(args | overrides))


async def test_parallel_failure_keeps_healthy_results(monkeypatch):
    running = asyncio.Event()

    async def success(request):
        async with asyncio.timeout(1):
            await running.wait()

    async def failure(request):
        running.set()
        raise ProviderError("unavailable", "Upstream failed")

    one = StubProvider("healthy", "healthy.example", success)
    two = StubProvider("unhealthy", "unhealthy.example", failure)
    monkeypatch.setattr(federation, "PROVIDERS", (one, two))
    results, steps, warnings, degraded = await collect()
    assert [item["provider"] for item in results] == ["healthy"]
    assert steps[1]["error"] == "unavailable"
    assert warnings[0]["source"] == "unhealthy"
    assert not degraded


async def test_deadline_retains_results_from_faster_provider(monkeypatch):
    async def hangs(request):
        await asyncio.Event().wait()

    one = StubProvider("healthy", "healthy.example")
    two = StubProvider("slow", "slow.example", hangs)
    two.timeout = 0.05
    monkeypatch.setattr(federation, "PROVIDERS", (one, two))
    results, steps, _, degraded = await collect()
    assert [item["provider"] for item in results] == ["healthy"]
    assert steps[1]["error"] == "timeout"
    assert not degraded


async def test_single_flight_survives_caller_cancellation(monkeypatch):
    started = asyncio.Event()
    release = asyncio.Event()

    async def pending(request):
        started.set()
        await release.wait()

    provider = StubProvider("single", "single.example", pending)
    monkeypatch.setattr(federation, "PROVIDERS", (provider,))
    first = asyncio.create_task(collect())
    async with asyncio.timeout(1):
        await started.wait()
    second = asyncio.create_task(collect())
    first.cancel()
    with pytest.raises(asyncio.CancelledError):
        await first
    release.set()
    assert (await second)[0][0]["provider"] == "single"
    assert (await collect())[0][0]["provider"] == "single"
    assert provider.calls == 1

    await collect(language="fr")
    await collect(time_range="week", max_age=60)
    assert provider.calls == 3


async def test_rate_limited_provider_skips_until_retry_after():
    requests = []

    def handler(request):
        requests.append(request)
        return httpx.Response(429, headers={"Retry-After": "120"})

    source = catalogs.Wikipedia()
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(ProviderError) as first:
            await source.run(client, SearchRequest("Annapurna", 2), timeout=1)
        with pytest.raises(ProviderError) as second:
            await source.run(client, SearchRequest("K2", 2), timeout=1)
    assert first.value.kind == "rate_limited"
    assert second.value.kind == "cooldown"
    assert 115 <= source.health()["retry_after_seconds"] <= 120
    assert len(requests) == 1


async def test_only_opt_in_underfilled_queries_use_searxng(monkeypatch):
    direct = StubProvider("direct", "direct.example")
    fallback = StubProvider("searxng", "fallback.example")
    monkeypatch.setattr(federation, "PROVIDERS", (direct,))
    monkeypatch.setattr(federation, "FALLBACK", fallback)
    monkeypatch.setattr(federation, "YACY", None)
    assert len((await collect(requested=2))[0]) == 1
    assert fallback.calls == 0

    monkeypatch.setattr(federation.settings, "enable_searxng_fallback", True)
    assert len((await collect())[0]) == 1
    assert fallback.calls == 0
    assert [item["provider"] for item in (await collect(requested=2))[0]] == ["direct", "searxng"]
    assert fallback.calls == 1


@pytest.mark.parametrize(("score", "providers"), [(0.9, ["direct"]), (0.001, ["direct", "yacy"])])
async def test_yacy_checks_direct_relevance_before_discovery(monkeypatch, score, providers):
    direct = StubProvider("direct", "direct.example")
    yacy = StubProvider("yacy", "other.example")
    monkeypatch.setattr(federation, "PROVIDERS", (direct,))
    monkeypatch.setattr(federation, "YACY", yacy)
    monkeypatch.setattr(ranking_service, "rerank_scored", AsyncMock(return_value=[(0, score)]))

    results, steps, warnings, _ = await collect(intent="general_web_research", requested=1)
    assert [result["provider"] for result in results] == providers
    assert [step["provider"] for step in steps] == providers
    assert yacy.calls == providers.count("yacy")
    assert not warnings


async def test_yacy_skips_when_a_reference_resolves_a_lookup(monkeypatch):
    direct = StubProvider("documentation", "docs.example")
    yacy = StubProvider("yacy", "other.example")
    reference = direct.result("https://docs.example/flatmap", "Array.flatMap")
    reference["reference_match"] = references.STRONG_MATCH_BOOST
    monkeypatch.setattr(direct, "search", AsyncMock(return_value=[reference]))
    monkeypatch.setattr(federation, "PROVIDERS", (direct,))
    monkeypatch.setattr(federation, "YACY", yacy)

    results, steps, _, _ = await collect(query="Array.flatMap", intent="technical_documentation", requested=5)
    assert results == [reference]
    assert [step["provider"] for step in steps] == ["documentation"]
    assert yacy.calls == 0


async def test_yacy_fallback_covers_underfilled_lookups_without_scope(monkeypatch):
    direct = StubProvider("direct", "direct.example")
    yacy = StubProvider("yacy", "other.example")
    monkeypatch.setattr(federation, "PROVIDERS", (direct,))
    monkeypatch.setattr(federation, "YACY", yacy)

    await collect()
    await collect(intent="general_web_research", requested=2, include_domains=["direct.example"])
    await collect(intent="general_web_research", requested=2, time_range="week")
    assert yacy.calls == 0

    results, steps, warnings, _ = await collect(requested=2)
    assert [result["provider"] for result in results] == ["direct", "yacy"]
    assert steps[-1]["provider"] == "yacy"
    assert not warnings


async def test_yacy_queries_the_peer_index_and_normalizes_results():
    def handler(request):
        assert request.url.path == "/yacysearch.json"
        assert request.url.params["query"] == "solar panels"
        assert request.url.params["resource"] == "global"
        assert request.url.params["verify"] == "cacheonly"
        assert request.url.params["lr"] == "lang_en"
        return httpx.Response(200, json={"channels": [{"items": [
            {"link": "https://solar.example/guide", "title": "Solar panels",
             "description": "A <b>guide</b>", "pubDate": "2026-12-01"},
            {"link": "http://127.0.0.1/guide", "title": "Internal result"},
        ]}]})

    provider = YaCy("http://yacy:8090/")
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        response = await provider.run(client, SearchRequest("solar panels", 5, language="en-US"), timeout=1)
    assert response["results"] == [
        {"url": "https://solar.example/guide", "title": "Solar panels", "content": "A guide", "provider": "yacy"}
    ]


async def test_scoped_mcp_call_uses_direct_provider_without_fetching_result_pages(monkeypatch):
    direct = StubProvider("direct", "docs.example.org")
    excluded = StubProvider("excluded", "other.example.org")
    monkeypatch.setattr(federation, "PROVIDERS", (direct, excluded))
    fetch = AsyncMock()
    monkeypatch.setattr(pages, "scrape_cached", fetch)
    async with Client(server.mcp) as client:
        response = await client.call_tool("search", {
            "query": "solar panels site:docs.example.org",
        })
    data = response.structured_content
    assert data["meta"]["search_backend"] == "federated"
    assert data["meta"]["search_queries"] == ["solar panels"]
    assert data["meta"]["num_results_requested"] == 10
    result = data["results"][0]
    assert result["provider"] == "direct"
    assert result["scraped"] is False
    assert "Relevant excerpt" in response.content[0].text
    fetch.assert_not_awaited()
    assert excluded.calls == 0


async def test_strict_dates_exclude_unknown_news_and_keep_dated_sources(monkeypatch):
    class News(StubProvider):
        categories = ("news",)

        async def search(self, client, request):
            now = datetime.now(timezone.utc)
            return [
                self.result("https://publisher.example/a", "Recent article", "Solar story", now.isoformat()),
                self.result("https://publisher.example/b", "Undated article", "Solar story"),
                self.result("https://publisher.example/c", "Past article", "Solar story", (now - timedelta(days=20)).isoformat()),
            ]

    monkeypatch.setattr(federation, "PROVIDERS", (News("news", "publisher.example"),))
    monkeypatch.setattr(pages, "scrape_cached", AsyncMock(return_value={"content": None}))
    response = await search.search_impl("solar", time_range="week", num_results=1)
    assert [result["title"] for result in response["results"]] == ["Recent article"]
    assert response["meta"]["date_filter"]["excluded_undated"] == 1
    assert response["meta"]["date_filter"]["excluded_outside_window"] == 1
    assert response["meta"]["retrieval_steps"][0]["upstream_time_range"] == "week"


async def test_readiness_uses_local_dependencies_without_live_provider_probes(monkeypatch):
    probe = AsyncMock(return_value={"status": "ok"})
    monkeypatch.setattr(server, "_probe_dependency", probe)
    monkeypatch.setattr(server.cache, "ping", AsyncMock(return_value=True))
    response = await server.ready(None)
    assert response.status_code == 200
    assert probe.await_count == 1
    assert "crawl4ai" in probe.call_args.args[0]


@pytest.mark.parametrize(("adapter", "data", "url"), [
    (catalogs.Wikipedia, {"query": {"search": [{"title": "Mount Rainier", "snippet": "<b>Rainier</b>"}]}},
     "https://en.wikipedia.org/wiki/Mount_Rainier"),
    (catalogs.Wikidata, {"search": [{"id": "Q989205", "label": "Rainier", "description": "Mountain"}]},
     "https://www.wikidata.org/wiki/Q989205"),
    (catalogs.GitHub, {"items": [{"html_url": "https://github.com/pallets/flask", "full_name": "pallets/flask"}]},
     "https://github.com/pallets/flask"),
    (catalogs.StackExchange, {"items": [{"link": "https://stackoverflow.com/questions/42", "title": "Async I/O"}]},
     "https://stackoverflow.com/questions/42"),
    (catalogs.PyPI, {"info": {"name": "httpx", "version": "1.0", "project_url": "https://pypi.org/project/httpx/"}},
     "https://pypi.org/project/httpx/"),
    (catalogs.Npm, {"objects": [{"package": {"name": "@npm/types", "version": "1.0"}}]},
     "https://www.npmjs.com/package/@npm/types"),
    (catalogs.Crates, {"crates": [{"name": "tokio", "id": "tokio"}]},
     "https://crates.io/crates/tokio"),
    (catalogs.HuggingFace, [{"id": "HuggingFaceTB/SmolLM3-3B", "pipeline_tag": "text-generation"}],
     "https://huggingface.co/HuggingFaceTB/SmolLM3-3B"),
    (catalogs.WorldBank, {"result": {"rows": [{"title": "Survey", "url": "https://microdata.worldbank.org/catalog/1"}]}},
     "https://microdata.worldbank.org/catalog/1"),
    (catalogs.DataGov, {"results": [{"title": "Water quality", "slug": "water-quality"}]},
     "https://catalog.data.gov/dataset/water-quality"),
    (catalogs.EDGAR, {"hits": {"hits": [{
        "_id": "0000320193-24-000123:aapl.htm",
        "_source": {"ciks": ["0000320193"], "display_names": ["Apple Inc."], "form": "10-K", "file_date": "2024-10-30"},
    }]}}, "https://www.sec.gov/Archives/edgar/data/320193/000032019324000123/aapl.htm"),
    (publications.Crossref, {"message": {"items": [{"title": ["Title"], "DOI": "10.1111/test"}]}},
     "https://doi.org/10.1111/test"),
    (publications.GDELT, {"articles": [{"url": "https://publisher.example/story", "title": "News", "seendate": "20241110T060000Z"}]},
     "https://publisher.example/story"),
])
async def test_json_adapter_normalizes_canonical_url(adapter, data, url):
    provider = adapter()
    transport = httpx.MockTransport(lambda _: httpx.Response(200, json=data))
    async with httpx.AsyncClient(transport=transport) as client:
        response = await provider.run(client, SearchRequest("httpx", 5), timeout=1)
    result = response["results"][0]
    assert result["url"] == url
    assert result["provider"] == provider.name
    assert result["title"]
    assert result["content"]
    if provider.name == "gdelt":
        assert "publishedDate" not in result


async def test_rss_reuses_feed_for_different_local_queries(monkeypatch):
    xml = """<rss version="2.0"><channel>
      <item><title>Solar panels</title><link>/solar</link><description>Solar update</description></item>
      <item><title>Energy storage</title><link>/batteries</link><description>Battery update</description></item>
      <item><title>Solar test</title><link>http://127.0.0.1/private</link></item>
    </channel></rss>"""
    requests = []
    provider = publications.PublisherFeed("https://publisher.example/feed.xml")

    def handler(request):
        requests.append(request)
        return httpx.Response(200, text=xml)

    client_class = httpx.AsyncClient
    monkeypatch.setattr(
        federation.httpx, "AsyncClient", lambda **kwargs: client_class(transport=httpx.MockTransport(handler), **kwargs),
    )
    monkeypatch.setattr(federation, "PROVIDERS", (provider,))
    solar = (await collect(intent="current_events", query="solar"))[0]
    batteries = (await collect(intent="current_events", query="battery"))[0]
    assert [item["url"] for item in solar] == ["https://publisher.example/solar"]
    assert [item["url"] for item in batteries] == ["https://publisher.example/batteries"]
    assert len(requests) == 1


async def test_headline_mcp_search_uses_dated_feed_entries_from_all_five_publishers(monkeypatch):
    now = datetime.now(timezone.utc)
    midnight = now.replace(hour=0, minute=0, second=0, microsecond=0)

    def item(title, path, date=None):
        pub_date = f"<pubDate>{format_datetime(date)}</pubDate>" if date else ""
        return f"<item><title>{title}</title><link>/{path}</link>{pub_date}</item>"

    items = [
        item("Storm recovery", "storm", midnight),
        item("Transit disruption", "transit", now),
        item("Out of window", "old", now - timedelta(days=2)),
        item("Missing date", "undated"),
        item("Future date", "future", now + timedelta(hours=1)),
    ]
    hosts = [f"publisher{i}.example" for i in range(5)]
    fetched = []

    def handler(request):
        if request.url.host == "api.gdeltproject.org":
            assert f"domain:{hosts[0]}" in request.url.params["query"]
            return httpx.Response(200, json={})
        assert request.url.host in hosts
        fetched.append(request.url.host)
        return httpx.Response(200, text=f"<rss><channel>{''.join(items)}</channel></rss>")

    client_class = httpx.AsyncClient
    monkeypatch.setattr(
        federation.httpx, "AsyncClient", lambda **kwargs: client_class(transport=httpx.MockTransport(handler), **kwargs),
    )
    feeds = [publications.PublisherFeed(f"https://{host}/rss") for host in hosts]
    monkeypatch.setattr(federation, "PROVIDERS", (catalogs.Wikipedia(), publications.GDELT(), *feeds))
    scrape = AsyncMock(side_effect=AssertionError("Headlines should not fetch articles"))
    rerank = AsyncMock(side_effect=AssertionError("Headlines should not use relevance ranking"))
    monkeypatch.setattr(pages, "scrape_cached", scrape)
    monkeypatch.setattr(ranking_service, "rerank_scored", rerank)

    async with Client(server.mcp) as client:
        for query, window in (("latest news today", "today"), ("top world news headlines", "day")):
            data = (await client.call_tool("search", {"query": query})).structured_content
            assert data["time_range"] == window
            assert data["meta"]["scrape_top"] == 0
            assert [r["domain"] for r in data["results"]] == hosts * 2
            assert [r["title"] for r in data["results"]] == ["Transit disruption"] * 5 + ["Storm recovery"] * 5
            assert all(r["latest_date"] for r in data["results"])

        weekly = await client.call_tool("search", {
            "query": "top world news headlines from the past week", "include_domains": [hosts[0]],
        })
        assert [r["title"] for r in weekly.structured_content["results"]] == [
            "Transit disruption", "Storm recovery", "Out of window",
        ]
    assert set(fetched) == set(hosts) and len(fetched) == 5
    scrape.assert_not_called()
    rerank.assert_not_called()


async def test_headlines_without_feeds_report_missing_configuration(monkeypatch):
    encyclopedia = StubProvider("wikipedia", "en.wikipedia.org")
    monkeypatch.setattr(federation, "PROVIDERS", (publications.GDELT(), encyclopedia))
    async with Client(server.mcp) as client:
        reply = await client.call_tool("search", {"query": "top world news headlines"})
    data = reply.structured_content
    assert not data["results"]
    assert not data["meta"]["retrieval_steps"]
    assert "SEARCH_RSS_FEEDS" in data["meta"]["warnings"][0]["detail"]
    assert data["meta"]["next_actions"][0].startswith("Use read ")
    assert encyclopedia.calls == 0


async def test_historical_headlines_use_feed_publication_dates(monkeypatch):
    today = datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
    yesterday = today - timedelta(days=1)
    monkeypatch.setattr(search.settings, "search_timezone", timezone.utc)
    fetched = []

    def handler(request):
        fetched.append(request.url.host)
        assert request.url.host == "publisher.example"
        return httpx.Response(200, text=f"""<rss><channel>
            <item><title>Today's lead</title><link>/today</link><pubDate>{format_datetime(today)}</pubDate></item>
            <item><title>Yesterday's lead</title><link>/yesterday</link><pubDate>{format_datetime(yesterday)}</pubDate></item>
            </channel></rss>""")

    client_class = httpx.AsyncClient
    monkeypatch.setattr(
        federation.httpx, "AsyncClient", lambda **kwargs: client_class(transport=httpx.MockTransport(handler), **kwargs),
    )
    monkeypatch.setattr(federation, "PROVIDERS", (publications.PublisherFeed("https://publisher.example/rss"), publications.GDELT()))
    scrape = AsyncMock()
    monkeypatch.setattr(pages, "scrape_cached", scrape)

    async with Client(server.mcp) as client:
        reply = await client.call_tool("search", {"query": f"top news {yesterday:%B %d, %Y}"})
    data = reply.structured_content
    assert [r["title"] for r in data["results"]] == ["Yesterday's lead"]
    assert data["meta"]["date_filter"]["eligible"] == 1
    assert fetched == ["publisher.example"]
    scrape.assert_not_awaited()


async def test_temporal_search_works_outside_news_and_filters_before_ranking(monkeypatch):
    today = datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
    yesterday = today - timedelta(days=1)
    provider = StubProvider("community", "community.example")
    provider.search = AsyncMock(return_value=[
        provider.result("https://community.example/today", "Today's meme", date=today.date().isoformat()),
        provider.result("https://community.example/yesterday", "Yesterday's meme", date=yesterday.date().isoformat()),
    ])
    monkeypatch.setattr(search.settings, "search_timezone", timezone.utc)
    monkeypatch.setattr(federation, "PROVIDERS", (provider,))
    monkeypatch.setattr(pages, "scrape_cached", AsyncMock(return_value={"content": None}))

    async with Client(server.mcp) as client:
        reply = await client.call_tool("search", {"query": "yesterdays top memes"})
    data = reply.structured_content
    assert [r["title"] for r in data["results"]] == ["Yesterday's meme"]
    assert data["meta"]["date_filter"]["excluded_outside_window"] == 1
    assert provider.search.await_args.args[1].query == "top memes"


def test_topic_news_routes_to_news_and_matches_feed_subject():
    provider = publications.PublisherFeed("https://publisher.example/rss")
    results = [
        provider.result("https://publisher.example/solar", "Solar capacity doubles"),
        provider.result("https://publisher.example/digest", "Breaking news digest"),
    ]
    assert provider.select(results, SearchRequest("breaking news about solar", 10)) == results[:1]
    assert provider.select(results, SearchRequest("breaking news January 2026", 10)) == []
    assert federation.routing.provider_categories("breaking news about solar", "current_events") == ("news",)


async def test_topical_news_uses_the_index_for_unbounded_queries(monkeypatch):
    index = publications.GDELT()
    index.search = AsyncMock(return_value=[])
    feeds = [publications.PublisherFeed(f"https://publisher{i}.example/rss") for i in range(5)]
    for feed in feeds:
        feed.search = AsyncMock(return_value=[])
    monkeypatch.setattr(federation, "PROVIDERS", (*feeds, index))
    _, steps, _, _ = await collect(query="latest news about solar")
    assert steps[0]["provider"] == index.name
    index.search.assert_awaited_once()
    index.search.reset_mock()
    _, steps, _, _ = await collect(query="latest news about solar", time_range="week")
    assert steps and all(step["provider"].startswith("rss-") for step in steps)
    index.search.assert_not_awaited()


async def test_pubmed_preserves_esearch_order_and_exact_publication_date():
    def handler(request):
        if request.url.path.endswith("esearch.fcgi"):
            return httpx.Response(200, json={"esearchresult": {"idlist": ["123", "456"]}})
        assert request.url.params["id"] == "123,456"
        return httpx.Response(200, json={
            "result": {
                "456": {"title": "Missing day", "pubdate": "2025 Feb"},
                "123": {"title": "Published article", "pubdate": "2025 Feb 18"},
            },
        })

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        result = await publications.PubMed().run(client, SearchRequest("sleep", 2), timeout=1)
    first, second = result["results"]
    assert first["url"].endswith("/123/")
    assert first["publishedDate"].startswith("2025-02-18")
    assert "publishedDate" not in second


async def test_arxiv_translates_date_range_and_returns_requested_pdf():
    xml = """<feed xmlns="http://www.w3.org/2005/Atom"><entry>
      <id>http://arxiv.org/abs/2502.12345v3</id><title>Example paper</title>
      <summary>Abstract</summary><published>2025-02-18T12:00:00Z</published>
    </entry></feed>"""

    def handler(request):
        assert "submittedDate:[202502170000" in request.url.params["search_query"]
        return httpx.Response(200, text=xml)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        response = await publications.Arxiv().run(client, SearchRequest(
            query="language models", limit=2, time_range="year", source_types=("pdf",),
            cutoff=datetime(2025, 2, 17, tzinfo=timezone.utc),
        ), timeout=1)
    assert response["results"][0]["url"] == "https://arxiv.org/pdf/2502.12345.pdf"


async def test_outage_can_return_existing_semantic_evidence(monkeypatch):
    async def unavailable(request):
        raise ProviderError("unavailable", "Upstream failed")

    provider = StubProvider("unavailable", "upstream.example", unavailable)
    monkeypatch.setattr(federation, "PROVIDERS", (provider,))
    monkeypatch.setattr(semantic, "search", AsyncMock(return_value=[
        {"url": "https://stored.example/evidence", "title": "Solar panels", "text": "Stored relevant evidence"}
    ]))
    response = await search.search_impl("solar panels", num_results=1)
    assert response["results"][0]["retrieval_source"] == "semantic_memory"
    assert response["meta"]["semantic_hits"] == 1
    assert response["meta"]["warnings"][0]["type"] == "search_failed"
    assert not response["meta"]["degraded"]
