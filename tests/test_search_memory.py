from unittest.mock import AsyncMock, patch

import pytest

from tests.conftest import make_search_results
from trawlr.storage.memory import remember_document
from trawlr.tools import search as search_tool


PATCH_SEARCH = "trawlr.discovery.searxng.search"
PATCH_SCRAPE = "trawlr.storage.pages.scrape_page"
PATCH_RERANK = "trawlr.ranking.service.rerank_scored"


@pytest.mark.asyncio
async def test_search_memory_indexes_a_full_read_document():
    full_content = "Complete page content that is longer than the returned passage."
    memory_set = AsyncMock()
    index_page = AsyncMock()

    with (
        patch("trawlr.storage.cache.page_memory_cache.set", memory_set),
        patch("trawlr.storage.semantic.index_page", index_page),
    ):
        await remember_document(
            url="https://example.com/page", title="Page", content=full_content, metadata={"date": "2026-08-08"},
        )

    assert memory_set.await_args.args[1]["content"] == full_content
    assert index_page.await_args.args[2] == full_content


@pytest.mark.parametrize(
    "domain_filters",
    [
        {},
        {"include_domains": ["docs.python.org"]},
        {"exclude_domains": ["danielputtick.com"]},
    ],
)
@pytest.mark.asyncio
async def test_semantic_memory_cannot_add_urls_to_search(domain_filters):
    live_url = "https://docs.python.org/3/library/asyncio.html"
    semantic_hit = {
        "url": "https://www.danielputtick.com/writing/asyncio-basics.html",
        "title": "Asyncio basics",
        "text": "External cached discussion of Python asyncio tasks.",
        "metadata": {},
    }

    with (
        patch(PATCH_SEARCH, AsyncMock(return_value=make_search_results([live_url]))),
        patch(
            PATCH_SCRAPE,
            AsyncMock(return_value={
                "title": "asyncio documentation",
                "content": "Official Python asyncio and TaskGroup documentation.",
                "metadata": {},
            }),
        ),
        patch(
            PATCH_RERANK,
            AsyncMock(side_effect=lambda _query, documents: [
                (index, 0.9) for index in range(len(documents))
            ]),
        ),
        patch(
            "trawlr.storage.semantic.search",
            AsyncMock(return_value=[semantic_hit]),
        ),
    ):
        response = await search_tool.search_impl(
            query="python asyncio taskgroup",
            num_results=3,
            **domain_filters,
        )

    assert response["meta"]["semantic_hits"] == 0
    assert response["results"]
    assert {
        result["domain"] for result in response["results"]
    } == {"docs.python.org"}


@pytest.mark.asyncio
async def test_semantic_memory_can_enrich_an_existing_searxng_result():
    url = "https://docs.python.org/3/library/asyncio.html"
    text = "A saved passage explains Python asyncio TaskGroup cancellation."
    with (
        patch(PATCH_SEARCH, AsyncMock(return_value=make_search_results([url]))),
        patch("trawlr.storage.semantic.search", AsyncMock(return_value=[{"url": url, "text": text}])),
    ):
        response = await search_tool.search_impl("python asyncio taskgroup", num_results=1)
    result = response["results"][0]
    assert result["url"] == url
    assert result["provider"] == "searxng"
    assert result["retrieval_source"] == "semantic_memory"
    assert result["passages"][0]["text"] == text
