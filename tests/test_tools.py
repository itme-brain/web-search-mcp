from unittest.mock import AsyncMock, patch

import pytest
from fastmcp import Client

from tests.conftest import URLS_A, make_search_results, server_app
from trawlr.tools import evidence as evidence_tool
from trawlr.tools import search as search_tool


pytestmark = pytest.mark.usefixtures("searxng_mode")

PATCH_SEARCH = "trawlr.discovery.searxng.search"
PATCH_FETCH_DOCUMENT = "trawlr.extraction.documents.fetch_document"
PATCH_RERANK = "trawlr.ranking.service.rerank_scored"


def _identity_rerank(_query: str, documents: list[str]) -> list[tuple[int, float]]:
    return [(i, 0.5) for i in range(len(documents))]


@pytest.mark.asyncio
async def test_url_read_uses_the_same_paged_response_as_evidence():
    url = "https://example.com/a1"
    blocks = [f"Block {index} " + "evidence " * 100 for index in range(7)]
    document = AsyncMock(return_value={
        "url": url, "status": "ok", "title": "Example", "cached": False,
        "content": "\n\n".join(blocks),
    })
    with patch(PATCH_FETCH_DOCUMENT, document):
        async with Client(server_app) as client:
            first = await client.call_tool("read", {"target": url})
            data = first.structured_content
            second = await client.call_tool("read", {
                "target": data["resource_uri"], "chunk_start": data["next_chunk_start"],
            })
    assert data["url"] == url
    assert data["chunks_returned"] == data["next_chunk_start"] == 3
    assert "Block 3" not in data["content"]
    assert len(data["content"]) < 3000
    assert "Block 3" in second.structured_content["content"]
    assert "chunks" not in data
    document.assert_awaited_once()


@pytest.mark.asyncio
async def test_search_validates_time_range():
    with pytest.raises(ValueError, match="invalid time_range"):
        await search_tool.search_impl("test query", time_range="decade")


@pytest.mark.asyncio
async def test_search_validates_num_results():
    with pytest.raises(ValueError, match="num_results must be <= 20"):
        await search_tool.search_impl("test query", num_results=50)


@pytest.mark.asyncio
async def test_search_validates_domain_filters():
    with pytest.raises(ValueError, match="bare domains"):
        await search_tool.search_impl("test query", include_domains=["example.com/path"])


@pytest.mark.asyncio
async def test_read_rejects_private_ip_urls():
    with pytest.raises(ValueError, match="private or reserved target"):
        await evidence_tool.read_url_impl("http://127.0.0.1/admin")


@pytest.mark.asyncio
async def test_read_rejects_hostnames_that_resolve_private(fake_dns):
    fake_dns["internal.example.test"] = "10.0.0.8"
    with pytest.raises(ValueError, match="private or reserved target"):
        await evidence_tool.read_url_impl("http://internal.example.test/secret")


@pytest.mark.asyncio
async def test_read_fails_closed_when_dns_lookup_fails(fake_dns):
    fake_dns["unresolvable.example.test"] = OSError("lookup timed out")
    with pytest.raises(ValueError, match="could not resolve host"):
        await evidence_tool.read_url_impl("https://unresolvable.example.test/page")


@pytest.mark.asyncio
async def test_search_returns_structured_json():
    search_mock = AsyncMock(return_value=make_search_results(URLS_A[:2]))
    rerank_mock = AsyncMock(side_effect=_identity_rerank)

    with (
        patch(PATCH_SEARCH, search_mock),
        patch("trawlr.storage.pages.scrape_page", AsyncMock(return_value={"content": "# Page\n\nfull page body text with at least enough words to clear the speculative cache admission floor for tests.", "title": None, "screenshot": None})),
        patch(PATCH_RERANK, rerank_mock),
    ):
        payload = await search_tool.search_impl("test query", num_results=2)

    assert payload["query"] == "test query"
    assert payload["meta"]["reranker"]["name"] == "flashrank"
    assert payload["meta"]["num_results_returned"] == 2
    assert payload["results"][0]["url"] == "https://example.com/a1"
    assert payload["results"][0]["scraped"] is True
    assert payload["results"][0]["passages"]
    assert "content" not in payload["results"][0]
    assert "snippet" not in payload["results"][0]
    assert not ({"brief", "findings", "answer", "summary", "key_evidence"} & payload["meta"].keys())
