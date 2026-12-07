from unittest.mock import AsyncMock, patch

import pytest
from fastmcp import Client

from tests.conftest import server_app
from trawlr.storage import evidence
from trawlr.tools.evidence import read_evidence_impl


pytestmark = pytest.mark.usefixtures("searxng_mode")


@pytest.mark.asyncio
async def test_document_and_chunk_ids_are_stable_for_identical_content():
    kwargs = {
        "url": "https://example.com/article",
        "title": "Article",
        "content": "First evidence paragraph.\n\nSecond evidence paragraph.",
        "metadata": {"date": "2026-08-08"},
    }
    first = await evidence.persist_document(**kwargs)
    second = await evidence.persist_document(**kwargs)

    assert first["id"] == second["id"]
    assert [item["id"] for item in first["chunks"]] == [item["id"] for item in second["chunks"]]


@pytest.mark.asyncio
async def test_persist_document_batches_chunk_writes(monkeypatch):
    batched = AsyncMock()
    monkeypatch.setattr(evidence.cache.chunk_cache, "set_many", batched)

    manifest = await evidence.persist_document(
        url="https://example.com/batched",
        title="Batched",
        content="one\n\n" + "two " * 500,
    )

    batched.assert_awaited_once()
    records = batched.await_args.args[0]
    assert [record[0] for record in records] == [chunk["id"] for chunk in manifest["chunks"]]


@pytest.mark.asyncio
async def test_tool_only_expansion_resolves_chunk_reference():
    manifest = await evidence.persist_document(
        url="https://example.com/article",
        title="Article",
        content="Targeted evidence content.",
    )
    chunk = manifest["chunks"][0]

    response = await read_evidence_impl(chunk["uri"])

    assert response["kind"] == "chunk"
    assert response["chunk_id"] == chunk["id"]
    assert response["content"] == "Targeted evidence content."


@pytest.mark.asyncio
async def test_document_expansion_can_return_bounded_chunks_with_continuation():
    manifest = await evidence.persist_document(
        url="https://example.com/long-article",
        title="Long article",
        content="First evidence block.\n\nSecond evidence block.\n\nThird evidence block.",
    )
    chunk = manifest["chunks"][1]
    chunk["uri"] = f"stored://chunks/{chunk['id']}"
    await evidence.cache.document_cache.set(manifest["id"], manifest)

    response = await read_evidence_impl(manifest["uri"], chunk_start=1, max_chunks=1)

    assert response["content"] == "Second evidence block."
    assert response["chunk_start"] == 1
    assert response["chunks_returned"] == 1
    assert response["total_chunks"] == 3
    assert response["next_chunk_start"] == 2
    assert response["truncated"] is True
    assert response["chunk_resource_uris"] == [evidence.chunk_uri(chunk["id"])]


@pytest.mark.asyncio
async def test_short_document_expansion_has_no_continuation():
    content = "First evidence block.\n\nSecond evidence block."
    manifest = await evidence.persist_document(
        url="https://example.com/full-article",
        title="Full article",
        content=content,
    )

    response = await read_evidence_impl(manifest["uri"])

    assert response["content"] == content
    assert response["chunk_start"] == 0
    assert response["chunks_returned"] == 2
    assert response["next_chunk_start"] is None
    assert response["truncated"] is False


@pytest.mark.asyncio
async def test_mcp_read_pages_document_references_and_resolves_passages():
    blocks = [f"Evidence block {i}." for i in range(5)]
    manifest = await evidence.persist_document(
        url="https://example.com/bounded-resource",
        title="Bounded resource",
        content="\n\n".join(blocks),
    )

    async with Client(server_app) as client:
        first = await client.call_tool_mcp("read", {"target": manifest["uri"]})
        continuation = first.structured_content["next_chunk_start"]
        second = await client.call_tool_mcp("read", {"target": manifest["uri"], "chunk_start": continuation})
        passage = await client.call_tool_mcp("read", {"target": manifest["chunks"][0]["id"]})

    links = [str(item.uri) for item in first.content if item.type == "resource_link"]
    assert links == [item["uri"] for item in manifest["chunks"][:3]]
    assert first.structured_content["content"] == "\n\n".join(blocks[:3])
    assert continuation == 3
    assert "chunk_start=3" in first.content[0].text
    assert second.structured_content["content"] == "\n\n".join(blocks[3:])
    assert second.structured_content["next_chunk_start"] is None
    assert passage.structured_content["content"] == blocks[0]


@pytest.mark.asyncio
async def test_mcp_resource_template_reads_persisted_document():
    manifest = await evidence.persist_document(
        url="https://example.com/resource",
        title="Resource",
        content="# Persisted\n\nComplete resource body.",
    )

    async with Client(server_app) as client:
        templates = await client.list_resource_templates()
        contents = await client.read_resource(manifest["uri"])

    assert any("trawlr://documents/" in str(template.uri_template) for template in templates)
    assert contents[0].text == "# Persisted\n\nComplete resource body."


@pytest.mark.asyncio
async def test_search_defers_page_fetch_and_resource_handles_to_read():
    url = "https://example.com/page"
    search_response = {
        "results": [{"title": "Page", "url": url, "content": "Search provider preview."}],
        "unresponsive_engines": [],
    }
    document = {
        "status": "ok", "url": url, "cached": False,
        "title": "Page",
        "content": "Full page evidence obtained by reading the result URL.",
        "metadata": {},
    }
    open_page = AsyncMock(return_value=document)

    def rank_in_order(_query, documents):
        return [(idx, 0.9) for idx in range(len(documents))]

    with (
        patch("trawlr.discovery.searxng.search", AsyncMock(return_value=search_response)),
        patch("trawlr.extraction.documents.fetch_document", open_page),
        patch("trawlr.ranking.service.rerank_scored", AsyncMock(side_effect=rank_in_order)),
    ):
        async with Client(server_app) as client:
            found = await client.call_tool_mcp("search", {"query": "page evidence"})
            result = found.structured_content["results"][0]
            open_page.assert_not_awaited()
            assert found.structured_content["meta"]["scrape_top"] == 0
            assert result["scraped"] is False
            assert "resource_uri" not in result
            assert "Search provider preview." in found.content[0].text

            opened = await client.call_tool_mcp("read", {"target": result["url"]})
            read_result = opened.structured_content
            chunk = await client.call_tool("read", {"target": read_result["chunk_resource_uris"][0]})

    open_page.assert_awaited_once()
    assert read_result["resource_uri"].startswith("trawlr://documents/")
    assert chunk.structured_content["content"] == document["content"]
