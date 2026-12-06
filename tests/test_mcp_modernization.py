from unittest.mock import AsyncMock

import pytest
from fastmcp import Client

from tests.conftest import server_app
from web_search_mcp import server


async def test_mcp_publishes_three_compact_tools():
    async with Client(server_app) as client:
        tools = {tool.name: tool for tool in await client.list_tools()}

    assert set(tools) == {"search", "map", "read"}
    expected_fields = {
        "search": {"query", "time_range", "include_domains", "exclude_domains"},
        "map": {"url"},
        "read": {"target", "chunk_start"},
    }
    for name, required in (("search", "query"), ("map", "url"), ("read", "target")):
        tool = tools[name]
        assert set(tool.input_schema["properties"]) == expected_fields[name]
        assert tool.input_schema["required"] == [required]
        assert len(tool.description) < 60
        assert "\n" not in tool.description
        assert tool.output_schema is None
        assert tool.annotations.read_only_hint is True
        assert tool.annotations.destructive_hint is False

    query = tools["search"].input_schema["properties"]["query"]
    assert query["minLength"] == 1
    assert query["maxLength"] == 1000


async def test_mcp_search_returns_one_page_with_brief_tail(monkeypatch):
    results = [
        {"rank": rank, "title": f"Source {rank}", "url": f"https://example.org/{rank}",
         "passages": [{"text": f"Passage {rank} " * 200, "citation": f"{rank}.1"}]}
        for rank in range(1, 11)
    ]
    search_impl = AsyncMock(return_value={"query": "topic", "results": results, "meta": {}})
    monkeypatch.setattr(server, "search_impl", search_impl)
    async with Client(server_app) as client:
        response = await client.call_tool_mcp("search", {"query": "topic"})

    assert search_impl.call_args.kwargs["num_results"] == 10
    assert search_impl.call_args.kwargs["scrape_limit"] == 3
    page = response.structured_content["results"]
    assert len(page) == 10
    assert all(len(item["passages"]) == 1 and len(item["passages"][0]["text"]) <= 700 for item in page[:3])
    assert all(not item["passages"] and len(item["snippet"]) <= 240 for item in page[3:])
    assert "[Source 10](https://example.org/10)" in response.content[0].text
