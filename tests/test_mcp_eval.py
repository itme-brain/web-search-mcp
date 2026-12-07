import io
import json
from unittest.mock import AsyncMock

from mcp.types import CallToolResult, TextContent

from eval import run_eval, score


async def test_benchmark_uses_paired_mcp_requests_and_counts_rendered_evidence():
    response = CallToolResult(
        content=[TextContent(type="text", text="Short evidence.")],
        structured_content={
            "results": [{"url": "https://docs.example.org/a", "scraped": True,
                         "passages": [{"text": "Short evidence."}]}],
            "meta": {"search_backend": "searxng", "retrieval_steps": [{"provider": "searxng"}]},
        },
    )
    clients = {label: AsyncMock() for label in ("direct", "fallback")}
    for client in clients.values():
        client.call_tool_mcp.return_value = response
    output = io.StringIO()
    queries = [{"id": "docs", "query": "site:docs.example.org topic", "num_results": 5}]
    await run_eval.benchmark(clients, queries, output, repeats=2)
    rows = [json.loads(line) for line in output.getvalue().splitlines()]
    assert [(row["variant"], row["repetition"]) for row in rows] == [
        ("direct", 1), ("fallback", 1), ("fallback", 2), ("direct", 2),
    ]
    for client in clients.values():
        assert all(call.args == ("search", {"query": queries[0]["query"]}) for call in client.call_tool_mcp.await_args_list)
    summaries = [score._query_summary(row) for row in rows]
    assert all(item["top3_usefulness_score"] == item["top10_usefulness_score"] == 1 for item in summaries)
    totals = score._aggregate(summaries)
    assert totals["avg_markdown_bytes"] == len("Short evidence.")
    assert totals["fallback_attempts"] == 0
    assert totals["p95_latency_ms"] >= totals["p50_latency_ms"]
