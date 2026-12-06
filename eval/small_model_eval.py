"""Small-model retrieval smoke evaluator.

Reports the size and coverage of first pages returned by the public MCP tool.
"""

from __future__ import annotations

import asyncio
import json

from fastmcp import Client

from run_eval import DEFAULT_MCP_URL, _run_query

QUERIES = [
    "current Python pathlib Path.walk docs",
    "which projects used reposurgeon for SVN to Git migration",
    "find FastMCP streamable HTTP client configuration docs",
    "what changed in Crawl4AI 0.8 release",
    "site:docs.python.org asyncio TaskGroup cancellation behavior",
]


async def main() -> None:
    rows = []
    async with Client(DEFAULT_MCP_URL) as client:
        for index, query in enumerate(QUERIES):
            row = await _run_query(
                client, {"id": f"small-{index}", "query": query},
                variant="primary", repetition=1,
            )
            payload = row["response"]
            results = payload.get("results", [])
            rows.append({
                "query": query,
                "results": len(results),
                "source_types": sorted({item["source_type"] for item in results if item.get("source_type")}),
                "warnings": [item.get("type") for item in payload.get("meta", {}).get("warnings", [])],
                "markdown_bytes": row["markdown_bytes"],
                "error": row["error"],
            })
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
