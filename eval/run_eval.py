"""Benchmark the public MCP search tool on one or two endpoints."""

import argparse
import asyncio
from contextlib import AsyncExitStack
import json
import os
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

from fastmcp import Client


ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MCP_URL = f"http://127.0.0.1:{os.getenv('MCP_HOST_PORT', '8002')}/mcp"
_SEARCH_FIELDS = ("query", "time_range", "include_domains", "exclude_domains")


def _load_queries(path: Path) -> list[dict]:
    with path.open() as fh:
        data = json.load(fh)
    if not isinstance(data, list):
        raise ValueError("queries file must contain a JSON array")
    return data


async def _run_query(client: Client, query_spec: dict, *, variant: str, repetition: int) -> dict:
    request = {key: query_spec[key] for key in _SEARCH_FIELDS if query_spec.get(key) is not None}
    started_at = datetime.now(UTC).isoformat()
    started = time.perf_counter()
    payload = {}
    response_bytes = 0
    markdown_bytes = 0
    error = None
    try:
        result = await client.call_tool_mcp("search", request)
        response_bytes = len(result.model_dump_json(exclude_none=True, by_alias=True).encode())
        markdown_bytes = sum(len(block.text.encode()) for block in result.content if block.type == "text")
        payload = result.structured_content or {}
        if result.is_error:
            error = "tool_error"
        elif not isinstance(payload.get("results"), list):
            error = "missing_search_results"
    except Exception as exc:
        error = type(exc).__name__
    return {
        "id": query_spec["id"], "query": query_spec["query"], "variant": variant,
        "repetition": repetition, "started_at": started_at, "request": request,
        "notes": query_spec.get("notes", ""), "judgments": query_spec.get("judgments", {}),
        "latency_ms": round((time.perf_counter() - started) * 1000, 2),
        "response_bytes": response_bytes, "markdown_bytes": markdown_bytes,
        "error": error, "response": payload,
    }


async def benchmark(clients: dict[str, Client], queries: list[dict], output, *, repeats: int) -> None:
    for repetition in range(1, repeats + 1):
        for index, query in enumerate(queries):
            # Alternate order to reduce drift and same-IP upstream quota bias.
            order = list(clients)
            if (repetition + index) % 2 == 0:
                order.reverse()
            for variant in order:
                row = await _run_query(clients[variant], query, variant=variant, repetition=repetition)
                output.write(json.dumps(row) + "\n")
                output.flush()
                print(f"{variant} #{repetition} {query['id']}: {row['error'] or row['latency_ms']}")


async def _main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mcp-url", default=DEFAULT_MCP_URL, help="MCP endpoint under test")
    parser.add_argument("--fallback-url", help="Second MCP endpoint with SearXNG fallback enabled")
    parser.add_argument("--in-process", action="store_true", help="Use local MCP transport for reranker comparisons")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--timeout", type=float, default=45)
    parser.add_argument("--queries", type=Path, default=ROOT / "eval" / "queries.json")
    parser.add_argument("--output", type=Path, default=ROOT / "eval" / "runs" / f"{datetime.now(UTC):%Y%m%dT%H%M%SZ}.jsonl")
    args = parser.parse_args()
    if args.repeats < 1 or args.timeout <= 0:
        parser.error("--repeats and --timeout must be positive")
    if args.fallback_url == args.mcp_url:
        parser.error("use separate endpoints for paired runs")

    endpoint = args.mcp_url
    if args.in_process:
        sys.path.insert(0, str(ROOT / "src"))
        from web_search_mcp.server import mcp
        endpoint = mcp

    queries = _load_queries(args.queries)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    async with AsyncExitStack() as stack:
        clients = {"direct" if args.fallback_url else "primary": await stack.enter_async_context(
            Client(endpoint, timeout=args.timeout)
        )}
        if args.fallback_url:
            clients["fallback"] = await stack.enter_async_context(Client(args.fallback_url, timeout=args.timeout))
        with args.output.open("w") as output:
            await benchmark(clients, queries, output, repeats=args.repeats)
    print(f"wrote {len(queries) * len(clients) * args.repeats} results to {args.output}")


if __name__ == "__main__":
    asyncio.run(_main())
