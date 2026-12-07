"""Live smoke test: exercise each MCP tool against a running stack.

Run after `nix run .#deploy` (or `just up`). Exercises live discovery
and Crawl4AI and prints the markdown an MCP client receives.

Usage
-----
    nix develop -c python eval/live_smoke.py              # fast default suite
    nix develop -c python eval/live_smoke.py --full       # adds PDF + degraded spike
    nix develop -c python eval/live_smoke.py --only map   # run a single tool
    nix develop -c python eval/live_smoke.py --url http://localhost:8002/mcp

The script prints per-call latency, response size, any warnings/degraded
status parsed from the markdown header, and a preview of the output.
"""

import argparse
import asyncio
import time

from fastmcp import Client


DEFAULT_URL = "http://localhost:8002/mcp"
MAX_PREVIEW_CHARS = 1500
SEPARATOR = "=" * 72


TESTS = [
    {
        "name": "search — repository discovery with include_domains",
        "tool": "search",
        "args": {
            "query": "model context protocol",
            "include_domains": ["github.com"],
        },
    },
    {
        "name": "search — site: prefix and date qualifier",
        "tool": "search",
        "args": {
            "query": "site:github.com model context protocol from the past month",
        },
    },
    {
        "name": "read — html page",
        "tool": "read",
        "args": {
            "target": "https://docs.python.org/3/library/asyncio-task.html",
        },
    },
    {
        "name": "map — bounded discovery",
        "tool": "map",
        "args": {
            "url": "https://docs.pydantic.dev/latest",
        },
    },
]


FULL_EXTRAS = [
    {
        "name": "read — PDF with per-page rerank",
        "tool": "read",
        "args": {
            "target": "https://arxiv.org/pdf/2310.06825.pdf",
        },
    },
    {
        "name": "cache — cold vs warm read latency",
        "tool": "__cache_warmup",
        "args": None,
    },
    {
        "name": "evidence — expand stable resource handle",
        "tool": "__evidence_handle",
        "args": None,
    },
    {
        "name": "degraded-mode spike",
        "tool": "__burst_search",
        "args": None,
    },
]


def _preview(text: str, *, max_chars: int = MAX_PREVIEW_CHARS) -> str:
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + f"\n\n... [truncated, total {len(text)} chars]"


def _parse_header(markdown: str) -> list[str]:
    """Lift the key: value lines from the first section (before ---)."""
    first_section, _, _ = markdown.partition("\n---\n")
    return [
        line.strip()
        for line in first_section.splitlines()
        if line.strip() and ":" in line
    ]


def _markdown_text(result) -> str:
    """Return the Markdown in the first MCP content block."""
    blocks = getattr(result, "content", None) or []
    if not blocks:
        return ""
    text = getattr(blocks[0], "text", None)
    return text or ""


async def _run_tool(client: Client, name: str, tool: str, args: dict) -> None:
    print(f"\n{SEPARATOR}\n[{name}]\n  {tool}({args})\n{SEPARATOR}")
    started = time.monotonic()
    try:
        result = await client.call_tool(tool, args)
    except Exception as exc:
        print(f"  FAILED: {type(exc).__name__}: {exc}")
        return
    elapsed_ms = int((time.monotonic() - started) * 1000)
    output = _markdown_text(result)
    print(f"  latency: {elapsed_ms} ms   bytes: {len(output)}")
    for line in _parse_header(output):
        print(f"  {line}")
    print()
    print(_preview(output))


async def _burst_search(client: Client) -> None:
    """Run five consecutive searches and report discovery warnings."""
    print(f"\n{SEPARATOR}\n[degraded-mode spike: 5 consecutive searches]\n{SEPARATOR}")
    queries = [
        "global markets today",
        "breaking tech news",
        "trending python libraries",
        "latest ai announcements",
        "current llm context window records",
    ]
    problems: dict[tuple[str, str], int] = {}
    for query in queries:
        try:
            result = await client.call_tool("search", {"query": query})
        except Exception as exc:
            print(f"  {query!r}: FAILED {exc}")
            continue
        meta = (result.structured_content or {}).get("meta", {})
        warnings = meta.get("warnings", [])
        print(f"  {query!r}: {meta.get('num_results_returned', 0)} results, {len(warnings)} warnings")
        for warning in warnings:
            key = (warning["source"], warning["type"])
            problems[key] = problems.get(key, 0) + 1
    for (source, kind), count in sorted(problems.items()):
        print(f"  {source} / {kind}: {count}")


async def _cache_warmup(client: Client) -> None:
    """Read a URL twice and report cache state and elapsed times."""
    print(f"\n{SEPARATOR}\n[cache warmup: read the same URL twice]\n{SEPARATOR}")
    url = "https://docs.python.org/3/library/itertools.html"

    started = time.monotonic()
    try:
        await client.call_tool("read", {"target": url})
    except Exception as exc:
        print(f"  cold call FAILED: {exc}")
        return
    cold_ms = int((time.monotonic() - started) * 1000)

    started = time.monotonic()
    try:
        result = await client.call_tool("read", {"target": url})
    except Exception as exc:
        print(f"  warm call FAILED: {exc}")
        return
    warm_ms = int((time.monotonic() - started) * 1000)

    cached_flag = bool((result.structured_content or {}).get("cached"))

    ratio = cold_ms / warm_ms if warm_ms else float("inf")
    print(f"  cold: {cold_ms} ms   warm: {warm_ms} ms   speedup: {ratio:.1f}x   cached={cached_flag}")
    if not cached_flag:
        print("  !! warm call did not report cached=true — Valkey may be bypassed")


async def _evidence_handle(client: Client) -> None:
    """Read a search result URL and expand the resulting evidence handle."""
    print(f"\n{SEPARATOR}\n[evidence: expand stable resource handle]\n{SEPARATOR}")
    try:
        first = await client.call_tool(
            "search",
            {
                "query": "Annapurna",
                "include_domains": ["wikipedia.org"],
            },
        )
    except Exception as exc:
        print(f"  initial search FAILED: {exc}")
        return

    payload = (first.structured_content or {}).get("results") or []
    if not payload:
        print("  !! no results from initial search")
        return
    url = payload[0]["url"]
    try:
        opened = await client.call_tool("read", {"target": url})
    except Exception as exc:
        print(f"  opening result URL FAILED: {exc}")
        return
    reference = (opened.structured_content or {}).get("resource_uri")
    if not reference:
        print("  !! page read did not include a stable evidence handle")
        return

    started = time.monotonic()
    try:
        second = await client.call_tool("read", {"target": reference})
    except Exception as exc:
        print(f"  evidence read FAILED: {exc}")
        return
    elapsed_ms = int((time.monotonic() - started) * 1000)

    expanded = second.structured_content or {}
    content = expanded.get("content") or ""
    print(f"  reference={reference}   latency: {elapsed_ms} ms   chars: {len(content)}")

    if (offset := expanded.get("next_chunk_start")) is not None:
        continued = await client.call_tool("read", {"target": reference, "chunk_start": offset})
        window = continued.structured_content or {}
        print(f"  continued at chunk {window.get('chunk_start')} with {window.get('chunks_returned')} chunks")


async def _main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--url", default=DEFAULT_URL, help=f"MCP URL (default {DEFAULT_URL})")
    parser.add_argument("--only", metavar="TOOL",
                        help="Run only tests whose tool or name matches this substring")
    parser.add_argument("--full", action="store_true",
                        help="Run the extended suite (adds PDF + degraded spike)")
    args = parser.parse_args()

    tests = TESTS + (FULL_EXTRAS if args.full else [])
    if args.only:
        tests = [t for t in tests if args.only in t["tool"] or args.only in t["name"]]
        if not tests:
            parser.error(f"no tests matched --only={args.only!r}")

    print(f"live smoke: connecting to {args.url}")
    try:
        async with Client(args.url) as client:
            tools = await client.list_tools()
            print(f"tools exposed: {[t.name for t in tools]}")
            for test in tests:
                if test["tool"] == "__burst_search":
                    await _burst_search(client)
                elif test["tool"] == "__cache_warmup":
                    await _cache_warmup(client)
                elif test["tool"] == "__evidence_handle":
                    await _evidence_handle(client)
                else:
                    await _run_tool(client, test["name"], test["tool"], test["args"])
    except Exception as exc:
        print(f"\nFATAL: could not connect to MCP at {args.url}")
        print(f"  {type(exc).__name__}: {exc}")
        print("  is the stack up? try `just health` or `nix run .#deploy`.")
        raise SystemExit(1)


if __name__ == "__main__":
    asyncio.run(_main())
