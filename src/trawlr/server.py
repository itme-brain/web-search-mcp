"""MCP entry point, health routes, resources, and three tool wrappers.

Run with `python -m trawlr.server` inside the container.
"""

import asyncio
from typing import Annotated

import httpx
from fastmcp import FastMCP
from fastmcp.tools import ToolResult
from mcp.types import ResourceLink, TextContent
from pydantic import Field
from starlette.requests import Request
from starlette.responses import JSONResponse, PlainTextResponse

from trawlr.http import policy as http_policy
from trawlr.storage import cache
from trawlr import __version__, observability
from trawlr.discovery.federation import provider_health
from trawlr.storage import semantic
from trawlr.config.settings import (
    CRAWL4AI_URL,
    MAX_RESULTS,
    RERANK_MODEL,
    SEARXNG_URL,
    settings,
)
from trawlr.ranking.service import RERANK_NAME
from trawlr.presentation.formatters import (
    format_map_results,
    first_search_page,
    format_search_results,
)
from trawlr.tools.search import search_impl
from trawlr.tools.map import map_impl
from trawlr.tools.evidence import read_evidence_impl, read_url_impl
from trawlr.storage import evidence as evidence_store


mcp = FastMCP("trawlr", version=__version__, strict_input_validation=True)

Query = Annotated[str, Field(min_length=1, max_length=1000)]
Url = Annotated[str, Field(min_length=8, max_length=4096, pattern=r"^https?://")]
ReadTarget = Annotated[str, Field(
    min_length=1,
    max_length=4096,
    pattern=r"^(?:https?://.+|trawlr://(?:documents|chunks)/[0-9a-f]{64}|[0-9a-f]{64})$",
)]
EvidenceChunkStart = Annotated[int, Field(ge=0, le=100_000, description="Next chunk of a document.")]
DomainList = Annotated[list[Annotated[str, Field(min_length=1, max_length=253)]], Field(max_length=20)] | None
READ_ONLY_OPEN_WORLD = {
    "readOnlyHint": True,
    "destructiveHint": False,
    "idempotentHint": True,
    "openWorldHint": True,
}
__all__ = ["mcp", "search_impl", "map_impl", "read_evidence_impl", "read_url_impl"]


def _semantic_status() -> dict:
    """Return semantic-index config without importing heavy deps at startup."""
    try:
        from trawlr.storage import semantic
    except Exception as exc:
        return {"enabled": False, "status": "error", "detail": str(exc)}
    return {
        "enabled": semantic.ENABLED,
        "backend": semantic.BACKEND,
        "model": semantic.MODEL_NAME,
        "device": semantic.DEVICE,
        "top_k": semantic.TOP_K,
        "min_score": semantic.MIN_SCORE,
        "max_chunks_per_page": semantic.MAX_CHUNKS_PER_PAGE,
        "index_name": semantic.INDEX_NAME,
    }


def _tool_result(response: dict, formatter) -> ToolResult:
    """Return curated markdown plus the structured dict payload."""
    content = [TextContent(type="text", text=formatter(response))]
    linked_uris: set[str] = set()
    passage_links = 0
    for result in response.get("results", []):
        resource_uri = result.get("resource_uri")
        if resource_uri and resource_uri not in linked_uris:
            content.append(ResourceLink(
                type="resource_link",
                uri=resource_uri,
                name=result.get("title") or result.get("document_id") or "retrieved document",
                description="Complete cleaned document already retrieved by trawlr",
                mimeType="text/markdown",
            ))
            linked_uris.add(resource_uri)
        for passage in result.get("passages", []):
            passage_uri = passage.get("resource_uri")
            if (
                not passage_uri
                or passage_uri in linked_uris
                or passage_links >= 12
            ):
                continue
            passage_name = passage.get("citation") or passage_links + 1
            content.append(ResourceLink(
                type="resource_link",
                uri=passage_uri,
                name=(
                    f"{result.get('title') or 'retrieved document'} "
                    f"passage {passage_name}"
                ),
                description="Focused evidence passage already retrieved by trawlr",
                mimeType="text/markdown",
            ))
            linked_uris.add(passage_uri)
            passage_links += 1
    return ToolResult(
        content=content,
        structured_content=response,
        meta={
            "dev.trawlr/request-id": response.get("meta", {}).get("request_id"),
            "dev.trawlr/timings-ms": response.get("meta", {}).get("timings_ms", {}),
            "dev.trawlr/cache": {
                "semantic_hits": response.get("meta", {}).get("semantic_hits", 0),
            },
        },
    )


async def _probe_dependency(url: str) -> dict[str, str]:
    try:
        async with httpx.AsyncClient(timeout=3) as client:
            resp = await client.get(url)
            resp.raise_for_status()
        return {"status": "ok"}
    except httpx.HTTPError as exc:
        return {"status": "error", "detail": str(exc)}


@mcp.resource(evidence_store.document_uri("{document_id}"), mime_type="text/markdown")
async def retrieved_document(document_id: str) -> str:
    """Read a complete document that was already retrieved and persisted."""
    record = await evidence_store.get_document(document_id)
    if record is None:
        raise ValueError("retrieved document not found or expired")
    return record["content"]


@mcp.resource(evidence_store.chunk_uri("{chunk_id}"), mime_type="text/markdown")
async def retrieved_chunk(chunk_id: str) -> str:
    """Read one targeted chunk that was already retrieved and persisted."""
    record = await evidence_store.get_chunk(chunk_id)
    if record is None:
        raise ValueError("retrieved chunk not found or expired")
    return record["text"]


# ---------------------------------------------------------------------------
# Container healthchecks
# ---------------------------------------------------------------------------
@mcp.custom_route("/health", methods=["GET"])
async def health(_: Request) -> JSONResponse:
    return JSONResponse({
        "status": "ok",
        "reranker": {"name": RERANK_NAME, "model": RERANK_MODEL},
        "discovery": {"mode": settings.search_mode, "providers": provider_health()},
    })


@mcp.custom_route("/metrics", methods=["GET"])
async def metrics(_: Request) -> JSONResponse:
    """Per-cache lifetime hit/miss counts.

    Plain INCR counters; no TTL. Reset by flushing Valkey.
    """
    page, discovery, searxng, seen, page_memory, semantic_index = await asyncio.gather(
        cache.page_cache.stats(),
        cache.discovery_cache.stats(),
        cache.searxng_cache.stats(),
        cache.seen_urls.stats(),
        cache.page_memory_cache.stats(),
        semantic.stats(),
    )
    return JSONResponse({
        "caches": {
            "page": page,
            "discovery": discovery,
            "searxng": searxng,
            "seen_urls": seen,
            "page_memory": page_memory,
        },
        "semantic_index": semantic_index,
    })


@mcp.custom_route("/metrics/prometheus", methods=["GET"])
async def prometheus_metrics(_: Request) -> PlainTextResponse:
    """Prometheus text metrics for tool/stage observability."""
    page, discovery, searxng, seen, page_memory, semantic_index = await asyncio.gather(
        cache.page_cache.stats(),
        cache.discovery_cache.stats(),
        cache.searxng_cache.stats(),
        cache.seen_urls.stats(),
        cache.page_memory_cache.stats(),
        semantic.stats(),
    )
    gauges = {
        "trawlr_cache_hits": (page["hits"], {"cache": "page"}),
        "trawlr_cache_misses": (page["misses"], {"cache": "page"}),
        "trawlr_discovery_cache_hits": (discovery["hits"], {}),
        "trawlr_discovery_cache_misses": (discovery["misses"], {}),
        "trawlr_searxng_cache_hits": (searxng["hits"], {"cache": "searxng"}),
        "trawlr_searxng_cache_misses": (searxng["misses"], {"cache": "searxng"}),
        "trawlr_seen_url_cache_hits": (seen["hits"], {"cache": "seen_urls"}),
        "trawlr_seen_url_cache_misses": (seen["misses"], {"cache": "seen_urls"}),
        "trawlr_page_memory_cache_hits": (page_memory["hits"], {"cache": "page_memory"}),
        "trawlr_page_memory_cache_misses": (page_memory["misses"], {"cache": "page_memory"}),
        "trawlr_semantic_index_ready": (1 if semantic_index.get("index_ready") else 0, {}),
        "trawlr_semantic_indexed_chunks": (semantic_index.get("indexed_chunks", 0), {}),
    }
    return PlainTextResponse(
        observability.prometheus_text(gauges),
        media_type="text/plain; version=0.0.4; charset=utf-8",
    )


@mcp.custom_route("/ready", methods=["GET"])
async def ready(_: Request) -> JSONResponse:
    crawl4ai, valkey_ok = await asyncio.gather(
        _probe_dependency(f"{CRAWL4AI_URL}/health"), cache.ping(),
    )
    valkey = {"status": "ok"} if valkey_ok else {"status": "error"}
    discovery = {"mode": settings.search_mode, "providers": provider_health()}
    ready_ok = crawl4ai["status"] == "ok" and valkey_ok
    if settings.search_mode == "searxng":
        discovery["searxng"] = await _probe_dependency(f"{SEARXNG_URL}/healthz")
        ready_ok = ready_ok and discovery["searxng"]["status"] == "ok"
    payload = {
        "status": "ok" if ready_ok else "degraded",
        "dependencies": {
            "discovery": discovery,
            "crawl4ai": crawl4ai,
            "valkey": valkey,
            "reranker": {"status": "ok", "name": RERANK_NAME, "model": RERANK_MODEL},
            "semantic_index": _semantic_status(),
        },
    }
    return JSONResponse(payload, status_code=200 if ready_ok else 503)


# ---------------------------------------------------------------------------
# MCP tools (thin wrappers: call impl → format → return ToolResult)
# ---------------------------------------------------------------------------
@mcp.tool(output_schema=None, annotations=READ_ONLY_OPEN_WORLD)
async def search(
    query: Query,
    include_domains: DomainList = None,
    exclude_domains: DomainList = None,
) -> ToolResult:
    """Find web sources. Put date filters in the query."""
    response = await search_impl(
        query=query,
        num_results=min(10, MAX_RESULTS),
        max_passages=1,
        scrape_limit=3,
        include_domains=include_domains,
        exclude_domains=exclude_domains,
    )
    return _tool_result(first_search_page(response), format_search_results)


@mcp.tool(output_schema=None, annotations=READ_ONLY_OPEN_WORLD)
async def map(url: Url) -> ToolResult:
    """Outline the pages under a site URL."""
    return _tool_result(await map_impl(url), format_map_results)


@mcp.tool(output_schema=None, annotations=READ_ONLY_OPEN_WORLD)
async def read(
    target: ReadTarget,
    chunk_start: EvidenceChunkStart | None = None,
) -> ToolResult:
    """Read a web page or expand an evidence reference."""
    target = target.strip()
    if target.startswith(("http://", "https://")):
        response = await read_url_impl(target, chunk_start=chunk_start)
    else:
        response = await read_evidence_impl(target, chunk_start=chunk_start)
    title = response.get("title") or response["url"]
    text = f"[{title}]({response['url']})"
    metadata = response.get("metadata") or {}
    if metadata.get("archived_at"):
        reason = f" because the live page failed ({metadata['live_error']})" if metadata.get("live_error") else ""
        text += (
            f"\n\nArchived copy captured {metadata['archived_at'][:10]} by the Internet Archive{reason}: "
            f"{metadata.get('archive_url')}. It may be out of date."
        )
    if response["status"] == "ok":
        text += f"\n\n{response['content']}"
    else:
        text += f"\n\n{response['status'].capitalize()}: {response.get('error') or 'Page text unavailable.'}"
    next_chunk = response.get("next_chunk_start")
    if next_chunk is not None:
        reference = response.get("resource_uri") or target
        text += f"\n\nContinue with `chunk_start={next_chunk}` on `{reference}`."
    content = [TextContent(type="text", text=text)]
    for index, uri in enumerate(response.get("chunk_resource_uris", [])):
        number = response["chunk_start"] + index
        content.append(ResourceLink(
            type="resource_link", uri=uri, name=f"{title} chunk {number}", mimeType="text/markdown",
        ))
    return ToolResult(content=content, structured_content=response)


for _tool in (search, map, read):
    if not hasattr(_tool, "fn"):
        _tool.fn = _tool


if __name__ == "__main__":
    # Initialize dynamic Firefox UA at startup so all tools use the latest version string
    asyncio.run(http_policy.ensure_user_agent_initialized())
    mcp.run(
        transport="http",
        host="0.0.0.0",
        port=8000,
        stateless_http=True,
    )
