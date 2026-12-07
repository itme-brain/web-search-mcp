import sys
import types
from pathlib import Path

import pytest
import pytest_asyncio

# Make the src package importable.
_SRC = Path(__file__).resolve().parent.parent / "src"
sys.path.insert(0, str(_SRC))

# Stub flashrank BEFORE the reranker service gets imported, because the default
# reranker backend is instantiated at module-load time.
_flashrank = types.ModuleType("flashrank")


class _FakeRanker:
    def __init__(self, *args, **kwargs):
        pass

    def rerank(self, request):
        return [
            {"id": passage["id"], "score": 0.5}
            for passage in request.passages
        ]


class _FakeRerankRequest:
    def __init__(self, query, passages):
        self.query = query
        self.passages = passages


_flashrank.Ranker = _FakeRanker
_flashrank.RerankRequest = _FakeRerankRequest
sys.modules["flashrank"] = _flashrank

# Stub trafilatura if not installed (tests mock it per-test)
if "trafilatura" not in sys.modules:
    _trafilatura = types.ModuleType("trafilatura")
    _trafilatura.extract = lambda *args, **kwargs: None
    _trafilatura.extract_metadata = lambda *args, **kwargs: None
    sys.modules["trafilatura"] = _trafilatura

# Import trawlr only after the dependency stubs above are in place.
from trawlr.storage import cache  # noqa: E402
from trawlr import server  # noqa: E402
from trawlr.discovery import searxng  # noqa: E402

server_app = server.mcp


def make_search_results(
    urls: list[str],
    prefix: str = "Result",
    unresponsive_engines: list | None = None,
) -> dict:
    """Build a fake searxng.search() response: {results, unresponsive_engines}."""
    return {
        "results": [
            {"title": f"{prefix} {i}", "url": url, "content": f"snippet for {url}"}
            for i, url in enumerate(urls, 1)
        ],
        "unresponsive_engines": unresponsive_engines or [],
    }


URLS_A = [
    "https://example.com/a1",
    "https://example.com/a2",
    "https://example.com/a3",
]

URLS_B = [
    "https://example.com/a2",
    "https://example.com/b1",
    "https://example.com/b2",
]

SCRAPE_CONTENT = {
    "https://example.com/a1": "# Page A1\n\nThis is the full content of page A1 with enough text to pass the minimum chunk size threshold for reranking.",
    "https://example.com/a2": "# Page A2\n\nThis is the full content of page A2 with enough text to pass the minimum chunk size threshold for reranking.",
    "https://example.com/a3": "# Page A3\n\nThis is the full content of page A3 with enough text to pass the minimum chunk size threshold for reranking.",
    "https://example.com/b1": "# Page B1\n\nThis is the full content of page B1 with enough text to pass the minimum chunk size threshold for reranking.",
    "https://example.com/b2": "# Page B2\n\nThis is the full content of page B2 with enough text to pass the minimum chunk size threshold for reranking.",
}


import httpx as _httpx  # noqa: E402

_REAL_ASYNC_CLIENT = _httpx.AsyncClient
PUBLIC_TEST_IP = "93.184.215.14"


def mock_transport(handler):
    """Patch the safe public fetcher to answer from `handler(request)`.

    Requests arrive pinned to an IP; the original hostname is in the Host header.
    """
    from unittest.mock import patch
    from trawlr.http import public

    def client(**kwargs):
        return _REAL_ASYNC_CLIENT(transport=_httpx.MockTransport(handler), **kwargs)

    return patch.object(public, "_client", client)


@pytest.fixture(autouse=True)
def _no_live_public_fetches():
    """Unmocked safe-fetcher requests fail fast instead of reaching the network."""
    def refuse(request):
        raise _httpx.ConnectError("network disabled in tests", request=request)

    with mock_transport(refuse):
        yield


@pytest.fixture(autouse=True)
def _no_live_searxng(monkeypatch):
    """Unit tests patch SearXNG responses without reaching a running service."""
    monkeypatch.setattr(searxng, "SEARXNG_URL", "http://127.0.0.1:1")


@pytest.fixture(autouse=True)
def fake_dns(monkeypatch):
    """Resolve every hostname to one public IP so tests never touch real DNS.

    Tests override entries in the returned dict to simulate private answers
    (map a host to an IP string) or lookup failures (map it to an OSError).
    """
    import socket
    from trawlr.http import validators

    answers: dict[str, object] = {}

    async def resolve(host):
        answer = answers.get(host, PUBLIC_TEST_IP)
        if isinstance(answer, BaseException):
            raise answer
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (answer, 0))]

    monkeypatch.setattr(validators, "_getaddrinfo", resolve)
    return answers


@pytest_asyncio.fixture(autouse=True)
async def _fake_valkey():
    """Swap the cache module's backing client with a fresh fakeredis
    instance for every test. Autouse so tests don't have to opt in."""
    import fakeredis.aioredis

    fake = fakeredis.aioredis.FakeRedis(decode_responses=True)
    cache.set_client(fake)
    try:
        yield fake
    finally:
        await fake.flushall()
        await fake.aclose()
        cache.set_client(None)
