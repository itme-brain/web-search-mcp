"""Fetch arbitrary public URLs with DNS pinning and a target check on every hop.

httpx's own redirect following would re-resolve each hop and connect wherever
it points, so a public URL could redirect into the Docker network or a cloud
metadata endpoint. Here every hop is resolved once, checked, and connected to
by IP, with the original hostname kept for the Host header and TLS (SNI and
certificate verification).
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from urllib.parse import urljoin

import httpx

from trawlr.http import validators

MAX_REDIRECTS = 5


def _client(**kwargs) -> httpx.AsyncClient:
    """Client factory; tests replace it to supply a mock transport."""
    return httpx.AsyncClient(**kwargs)


class ResponseTooLarge(ValueError):
    """Response body exceeded the caller's byte limit."""


def _pinned_request(
    client: httpx.AsyncClient, method: str, url: str, address: str, headers: dict[str, str],
) -> httpx.Request:
    original = httpx.URL(url)
    server_name = original.raw_host.decode("ascii")
    authority = f"[{server_name}]" if ":" in server_name else server_name
    if original.port is not None:
        authority += f":{original.port}"
    extensions = {"sni_hostname": server_name} if original.scheme == "https" else {}
    return client.build_request(
        method, original.copy_with(host=address),
        headers={**headers, "Host": authority}, extensions=extensions,
    )


@asynccontextmanager
async def open_stream(
    url: str, *, timeout: float, method: str = "GET",
    headers: dict[str, str] | None = None, max_redirects: int = MAX_REDIRECTS,
) -> AsyncIterator[tuple[httpx.Response, str]]:
    """Yield `(response, final_url)` for a streamed request to a public target.

    Raises `validators.UnsafeTargetError` when any hop resolves to non-public
    address space, and `httpx.TooManyRedirects` past `max_redirects`.
    """
    # trust_env=False: an environment proxy would resolve hosts itself and
    # defeat the pinning.
    async with _client(timeout=timeout, trust_env=False, follow_redirects=False) as client:
        for _ in range(max_redirects + 1):
            address = await validators.ensure_public_url(url)
            request = _pinned_request(client, method, url, address, headers or {})
            response = await client.send(request, stream=True)
            if response.is_redirect and response.headers.get("location"):
                location = response.headers["location"]
                await response.aclose()
                url = urljoin(url, location)
                validators.validate_urls([url], maximum=1)
                continue
            try:
                yield response, url
            finally:
                await response.aclose()
            return
    raise httpx.TooManyRedirects(f"exceeded {max_redirects} redirects")


async def read_bounded(response: httpx.Response, *, max_bytes: int, chunk_size: int = 65536) -> bytes:
    """Read a streamed body, refusing anything larger than `max_bytes`."""
    length = response.headers.get("content-length")
    if length is not None and length.isdigit() and int(length) > max_bytes:
        raise ResponseTooLarge(f"document is too large for local extraction ({length} bytes)")
    data = bytearray()
    async for chunk in response.aiter_bytes(chunk_size=chunk_size):
        data.extend(chunk)
        if len(data) > max_bytes:
            raise ResponseTooLarge(f"document is too large for local extraction (>{max_bytes} bytes)")
    return bytes(data)
