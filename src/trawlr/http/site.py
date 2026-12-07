"""Bounded, same-origin fetches for discovered site metadata and navigation."""

from __future__ import annotations

import asyncio
from collections import OrderedDict
from collections.abc import Callable
import ipaddress
import socket
from urllib.parse import urljoin
from weakref import WeakValueDictionary

import httpx

from trawlr import __version__
from trawlr.config.settings import settings
from trawlr.http.policy import retry_after_seconds
from trawlr.http.validators import is_blocked_ip

AGENT = "trawlr"
_PROJECT_URL = "https://github.com/itme-brain/trawlr"
_locks: WeakValueDictionary[str, asyncio.Lock] = WeakValueDictionary()
_last_request: OrderedDict[str, float] = OrderedDict()
_cooldowns: OrderedDict[str, float] = OrderedDict()


class SiteFetchError(Exception):
    """Site refused or could not supply a bounded response."""

    def __init__(self, message: str, *, kind: str = "unavailable"):
        super().__init__(message)
        self.kind = kind


def origin_of(url: str) -> str:
    parsed = httpx.URL(url)
    host = parsed.host.rstrip(".")
    if (
        parsed.scheme not in {"http", "https"} or not host or ("." not in host and ":" not in host)
        or parsed.userinfo or parsed.port not in {None, 80, 443}
        or host.endswith((".localhost", ".local", ".internal"))
    ):
        raise SiteFetchError("Expected a public HTTP(S) site")
    return str(parsed.copy_with(path="/", query=None, fragment=None)).rstrip("/")


async def _public_ip(host: str) -> str:
    loop = asyncio.get_running_loop()
    records = await loop.getaddrinfo(host, None, type=socket.SOCK_STREAM)
    addresses = [ipaddress.ip_address(row[4][0]) for row in records]
    if not addresses or any(is_blocked_ip(address) for address in addresses):
        raise SiteFetchError("Site resolves to a non-public address")
    return str(next((address for address in addresses if address.version == 4), addresses[0]))


def _remember(cache: OrderedDict, host: str, value: float) -> None:
    cache[host] = value
    cache.move_to_end(host)
    if len(cache) > 512:
        cache.popitem(last=False)


async def fetch(
    client: httpx.AsyncClient, url: str, *, origin: str, max_bytes: int,
    delay: float = 0.2, accept: str = "*/*",
    allowed: Callable[[str], bool] | None = None,
) -> tuple[bytes, str, str] | None:
    """Read one public resource with pinned DNS and same-host redirects."""
    host = httpx.URL(origin).host
    origins = {origin, origin.replace("http://", "https://", 1)}
    if origin_of(url) not in origins:
        raise SiteFetchError("Resource is outside the site origin")
    lock = _locks.setdefault(host, asyncio.Lock())
    clock = asyncio.get_running_loop().time
    async with lock:
        address = await _public_ip(host)
        for _ in range(3):
            if allowed is not None and not allowed(url):
                raise SiteFetchError("Site robots rules disallow this path", kind="access_denied")
            now = clock()
            if _cooldowns.get(host, 0) > now:
                raise SiteFetchError("Site asked the client to back off", kind="rate_limited")
            await asyncio.sleep(max(0, _last_request.get(host, 0) + delay - now))
            _remember(_last_request, host, clock())
            original = httpx.URL(url)
            server_name = original.raw_host.decode("ascii")
            authority = f"[{server_name}]" if ":" in server_name else server_name
            if original.port is not None:
                authority += f":{original.port}"
            pinned = original.copy_with(host=address)
            contact = settings.search_contact.strip() or _PROJECT_URL
            async with client.stream(
                "GET", pinned, extensions={"sni_hostname": server_name},
                headers={
                    "Host": authority, "User-Agent": f"{AGENT}/{__version__} ({contact})", "Accept": accept,
                },
            ) as response:
                if response.is_redirect:
                    redirect = urljoin(url, response.headers.get("location", ""))
                    destination = origin_of(redirect)
                    if destination not in origins:
                        raise SiteFetchError("Site redirected outside its origin")
                    if original.scheme == "https" and not redirect.startswith("https://"):
                        raise SiteFetchError("Site redirected to an insecure URL")
                    url = redirect
                    continue
                if response.status_code in {404, 410}:
                    return None
                if response.status_code == 429 or "retry-after" in response.headers:
                    _remember(_cooldowns, host, clock() + retry_after_seconds(response.headers))
                if response.status_code != 200:
                    kind = {401: "access_denied", 403: "access_denied", 429: "rate_limited"}.get(
                        response.status_code, "unavailable",
                    )
                    raise SiteFetchError(f"Site returned HTTP {response.status_code}", kind=kind)
                data = bytearray()
                async for chunk in response.aiter_bytes(chunk_size=32768):
                    data.extend(chunk)
                    if len(data) > max_bytes:
                        raise SiteFetchError("Site response exceeded the byte limit")
                return bytes(data), response.headers.get("content-type", ""), url
    raise SiteFetchError("Site exceeded the redirect limit")
