"""Provider contract, normalization, and bounded upstream access."""

from __future__ import annotations

import asyncio
import ipaddress
import json
import math
import time
from dataclasses import dataclass
from datetime import datetime, timedelta
from html import unescape
from urllib.parse import urlsplit

import httpx
from lxml import etree, html

from trawlr.config.freshness import DateWindow, normalized_source_date
from trawlr.extraction.blocks import block_diagnostic
from trawlr.http.policy import identifying_user_agent, retry_after_seconds
from trawlr.http.validators import is_blocked_ip

_MAX_BODY_BYTES = 2 * 1024 * 1024


@dataclass(frozen=True)
class SearchRequest:
    query: str
    limit: int
    language: str | None = None
    time_range: str | None = None
    source_types: tuple[str, ...] = ()
    cutoff: datetime | None = None
    engines: tuple[str, ...] = ()
    include_domains: tuple[str, ...] = ()
    exclude_domains: tuple[str, ...] = ()
    intent: str = ""
    date_window: DateWindow | None = None

    def __post_init__(self) -> None:
        if self.date_window:
            object.__setattr__(self, "cutoff", self.date_window.start)

    @property
    def window_end(self) -> datetime | None:
        return self.date_window.end if self.date_window else None

    @property
    def inclusive_end(self) -> datetime | None:
        return self.window_end - timedelta(microseconds=1) if self.window_end else None


class ProviderError(Exception):
    """Stable error kind and optional upstream backoff."""

    def __init__(self, kind: str, detail: str, *, retry_after: float | None = None):
        super().__init__(detail)
        self.kind = kind
        self.retry_after = retry_after


def public_url(value: object) -> bool:
    """Reject malformed URLs, credentials, and non-public literal targets."""
    if not isinstance(value, str) or len(value) > 4096 or any(char.isspace() for char in value):
        return False
    try:
        parsed = urlsplit(value)
        host = (parsed.hostname or "").rstrip(".").lower()
        port = parsed.port
        if (
            parsed.scheme not in {"http", "https"} or not host or parsed.username is not None
            or port not in {None, 80, 443} or host.endswith((".localhost", ".local", ".internal"))
        ):
            return False
        try:
            return not is_blocked_ip(ipaddress.ip_address(host))
        except ValueError:
            return "." in host
    except ValueError:
        return False


def plain_text(value: object, limit: int) -> str:
    if not isinstance(value, str):
        return ""
    # Cap work before parsing snippets supplied by third parties.
    value = unescape(value[:limit * 4])
    if "<" in value:
        try:
            value = html.fragment_fromstring(value, create_parent=True).text_content()
        except (etree.ParserError, ValueError):
            pass
    return " ".join(value.split())[:limit].strip()


class Provider:
    """Implement search and return records through result()."""

    name: str
    categories: tuple[str, ...]
    domains: tuple[str, ...] = ()
    source_types: tuple[str, ...] = ("web",)
    filters: tuple[str, ...] = ()
    dated_results: bool = False
    supports_headlines: bool = False
    timeout: float = 3
    min_interval: float = 1
    rate_limit_cooldown: float = 60
    max_results: int = 20
    max_concurrent_requests: int = 1
    cache_empty_results: bool = True

    def __init__(self) -> None:
        self._active_requests = 0
        self._next_request = 0.0
        self._cooldown_until = 0.0
        self._failures = 0
        self._last_error: str | None = None
        self._last_success: float | None = None

    def supports(self, request: SearchRequest) -> bool:
        return True

    def cache_key(self, request: SearchRequest) -> tuple:
        language = request.language if "language" in self.filters else None
        window = None
        if "time_range" in self.filters:
            window = request.date_window.cache_key() if request.date_window else request.time_range
        return self.name, request.query, request.limit, language, window

    def select(self, results: list[dict], request: SearchRequest) -> list[dict]:
        """Apply any request-dependent selection to the cached response."""
        return results[:request.limit]

    def health(self) -> dict:
        remaining = max(0.0, self._cooldown_until - time.monotonic())
        return {
            "status": "cooldown" if remaining else (
                "degraded" if self._last_error else "ok" if self._last_success else "unknown"
            ),
            "categories": self.categories,
            "filters": self.filters,
            "timeout_seconds": self.timeout,
            "min_interval_seconds": self.min_interval,
            "last_success": self._last_success,
            "last_error": self._last_error,
            "retry_after_seconds": math.ceil(remaining),
        }

    def _back_off(self, seconds: float) -> None:
        if math.isfinite(seconds):
            self._cooldown_until = max(self._cooldown_until, time.monotonic() + seconds)

    def classify_error(self, error: Exception) -> ProviderError:
        if isinstance(error, ProviderError):
            return error
        if isinstance(error, (httpx.TimeoutException, TimeoutError)):
            return ProviderError("timeout", "Provider deadline exceeded")
        if isinstance(error, httpx.HTTPStatusError):
            status = error.response.status_code
            headers = error.response.headers
            retry_after = retry_after_seconds(headers) if "retry-after" in headers else None
            if status == 429 or (status == 403 and ("retry-after" in headers or headers.get("x-ratelimit-remaining") == "0")):
                reset = headers.get("x-ratelimit-reset")
                if reset and reset.isdecimal() and len(reset) < 12:
                    retry_after = max(retry_after or 0, int(reset) - time.time())
                return ProviderError(
                    "rate_limited", f"HTTP {status}", retry_after=retry_after or self.rate_limit_cooldown,
                )
            if status in {401, 403, 451}:
                return ProviderError("access_denied", f"HTTP {status}", retry_after=300)
            if status >= 500:
                return ProviderError("unavailable", f"HTTP {status}", retry_after=retry_after)
            return ProviderError("request_rejected", f"HTTP {status}")
        if isinstance(error, httpx.TransportError):
            return ProviderError("unavailable", "Connection failed")
        if isinstance(error, (ValueError, TypeError, KeyError, AttributeError, etree.LxmlError)):
            return ProviderError("invalid_response", "Unexpected provider response")
        return ProviderError("internal_error", "Provider search failed")

    async def run(self, client: httpx.AsyncClient, request: SearchRequest, *, timeout: float) -> dict:
        now = time.monotonic()
        if now < self._cooldown_until:
            raise ProviderError("cooldown", f"Provider cooling down after {self._last_error or 'upstream backoff'}")
        if self._active_requests >= self.max_concurrent_requests or now < self._next_request:
            raise ProviderError("local_rate_limit", "Provider request allowance in use")

        self._active_requests += 1
        try:
            async with asyncio.timeout(min(self.timeout, timeout)):
                results = await self.search(client, request)
        except Exception as exc:
            error = self.classify_error(exc)
            if error.kind != "request_rejected":
                self._last_error = error.kind
                self._failures = min(self._failures + 1, 6)
                self._back_off(max(error.retry_after or 0, 2 ** self._failures))
            raise error from None
        else:
            self._last_success = time.time()
            self._last_error = None
            self._failures = 0
            return {"results": results}
        finally:
            self._active_requests -= 1
            self._next_request = time.monotonic() + self.min_interval

    async def search(self, client: httpx.AsyncClient, request: SearchRequest) -> list[dict]:
        raise NotImplementedError

    def result(
        self, url: object, title: object, snippet: object = None, date: object = None,
    ) -> dict | None:
        title = plain_text(title, 400)
        if not title or not public_url(url):
            return None
        result = {"url": url, "title": title, "content": plain_text(snippet, 3200) or title, "provider": self.name}
        if published := normalized_source_date(date):
            result["publishedDate"] = published
        return result

    async def fetch(
        self, client: httpx.AsyncClient, url: str, params: dict | None = None, *,
        response_type: str = "json", headers: dict | None = None, allow_missing: bool = False,
        json_body: dict | None = None,
    ):
        """GET `url` (or POST `json_body` to it) and parse a bounded response."""
        request_headers = {
            "User-Agent": identifying_user_agent(),
            "Accept": "application/json" if response_type == "json" else "application/xml, text/xml, */*;q=0.1",
            **(headers or {}),
        }
        method = "GET" if json_body is None else "POST"
        async with client.stream(method, url, params=params, headers=request_headers, json=json_body) as response:
            if allow_missing and response.status_code == 404:
                return None
            response.raise_for_status()
            body = bytearray()
            async for chunk in response.aiter_bytes(chunk_size=65536):
                body.extend(chunk)
                if len(body) > _MAX_BODY_BYTES:
                    raise ProviderError("response_too_large", "Provider response exceeded 2 MiB")
        prefix = body[:3000].decode("utf-8", errors="replace")
        if block_diagnostic(prefix):
            raise ProviderError("access_denied", "Provider returned an access challenge", retry_after=300)
        if response_type == "json":
            return json.loads(body)
        return etree.fromstring(body, parser=etree.XMLParser(resolve_entities=False, no_network=True))
