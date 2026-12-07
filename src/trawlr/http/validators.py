"""Input validation and normalization helpers."""

import asyncio
import fnmatch
import ipaddress
import socket
from urllib.parse import urlparse, urlsplit

from trawlr.http import urls as url_utils

VALID_TIME_RANGES = frozenset({"day", "week", "month", "year"})


def coerce_optional_str(value: str | None) -> str | None:
    """Undo accidental JSON-quoting from buggy MCP clients."""
    if value is None:
        return None
    stripped = value.strip().strip('"').strip("'").strip()
    if stripped.lower() in ("", "null", "none"):
        return None
    return stripped


def normalize_time_range(time_range: str | None) -> str | None:
    coerced = coerce_optional_str(time_range)
    if coerced is None:
        return None
    normalized = coerced.lower()
    if normalized not in VALID_TIME_RANGES:
        raise ValueError(f"invalid time_range: {time_range!r}. Expected one of {sorted(VALID_TIME_RANGES)}")
    return normalized


def validate_query(query: str) -> str:
    normalized = query.strip()
    if not normalized:
        raise ValueError("query must not be empty")
    return normalized


def validate_positive_int(name: str, value: int, *, maximum: int) -> int:
    if value < 1:
        raise ValueError(f"{name} must be >= 1")
    if value > maximum:
        raise ValueError(f"{name} must be <= {maximum}")
    return value


def is_public_http_url(value: object) -> bool:
    """Check a candidate URL and its literal address without resolving DNS."""
    if not isinstance(value, str) or len(value) > 4096 or any(char.isspace() for char in value):
        return False
    try:
        parsed = urlsplit(value)
        host = (parsed.hostname or "").rstrip(".").lower()
        if (
            parsed.scheme not in {"http", "https"} or not host or parsed.username is not None
            or parsed.port not in {None, 80, 443} or host.endswith((".localhost", ".local", ".internal"))
        ):
            return False
        try:
            return not is_blocked_ip(ipaddress.ip_address(host))
        except ValueError:
            return "." in host
    except ValueError:
        return False


def validate_urls(values: list[str], *, maximum: int) -> list[str]:
    """Check URL syntax and literal targets without touching DNS.

    Callers that fetch the URLs must still resolve them with
    `ensure_public_url` (or `validate_public_urls`) before connecting.
    """
    if not values:
        raise ValueError("urls must not be empty")
    if len(values) > maximum:
        raise ValueError(f"urls must contain at most {maximum} entries")
    normalized: list[str] = []
    for raw_url in values:
        value = raw_url.strip()
        parsed = urlparse(value)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ValueError(f"invalid URL: {raw_url!r}")
        reject_non_public_target(parsed.hostname, url=value)
        normalized.append(value)
    return normalized


async def validate_public_urls(values: list[str], *, maximum: int) -> list[str]:
    """Validate URL syntax, then confirm every host resolves only to public IPs."""
    normalized = validate_urls(values, maximum=maximum)
    await asyncio.gather(*(ensure_public_url(url) for url in normalized))
    return normalized


def is_blocked_ip(ip: ipaddress._BaseAddress) -> bool:
    return any((
        ip.is_private,
        ip.is_loopback,
        ip.is_link_local,
        ip.is_multicast,
        ip.is_reserved,
        ip.is_unspecified,
        not ip.is_global,
    ))


class UnsafeTargetError(ValueError):
    """URL points at, or could not be proven to avoid, non-public address space."""


class UnresolvableHostError(UnsafeTargetError):
    """The host has no usable DNS answer, so it cannot be proven public."""


def _unsafe(url: str) -> UnsafeTargetError:
    return UnsafeTargetError(f"URL resolves to a private or reserved target: {url!r}")


def reject_non_public_target(hostname: str | None, *, url: str) -> None:
    """Reject localhost names and literal non-public IPs. Does not resolve DNS."""
    if not hostname:
        raise ValueError(f"invalid URL: {url!r}")

    host = hostname.rstrip(".").lower()
    if host == "localhost" or host.endswith(".localhost"):
        raise _unsafe(url)

    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return
    if is_blocked_ip(ip):
        raise _unsafe(url)


async def _getaddrinfo(host: str) -> list:
    """Non-blocking resolver; a separate function so tests can replace it."""
    loop = asyncio.get_running_loop()
    return await loop.getaddrinfo(host, None, type=socket.SOCK_STREAM)


async def ensure_public_url(url: str) -> str:
    """Resolve the URL's host and return one public IP to connect to.

    Fails closed: a lookup error, an empty answer, or any non-public address
    rejects the URL. Connect to the returned address (DNS pinning) so the
    host cannot be re-resolved to a different target between check and use.
    """
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError(f"invalid URL: {url!r}")
    reject_non_public_target(parsed.hostname, url=url)
    host = parsed.hostname.rstrip(".").lower()
    try:
        return str(ipaddress.ip_address(host))
    except ValueError:
        pass
    try:
        records = await _getaddrinfo(host)
    except OSError as exc:
        raise UnresolvableHostError(f"could not resolve host for URL {url!r}: {exc}") from exc
    addresses = [
        ipaddress.ip_address(sockaddr[0])
        for family, _, _, _, sockaddr in records
        if family in {socket.AF_INET, socket.AF_INET6}
    ]
    if not addresses:
        raise UnresolvableHostError(f"could not resolve host for URL {url!r}")
    if any(is_blocked_ip(address) for address in addresses):
        raise _unsafe(url)
    return str(next((address for address in addresses if address.version == 4), addresses[0]))


def normalize_domains(domains: list[str] | None, *, field_name: str) -> list[str]:
    if not domains:
        return []
    normalized: list[str] = []
    seen: set[str] = set()
    for domain in domains:
        value = url_utils.canonical_hostname(domain)
        if not value:
            continue
        if "/" in value:
            raise ValueError(f"{field_name} entries must be bare domains, got {domain!r}")
        if value not in seen:
            seen.add(value)
            normalized.append(value)
    return normalized


def normalize_glob_patterns(patterns: list[str] | None, *, field_name: str) -> list[str]:
    if not patterns:
        return []
    normalized = [pattern.strip() for pattern in patterns if pattern.strip()]
    if not normalized:
        raise ValueError(f"{field_name} must not be empty when provided")
    return normalized


def match_domain(domain: str, patterns: list[str]) -> bool:
    host = url_utils.canonical_hostname(domain)
    host_registrable = url_utils.registrable_domain(host)
    for pattern in patterns:
        pat = url_utils.canonical_hostname(pattern)
        if not pat:
            continue
        if fnmatch.fnmatch(host, pat) or fnmatch.fnmatch(host_registrable, pat):
            return True
    return False
