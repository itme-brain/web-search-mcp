"""Short-lived robots, sitemap, and navigation snapshots for a single site."""

from __future__ import annotations

import asyncio
from collections import deque
import gzip
import io
import json
import logging
import math
import re
from urllib.parse import quote, unquote, urljoin, urlsplit

import httpx
from lxml import etree, html

from web_search_mcp.common import _normalize_url
from web_search_mcp.discovery.provider import Provider, ProviderError, SearchRequest, plain_text, public_url
from web_search_mcp.extraction.blocks import block_diagnostic
from web_search_mcp.extraction.html import _build_document_metadata, _extract_markdown
from web_search_mcp.http.site import AGENT, SiteFetchError, fetch, origin_of
from web_search_mcp.ranking.terms import query_terms
from web_search_mcp.storage.cache import discovery_cache

log = logging.getLogger("web-search-mcp")
SITE_TIMEOUT = 3.5
MAX_SITEMAP_URLS = 3000
_MAX_SITEMAPS = 3
_MAX_SITEMAP_BYTES = 2 * 1024 * 1024
_MAX_SEARCH_INDEX_BYTES = 5 * 1024 * 1024
_MAX_NAV_LINKS = 100
_ESCAPED_OCTET = re.compile(r"%([0-9a-fA-F]{2})")


def _robots_path(value: str) -> str:
    def normalize_octet(match: re.Match) -> str:
        character = chr(int(match[1], 16))
        if character in "-._~" or character.isascii() and character.isalnum():
            return character
        return match[0].upper()

    return _ESCAPED_OCTET.sub(normalize_octet, quote(value, safe="/:?#[]@!$&'()*+,;=%"))


def _match_rule(rule: str, path: str) -> bool:
    anchored = rule.endswith("$")
    parts = rule.removesuffix("$").split("*") if anchored else rule.split("*")
    if not path.startswith(parts[0]):
        return False
    if len(parts) == 1:
        return not anchored or path == parts[0]
    pos = len(parts[0])
    end = len(path)
    if anchored:
        suffix = parts.pop()
        if not path.endswith(suffix):
            return False
        end -= len(suffix)
    for part in parts[1:]:
        found = path.find(part, pos, end)
        if found < 0:
            return False
        pos = found + len(part)
    return pos <= end


def _parse_robots(body: str) -> dict:
    groups: list[tuple[list[str], list[tuple[str, bool]], float]] = []
    agents: list[str] = []
    rules: list[tuple[str, bool]] = []
    delay = 0.2
    has_rules = False
    sitemaps: list[str] = []
    for line in body.splitlines():
        key, _, value = line.split("#", 1)[0].partition(":")
        key, value = key.strip().lower(), value.strip()
        if key == "sitemap" and value and len(sitemaps) < 16:
            sitemaps.append(value)
        elif key == "user-agent" and value:
            if has_rules:
                groups.append((agents, rules, delay))
                agents, rules, delay = [], [], 0.2
                has_rules = False
            agents.append(value.casefold())
        elif agents and key in {"allow", "disallow", "crawl-delay", "request-rate"}:
            has_rules = True
            if key in {"allow", "disallow"} and value.startswith("/"):
                rules.append((_robots_path(value), key == "allow"))
            elif key == "crawl-delay":
                try:
                    seconds = float(value)
                    if math.isfinite(seconds):
                        delay = max(delay, seconds)
                except ValueError:
                    continue
            elif key == "request-rate":
                count, _, seconds = value.partition("/")
                try:
                    interval = float(seconds) / int(count)
                    if math.isfinite(interval):
                        delay = max(delay, interval)
                except (ValueError, ZeroDivisionError):
                    continue
    if agents:
        groups.append((agents, rules, delay))
    matching = [group for group in groups if AGENT in group[0]]
    matching = matching or [group for group in groups if "*" in group[0]]
    active_rules = [rule for _, entries, _ in matching for rule in entries]
    if len(active_rules) > 512:
        raise SiteFetchError("Site robots rules exceeded the processing limit")
    return {
        "rules": active_rules,
        "delay": max((seconds for _, _, seconds in matching), default=0.2),
        "sitemaps": sitemaps,
    }


def allows(policy: dict, url: str) -> bool:
    path = _robots_path(httpx.URL(url).raw_path.decode("ascii"))
    matches = [
        (len(rule.replace("*", "").removesuffix("$")), allow)
        for rule, allow in policy["rules"] if _match_rule(rule, path)
    ]
    return max(matches, default=(0, True))[1]


async def site_policy(origin: str) -> dict:
    async def load() -> dict:
        async with asyncio.timeout(SITE_TIMEOUT), httpx.AsyncClient(trust_env=False) as client:
            document = await fetch(client, origin + "/robots.txt", origin=origin, max_bytes=512 * 1024,
                                   accept="text/plain")
            if document is None:
                return _parse_robots("")
            body, content_type, _ = document
            if "text/html" in content_type.lower():
                raise SiteFetchError("Site returned HTML for robots.txt")
            return _parse_robots(body.decode("utf-8-sig", errors="replace"))

    return await discovery_cache.get_or_load(f"site:robots:{origin}", load)


def _same_site(url: str, origin: str) -> bool:
    if not public_url(url):
        return False
    try:
        return origin_of(url) in {origin, origin.replace("http://", "https://", 1)}
    except (SiteFetchError, httpx.InvalidURL):
        return False


def _sitemap_locations(data: bytes):
    if data.startswith(b"\x1f\x8b"):
        with gzip.GzipFile(fileobj=io.BytesIO(data)) as compressed:
            data = compressed.read(_MAX_SITEMAP_BYTES + 1)
        if len(data) > _MAX_SITEMAP_BYTES:
            raise SiteFetchError("Expanded sitemap exceeded the byte limit")
    root = etree.fromstring(data, parser=etree.XMLParser(resolve_entities=False, no_network=True))
    if root.tag.rsplit("}", 1)[-1] not in {"sitemapindex", "urlset"}:
        raise SiteFetchError("Expected a sitemap document")
    entries = (loc.text.strip() for loc in root.iterfind("./{*}*/{*}loc") if loc.text)
    return root.tag.rsplit("}", 1)[-1] == "sitemapindex", entries


def _sphinx_index(root, base_url: str, origin: str) -> str | None:
    scripts = root.xpath("//script/@src")
    if not any(urlsplit(script).path.endswith(("documentation_options.js", "sphinx_highlight.js")) for script in scripts):
        return None
    for action in root.xpath("//form/@action"):
        search_url = urljoin(base_url, action)
        if urlsplit(search_url).path.endswith("/search.html") and _same_site(search_url, origin):
            return urljoin(search_url, "searchindex.js")
    return None


async def sitemap_urls(origin: str, policy: dict) -> list[str]:
    async def load() -> dict:
        declared = [urljoin(origin + "/", url) for url in policy["sitemaps"]]
        pending = deque(url for url in (declared or [origin + "/sitemap.xml"]) if _same_site(url, origin))
        visited = set()
        urls = {}
        async with httpx.AsyncClient(trust_env=False) as client, asyncio.timeout(SITE_TIMEOUT):
            while pending and len(visited) < _MAX_SITEMAPS and len(urls) < MAX_SITEMAP_URLS:
                url = pending.popleft()
                if url in visited or not allows(policy, url):
                    continue
                visited.add(url)
                try:
                    document = await fetch(
                        client, url, origin=origin, max_bytes=_MAX_SITEMAP_BYTES, delay=policy["delay"],
                        accept="application/xml,text/xml,application/gzip", allowed=lambda url: allows(policy, url),
                    )
                    if document is None:
                        continue
                    is_index, entries = _sitemap_locations(document[0])
                except (etree.LxmlError, OSError) as exc:
                    log.debug("invalid sitemap %s: %s", url, type(exc).__name__)
                    continue
                if is_index:
                    for child in entries:
                        if _same_site(child, origin) and child not in pending:
                            pending.append(child)
                            if len(pending) >= 16:
                                break
                else:
                    for page in entries:
                        if _same_site(page, origin) and allows(policy, page):
                            urls.setdefault(_normalize_url(page), page)
                            if len(urls) >= MAX_SITEMAP_URLS:
                                break
        return {"urls": list(urls.values())}

    return (await discovery_cache.get_or_load(f"site:sitemap:{origin}", load))["urls"]


async def navigation(url: str, origin: str, policy: dict) -> dict:
    if not allows(policy, url):
        return {"title": None, "links": [], "visited": False}

    async def load() -> dict:
        async with asyncio.timeout(SITE_TIMEOUT), httpx.AsyncClient(trust_env=False) as client:
            document = await fetch(
                client, url, origin=origin, max_bytes=512 * 1024, delay=policy["delay"],
                accept="text/html", allowed=lambda url: allows(policy, url),
            )
        if document is None:
            return {"title": None, "links": [], "visited": True}
        body, _, final_url = document
        if block_diagnostic(body[:4000].decode("utf-8", errors="replace")):
            raise SiteFetchError("Site returned an access challenge")
        root = html.fromstring(body)
        title = plain_text(root.xpath("string(//title)"), 400) or None
        anchors = root.xpath("//nav//a[@href] | //*[@role='navigation']//a[@href]")
        anchors.extend(root.xpath("//a[@href]"))
        links = {}
        for anchor in anchors:
            href = urljoin(final_url, anchor.get("href").strip()).split("#", 1)[0]
            if _same_site(href, origin) and allows(policy, href):
                links.setdefault(_normalize_url(href), {"url": href, "title": plain_text(anchor.text_content(), 400)})
                if len(links) >= _MAX_NAV_LINKS:
                    break
        return {
            "title": title, "links": list(links.values()), "visited": True,
            "search_index": _sphinx_index(root, final_url, origin),
        }

    return await discovery_cache.get_or_load(f"site:nav:{url}", load)


async def sphinx_matches(url: str, origin: str, policy: dict, terms: set[str]) -> list[tuple[str, str, set[str], int]]:
    """Read the published Sphinx search data as bounded JSON."""
    async def load() -> dict:
        async with asyncio.timeout(SITE_TIMEOUT), httpx.AsyncClient(trust_env=False) as client:
            response = await fetch(
                client, url, origin=origin, max_bytes=_MAX_SEARCH_INDEX_BYTES, delay=policy["delay"],
                accept="application/javascript", allowed=lambda target: allows(policy, target),
            )
        if response is None:
            return {"documents": [], "terms": {}}
        body, _, final_url = response
        payload = body.decode("utf-8-sig").strip().removesuffix(";").rstrip()
        if not (payload.startswith("Search.setIndex(") and payload.endswith(")")):
            raise SiteFetchError("Expected published Sphinx search data")
        index = json.loads(payload.removeprefix("Search.setIndex(")[:-1])
        if not isinstance(index, dict):
            raise SiteFetchError("Invalid Sphinx search data")
        paths = index.get("docurls")
        if not paths:
            paths = [name + ".html" for name in index["docnames"][:MAX_SITEMAP_URLS]]
        documents = [
            [urljoin(final_url, path), plain_text(title, 400)]
            for path, title in zip(paths[:MAX_SITEMAP_URLS], index["titles"])
        ]
        symbols: dict[str, list[int]] = {}
        objects = index.get("objects")
        if isinstance(objects, dict):
            for namespace, entries in objects.items():
                if not isinstance(entries, list):
                    continue
                for entry in entries:
                    if isinstance(entry, list) and len(entry) == 5 and isinstance(entry[-1], str):
                        name = entry[-1].casefold()
                        symbols.setdefault(name, []).append(entry[0])
                        if namespace:
                            symbols.setdefault(f"{namespace.casefold()}.{name}", []).append(entry[0])
        return {
            "documents": documents, "symbols": symbols,
            **{field: index[field] for field in ("terms", "titleterms") if isinstance(index.get(field), dict)},
        }

    snapshot = await discovery_cache.get_or_load(f"site:sphinx:v2:{url}", load)
    documents = snapshot["documents"]
    matches: dict[int, set[str]] = {}
    symbol_matches: dict[int, int] = {}
    for term in terms:
        for field in ("terms", "titleterms", "symbols"):
            positions = snapshot.get(field, {}).get(term, [])
            if isinstance(positions, int):
                positions = [positions]
            if not isinstance(positions, list):
                continue
            for position in positions[:MAX_SITEMAP_URLS]:
                if isinstance(position, int) and 0 <= position < len(documents):
                    matches.setdefault(position, set()).add(term)
                    if field == "symbols":
                        symbol_matches[position] = symbol_matches.get(position, 0) + 1
    return [
        (page, title, hits, symbol_matches.get(position, 0)) for position, hits in matches.items()
        for page, title in [documents[position]] if _same_site(page, origin) and allows(policy, page)
    ]


def page_label(url: str) -> str:
    path = urlsplit(url).path.rstrip("/")
    leaf = unquote(path.rsplit("/", 1)[-1]).removesuffix(".html").removesuffix(".htm")
    if leaf.lower() == "index":
        leaf = unquote(path.rsplit("/", 1)[0].rsplit("/", 1)[-1])
    return re.sub(r"[-_]+", " ", leaf).strip() or urlsplit(url).hostname or url


async def scrape_site_page(url: str, *, check_robots: bool = True) -> dict:
    """Fetch a public site page with the bounded site transport."""
    origin = origin_of(url)
    policy = await site_policy(origin) if check_robots else {"rules": [], "delay": 0.2}
    if not allows(policy, url):
        return {"content": None, "metadata": {"diagnostic": "robots_disallowed"}}
    async with asyncio.timeout(SITE_TIMEOUT), httpx.AsyncClient(trust_env=False) as client:
        document = await fetch(
            client, url, origin=origin, max_bytes=_MAX_SITEMAP_BYTES, delay=policy["delay"],
            accept="text/html,text/plain", allowed=lambda target: allows(policy, target),
        )
    if document is None:
        return {"content": None, "metadata": {"diagnostic": "fetch_failed"}}
    payload, content_type, final_url = document
    body = payload.decode("utf-8", errors="replace")
    if diagnostic := block_diagnostic(body[:6000]):
        return {"content": None, "metadata": {"diagnostic": diagnostic}}
    if "text/plain" in content_type:
        content = body
    else:
        content = await asyncio.to_thread(_extract_markdown, {"html": body})
    return {
        "content": content,
        "metadata": _build_document_metadata(body, content, requested_url=url, final_url=final_url),
    }


class SiteDirectory(Provider):
    """Match a query against a site's published URLs and navigation labels."""

    name = "site"
    categories = ()
    timeout = 4

    def __init__(self, host: str):
        super().__init__()
        self.origin = origin_of(f"https://{host}/")
        self.domains = (host,)

    def cache_key(self, request):
        return (*super().cache_key(request), self.origin)

    def classify_error(self, error: Exception) -> ProviderError:
        if isinstance(error, SiteFetchError):
            return ProviderError(error.kind, str(error))
        return super().classify_error(error)

    async def search(self, client, request: SearchRequest):
        terms = {term.casefold() for term in query_terms(request.query)}
        if not terms:
            return []
        policy = await site_policy(self.origin)
        try:
            urls = {url: page_label(url) for url in await sitemap_urls(self.origin, policy)}
        except (SiteFetchError, httpx.HTTPError, TimeoutError, OSError):
            urls = {}
        indexed: dict[str, tuple[set[str], int]] = {}
        if not any(terms & set(re.findall(r"\w+", label.casefold())) for label in urls.values()):
            root = await navigation(self.origin + "/", self.origin, policy)
            urls.update((link["url"], link["title"] or page_label(link["url"])) for link in root["links"])
            if index := root.get("search_index"):
                try:
                    matches = await sphinx_matches(index, self.origin, policy, terms)
                except (SiteFetchError, httpx.HTTPError, TimeoutError, OSError, ValueError, KeyError, TypeError):
                    matches = []
                for url, title, hits, symbols in matches:
                    urls[url] = title or page_label(url)
                    indexed[url] = hits, symbols
        scored = []
        for url, label in urls.items():
            path = unquote(urlsplit(url).path).casefold().strip("/")
            title = label.casefold()
            lexical = {term for term in terms if term in title or term in path}
            hits, symbols = indexed.get(url, (set(), 0))
            if lexical or hits:
                scored.append(((len(lexical | hits), symbols, len(lexical), -len(path)), url, label))
        scored.sort(key=lambda item: item[0], reverse=True)
        return [result for _, url, label in scored[:request.limit]
                if (result := self.result(url, label, f"Listed by {self.domains[0]} at {urlsplit(url).path}"))]
