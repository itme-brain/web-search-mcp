"""Look up JDK types in Oracle's published indexes and verify member anchors."""

from __future__ import annotations

import json
import re
from urllib.parse import quote, urljoin

import httpx
from lxml import html

from web_search_mcp.http.site import SiteFetchError, fetch
from web_search_mcp.storage.cache import discovery_cache

ORIGIN = "https://docs.oracle.com"
_RELEASES = ORIGIN + "/en/java/javase/"
_MAX_PAGE_BYTES = 2 * 1024 * 1024
_MAX_TYPES = 7000
_MAX_MEMBER_PAGES = 2
_JAVA_NAME = re.compile(r"[A-Za-z_$][\w$]*(?:\.[A-Za-z_$][\w$]*)*")


async def _latest_release(client: httpx.AsyncClient) -> str | None:
    async def load():
        response = await fetch(client, _RELEASES, origin=ORIGIN, max_bytes=_MAX_PAGE_BYTES)
        if response is None:
            return {}
        root = html.fromstring(response[0])
        current = root.xpath("//h2[normalize-space()='Current Java SE Versions']/following-sibling::ul[1]//a/@href")
        releases = [
            int(match[1]) for href in current
            if (match := re.fullmatch(r"/en/java/javase/(\d{1,3})/(?:index\.html)?", href))
        ]
        return {"release": str(max(releases))} if releases else {}

    return (await discovery_cache.get_or_load("site:javadoc:current-release", load)).get("release")


async def _json_index(client: httpx.AsyncClient, root: str, name: str) -> list[dict]:
    url = urljoin(root, f"{name}-search-index.js")
    response = await fetch(client, url, origin=ORIGIN, max_bytes=_MAX_PAGE_BYTES)
    if response is None or response[2] != url:
        return []
    payload = response[0].decode("utf-8-sig").strip()
    opening = f"{name}SearchIndex"
    assignment = re.match(rf"{opening}\s*=\s*", payload)
    if not assignment:
        raise SiteFetchError("Expected a published Javadoc search index", kind="invalid_response")
    entries, _ = json.JSONDecoder().raw_decode(payload, assignment.end())
    if not isinstance(entries, list):
        raise SiteFetchError("Invalid Javadoc index entries", kind="invalid_response")
    return [entry for entry in entries if isinstance(entry, dict)]


async def _types(client: httpx.AsyncClient, release: str) -> list[list[str]]:
    root = f"{_RELEASES}{release}/docs/api/"

    async def load():
        packages = await _json_index(client, root, "package")
        modules = {
            entry["l"]: entry["m"] for entry in packages
            if isinstance(entry.get("l"), str) and isinstance(entry.get("m"), str)
            and _JAVA_NAME.fullmatch(entry["l"]) and _JAVA_NAME.fullmatch(entry["m"])
        }
        types = []
        for entry in (await _json_index(client, root, "type"))[:_MAX_TYPES]:
            package, name = entry.get("p"), entry.get("l")
            if not isinstance(package, str) or not isinstance(name, str) or not _JAVA_NAME.fullmatch(name):
                continue
            module = entry.get("m") or modules.get(package)
            if not _JAVA_NAME.fullmatch(package) or not isinstance(module, str) or not _JAVA_NAME.fullmatch(module):
                continue
            url = urljoin(root, f"{module}/{package.replace('.', '/')}/{name}.html")
            types.append([f"{package}.{name}", name, url])
        return {"types": types}

    snapshot = await discovery_cache.get_or_load(f"site:javadoc:types:{release}", load)
    return snapshot["types"]


async def _members(client: httpx.AsyncClient, url: str) -> list[list[str]]:
    async def load():
        response = await fetch(client, url, origin=ORIGIN, max_bytes=_MAX_PAGE_BYTES)
        if response is None or response[2] != url:
            return {"members": []}
        root = html.fromstring(response[0])
        details = root.xpath("//section[@id and contains(concat(' ',normalize-space(@class),' '),' detail ')]")
        members = []
        for node in details[:2048]:
            signature = node.xpath("string(.//div[contains(@class,'member-signature')])")
            description = node.xpath("string(.//div[@class='block'][1])")
            signature = " ".join(signature.split())[:360]
            excerpt = f"`{signature}` " + " ".join(description.split())[:280] if signature else ""
            members.append([node.get("id"), excerpt.strip()])
        return {"members": members}

    return (await discovery_cache.get_or_load(f"site:javadoc:members:v2:{url}", load))["members"]


async def matches(symbols: set[str], version: str | None) -> list[tuple[str, str, set[str], str, str]]:
    if version and not re.fullmatch(r"\d{1,3}(?:\.\d{1,3}){0,2}", version):
        return []
    async with httpx.AsyncClient(trust_env=False) as client:
        release = version.split(".", 1)[0] if version else await _latest_release(client)
        if not release:
            return []

        types = await _types(client, release)
        candidates = []
        for qualified, name, url in types:
            aliases = {qualified.casefold(), name.casefold(), name.rsplit(".", 1)[-1].casefold()}
            exact = aliases & symbols
            members = {symbol: symbol.rsplit(".", 1)[-1] for symbol in symbols
                       if "." in symbol and symbol.rsplit(".", 1)[0] in aliases}
            if exact or members:
                candidates.append((qualified, url, exact, members))

        # A fully qualified API name resolves before short names with multiple owners.
        candidates.sort(key=lambda row: any(term.startswith(row[0].casefold()) for term in row[2] | row[3].keys()),
                        reverse=True)
        results = []
        member_pages = 0
        for qualified, url, exact, members in candidates[:12]:
            member_hits = set()
            if members and member_pages < _MAX_MEMBER_PAGES:
                member_pages += 1
                for anchor, excerpt in await _members(client, url):
                    member = anchor.split("(", 1)[0].casefold()
                    hits = {symbol for symbol, name in members.items() if name == member}
                    if hits and not member_hits.intersection(hits):
                        member_hits.update(hits)
                        results.append((
                            f"{url}#{quote(anchor, safe='(),.$:-')}", f"{qualified}.{anchor}", hits, release, excerpt,
                        ))
            if exact and not member_hits:
                results.append((url, qualified, exact, release, ""))
        return results
