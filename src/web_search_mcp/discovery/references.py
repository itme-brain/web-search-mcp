"""Exact symbol lookup in a fixed set of published documentation indexes."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, replace
import json
import re
from urllib.parse import unquote, urljoin, urlsplit

import httpx
from lxml import html

from web_search_mcp.common import _match_domain
from web_search_mcp.discovery import javadoc
from web_search_mcp.discovery.provider import Provider, ProviderError, SearchRequest, plain_text
from web_search_mcp.discovery.sites import _same_site, sphinx_matches
from web_search_mcp.http.site import SiteFetchError, fetch
from web_search_mcp.ranking.terms import query_terms
from web_search_mcp.storage.cache import discovery_cache

_IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z_0-9]*(?:(?:\.|::|#|-)[A-Za-z_][A-Za-z_0-9]*)*")
_CODE_SHAPE = re.compile(r"::|[.#_-]|[a-z][A-Z]")
_VERSION_NUMBER = r"(\d{1,3}(?:\.\d{1,3}){0,2})(?![\w.])"
_MAX_INDEX_BYTES = 5 * 1024 * 1024
_MAX_ROWS = 20_000
_MAX_TERMS = 12
_INDEX_TIMEOUT = 3.8
STRONG_MATCH_BOOST = 0.16
_QUERY_MODIFIERS = {"api", "code", "docs", "documentation", "example", "guide", "reference", "usage", "version"}
_PERLDOC_VERSION = r"5\.\d{1,3}(?:\.\d{1,3})?"
_PERLDOC_VERSION_XPATH = "string((//a[contains(@class,'dropdown-toggle')])[1])"


@dataclass(frozen=True)
class ReferenceSource:
    name: str
    origin: str
    index: str
    prefixes: tuple[str, ...]
    hints: tuple[str, ...]
    format: str = "links"
    qualifier: str = ""
    version_xpath: str = ""

    @property
    def host(self) -> str:
        return urlsplit(self.origin).hostname or ""


SOURCES = (
    ReferenceSource("React", "https://react.dev", "/reference/react",
                    ("/reference/react/", "/reference/react-dom/"), ("react", "react-dom"), qualifier="react",
                    version_xpath="string(//a[@href='/versions'])"),
    ReferenceSource("MDN", "https://developer.mozilla.org", "/en-US/search-index.json",
                    ("/en-US/docs/Web/",), ("mdn", "javascript", "html", "css", "webapi"), format="mdn"),
    ReferenceSource("Rust", "https://doc.rust-lang.org", "/std/all.html",
                    ("/std/",), ("rust", "rustlang"), qualifier="std",
                    version_xpath="string(//*[contains(concat(' ', normalize-space(@class), ' '), ' version ')])"),
    ReferenceSource("cppreference C", "https://en.cppreference.com", "/c/index",
                    ("/c/",), ("c",)),
    ReferenceSource("cppreference C++", "https://en.cppreference.com", "/cpp/symbol_index",
                    ("/cpp/",), ("c++", "cpp"), qualifier="std"),
    ReferenceSource("Python", "https://docs.python.org", "/3/searchindex.js",
                    ("/3/",), ("python",), format="sphinx"),
    ReferenceSource("Java", javadoc.ORIGIN, "", ("/en/java/javase/",), ("java", "jdk", "javadoc"), format="javadoc"),
    ReferenceSource("Nix", "https://nix.dev", "/manual/nix/latest/language/builtins.html",
                    ("/manual/nix/",), ("nix",), format="nix-builtins", version_xpath="string(//title)"),
    ReferenceSource("Nixpkgs", "https://nixos.org", "/manual/nixpkgs/stable/",
                    ("/manual/nixpkgs/stable/",), ("nixpkgs",), format="nixpkgs"),
    ReferenceSource("Perl", "https://perldoc.perl.org", "/functions", ("/",),
                    ("perl", "perldoc"), format="perl-functions", version_xpath=_PERLDOC_VERSION_XPATH),
    ReferenceSource("Perl core modules", "https://perldoc.perl.org", "/modules", ("/",),
                    ("perl", "perldoc"), format="perl-modules", version_xpath=_PERLDOC_VERSION_XPATH),
)


def _key(text: str) -> str:
    return text.casefold().replace("::", ".").replace("#", ".").replace(".prototype.", ".")


def _query_symbols(query: str) -> dict[str, str]:
    terms = [term for term in _IDENTIFIER.findall(query)[:40] if term not in _QUERY_MODIFIERS and query_terms(term)]
    terms.sort(key=lambda term: not bool(_CODE_SHAPE.search(term)))
    return {_key(term): term for term in terms[:_MAX_TERMS]}


def _read_index(payload: bytes, source: ReferenceSource):
    if source.format == "mdn":
        entries = json.loads(payload)
        if not isinstance(entries, list):
            raise SiteFetchError("Expected an MDN search index", kind="invalid_response")
        rows = ((entry.get("url"), entry.get("title"), "") for entry in entries[:_MAX_ROWS] if isinstance(entry, dict))
        return rows, None, []
    root = html.fromstring(payload)
    version = root.xpath(source.version_xpath).strip().removeprefix("v").strip() if source.version_xpath else ""
    match = re.search(_VERSION_NUMBER, version)
    versions = []
    if source.format == "nix-builtins":
        def builtin_rows():
            for node in root.xpath("//dt[starts-with(@id,'builtins-')]"):
                anchor = node.get("id")
                title = "builtins." + anchor.removeprefix("builtins-")
                definition = node.getnext()
                signature = " ".join(node.text_content().split())[:200]
                summary = " ".join(definition.text_content().split())[:300] if definition is not None else ""
                yield f"#{anchor}", title, f"`{signature}` {summary}".strip()
        rows = builtin_rows()
    elif source.format == "nixpkgs":
        def library_rows():
            for node in root.xpath("//*[starts-with(@id,'function-library-')]"):
                anchor = node.get("id")
                title = anchor.removeprefix("function-library-")
                paragraph = node.xpath("string((ancestor::div[@class='section'][1]//p)[1])")
                yield f"#{anchor}", title, " ".join(paragraph.split())[:360]
        rows = library_rows()
    else:
        rows = ((link.get("href"), " ".join(link.text_content().split()), "") for link in root.iter("a"))
        if source.format in {"perl-functions", "perl-modules"}:
            endpoint = source.index.rsplit("/", 1)[-1]
            versions = [entry[1] for href in root.xpath("//a/@href")
                        if (entry := re.fullmatch(rf"/(5\.\d+\.\d+)/{endpoint}", href))]
    return rows, match[1] if match else None, versions


def _page_symbols(url: str, title: str, source: ReferenceSource) -> set[str]:
    if source.format in {"nix-builtins", "nixpkgs"}:
        return {_key(title), _key(title.rsplit(".", 1)[-1])} if _IDENTIFIER.fullmatch(title) else set()
    path = unquote(urlsplit(url).path.rstrip("/"))
    leaf = path.rsplit("/", 1)[-1].removesuffix(".html")
    if source.format == "mdn":
        parent = path.rsplit("/", 2)[-2]
        symbols = {leaf, f"{parent}.{leaf}"}
    elif source.qualifier and "." in leaf and source.name == "Rust":
        # Rustdoc names item files trait.Iterator.html, struct.Vec.html, etc.
        symbols = {leaf.split(".", 1)[-1]}
    else:
        symbols = {leaf}
    label = title.strip("` ").removesuffix("()")
    if _IDENTIFIER.fullmatch(label):
        symbols.update((label, label.rsplit("::", 1)[-1]))
    if source.qualifier:
        symbols.update(f"{source.qualifier}.{symbol}" for symbol in tuple(symbols))
    return {_key(symbol) for symbol in symbols if _IDENTIFIER.fullmatch(symbol)}


def _index_target(target: str, title: str, source: ReferenceSource) -> bool:
    path = urlsplit(target).path
    if not _same_site(target, source.origin) or not path.startswith(source.prefixes):
        return False
    if source.format == "perl-functions":
        return bool(re.fullmatch(rf"/(?:{_PERLDOC_VERSION}/)?functions/[\w-]+", path))
    if source.format == "perl-modules":
        if not re.fullmatch(r"[A-Za-z_][\w]*(?:::[A-Za-z_][\w]*)*", title):
            return False
        return bool(re.fullmatch(rf"/(?:{_PERLDOC_VERSION}/)?{re.escape(title)}", unquote(path)))
    return True


async def _snapshot(source: ReferenceSource) -> dict:
    url = source.origin + source.index

    async def load():
        async with httpx.AsyncClient(trust_env=False) as client:
            response = await fetch(client, url, origin=source.origin, max_bytes=_MAX_INDEX_BYTES)
        if response is None:
            return {}
        body, _, final_url = response
        pages: list[list[str]] = []
        seen: set[tuple[str, str]] = set()
        symbols: dict[str, list[int]] = {}
        rows, version, versions = _read_index(body, source)
        if source.format == "nix-builtins" and not version:
            series = re.match(r"/manual/nix/(\d+\.\d+)/", urlsplit(final_url).path)
            version = series[1] if series else None
        for href, label, excerpt in rows:
            if not isinstance(href, str) or not href:
                continue
            if href.startswith("#") and source.format not in {"nix-builtins", "nixpkgs"}:
                continue
            target = urljoin(final_url, href)
            title = plain_text(label, 240)
            if not title or (target, title) in seen or not _index_target(target, title, source):
                continue
            seen.add((target, title))
            for symbol in _page_symbols(target, title, source):
                positions = symbols.setdefault(symbol, [])
                if len(positions) < 8:
                    positions.append(len(pages))
            pages.append([target, title, excerpt])
            if len(pages) >= _MAX_ROWS:
                break
        return {"pages": pages, "symbols": symbols, "version": version, "versions": versions}

    return await discovery_cache.get_or_load(f"site:reference:v2:{url}", load)


def _named_sources(query: str) -> set[str]:
    words = set(re.findall(r"[a-z][a-z0-9+-]*", query.casefold()))
    return {source.name for source in SOURCES if words.intersection(source.hints)}


def _requested_version(query: str, source: ReferenceSource) -> str | None:
    names = "|".join(re.escape(hint) for hint in source.hints)
    match = re.search(rf"(?:\b(?:{names})\s*v?|\bversion\s+|\bv){_VERSION_NUMBER}", query, re.I)
    return match[1] if match else None


def strong_match(result: dict) -> bool:
    return result.get("reference_match", 0) >= STRONG_MATCH_BOOST


class ReferenceDocs(Provider):
    name = "documentation"
    categories = ("programming", "general")
    source_types = ("official_docs", "web")
    filters = ("domain",)
    domains = tuple(dict.fromkeys(source.host for source in SOURCES))
    timeout = 4.5
    min_interval = 0
    max_results = 12
    max_concurrent_requests = 4
    cache_empty_results = False

    def _sources(self, request):
        return [source for source in SOURCES if (
            (not request.include_domains or _match_domain(source.host, request.include_domains))
            and not _match_domain(source.host, request.exclude_domains)
        )]

    def supports(self, request):
        if not self._sources(request):
            return False
        terms = _query_symbols(request.query)
        return bool(terms) and (
            bool(request.include_domains) or request.intent == "technical_documentation"
            or len(terms) == 1 or any(_CODE_SHAPE.search(term) for term in terms.values())
            or bool(_named_sources(request.query))
        )

    def cache_key(self, request):
        return (*super().cache_key(request), "v2", request.include_domains, request.exclude_domains)

    def classify_error(self, error):
        if isinstance(error, SiteFetchError):
            return ProviderError(error.kind, str(error))
        return super().classify_error(error)

    async def search(self, client, request: SearchRequest):
        terms = _query_symbols(request.query)
        named = _named_sources(request.query)
        sources = [source for source in self._sources(request) if (
            request.include_domains or source.name in named
            or (source.format == "nixpkgs" and any(term.startswith("lib.") for term in terms))
            or (source.format == "javadoc" and any(re.match(r"[A-Z]|[\w.]+\.[A-Z]", term) for term in terms.values()))
            or source.format not in {"nixpkgs", "javadoc"}
        )]
        named_sources = [source for source in sources if source.name in named]
        if not request.include_domains and any(_requested_version(request.query, source) for source in named_sources):
            sources = named_sources

        async def lookup(source):
            source_terms = [term for term in terms if term not in source.hints]
            if not source_terms:
                return []
            async with asyncio.timeout(_INDEX_TIMEOUT):
                version = _requested_version(request.query, source)
                if source.format == "javadoc":
                    return [(source, *match) for match in await javadoc.matches(set(source_terms), version)]
                if source.format == "sphinx":
                    minor = version if version and re.fullmatch(r"3\.\d{1,2}", version) else None
                    index = f"/{minor}/searchindex.js" if minor else source.index
                    # Reuse Sphinx's published symbol lookup and cache.
                    matches = await sphinx_matches(
                        source.origin + index, source.origin, {"rules": [], "delay": 0.2}, set(source_terms),
                    )
                    return [
                        (source, url, title, hits, minor if minor and urlsplit(url).path.startswith(f"/{minor}/") else None, "")
                        for url, title, hits, symbols in matches if symbols
                    ]
                index_source = source
                if source.name == "Rust" and version and re.fullmatch(r"1\.\d{1,3}\.\d{1,3}", version):
                    prefix = f"/{version}/std/"
                    index_source = replace(source, index=prefix + "all.html", prefixes=(prefix,))
                if source.format == "nix-builtins" and version and re.fullmatch(r"\d{1,3}\.\d{1,3}(?:\.\d{1,3})?", version):
                    series = ".".join(version.split(".")[:2])
                    index_source = replace(source, index=f"/manual/nix/{series}/language/builtins.html")
                if source.format in {"perl-functions", "perl-modules"} and version and re.fullmatch(_PERLDOC_VERSION, version):
                    if version.count(".") == 1:
                        catalog = await _snapshot(source)
                        releases = [v for v in catalog.get("versions", []) if v.startswith(version + ".")]
                        if not releases:
                            return []
                        version = max(releases, key=lambda v: int(v.rsplit(".", 1)[-1]))
                    prefix = f"/{version}/functions/" if source.format == "perl-functions" else f"/{version}/"
                    index_source = replace(source, index=f"/{version}{source.index}", prefixes=(prefix,))
                snapshot = await _snapshot(index_source)
            matches = {}
            for term in source_terms:
                for position in snapshot.get("symbols", {}).get(term, ()):
                    matches.setdefault(position, set()).add(term)
            return [
                (source, url, title, hits, snapshot.get("version"), excerpt)
                for position, hits in matches.items() for url, title, excerpt in [snapshot["pages"][position]]
            ]

        groups = await asyncio.gather(*(lookup(source) for source in sources), return_exceptions=True)
        if groups and all(isinstance(group, Exception) for group in groups):
            raise groups[0]
        ranked = []
        for group in groups:
            if isinstance(group, BaseException):
                continue
            for source, url, title, hits, verified, excerpt in group:
                code_match = any(_CODE_SHAPE.search(terms.get(term, "")) for term in hits)
                contextual = source.name in named or bool(request.include_domains)
                strong = code_match or contextual or request.intent == "technical_documentation"
                label = f"{source.name} published reference"
                result = self.result(url, title, f"{label}. Matched {', '.join(terms[term] for term in sorted(hits))}.")
                if not result:
                    continue
                if excerpt:
                    result["content"] = excerpt
                    result["reference_excerpt"] = True
                result["reference_match"] = STRONG_MATCH_BOOST if strong else 0.035
                version = _requested_version(request.query, source)
                if version and (contextual or code_match) and not (
                    verified and (verified == version or verified.startswith(version + "."))
                ):
                    result["reference_version"] = f"Requested version {version} unverified"
                elif verified:
                    result["reference_version"] = verified
                ranked.append(((contextual, code_match, len(hits), source.format == "perl-functions", -len(url)), result))
        if any(code_match for (_, code_match, _, _, _), _ in ranked):
            ranked = [item for item in ranked if item[0][0] or item[0][1]]
        ranked.sort(key=lambda item: item[0], reverse=True)
        return [result for _, result in ranked[:request.limit]]
