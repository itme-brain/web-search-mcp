import json
from unittest.mock import AsyncMock

from fastmcp import Client
import pytest

from web_search_mcp import server
from web_search_mcp.discovery import federation, javadoc, references, sites
from web_search_mcp.discovery.provider import SearchRequest
from web_search_mcp.tools import search


@pytest.mark.parametrize(("query", "origin", "index", "resource", "expected"), [
    ("useEffect cleanup", "https://react.dev", "/reference/react",
     b'<a href="/reference/react/useEffect">useEffect</a>', "/reference/react/useEffect"),
    ("Array.flatMap", "https://developer.mozilla.org", "/en-US/search-index.json",
     json.dumps([
         {"title": "Array.prototype.flatMap()", "url": "/en-US/docs/Web/JavaScript/Array/flatMap"},
         {"title": "Observable: flatMap()", "url": "/en-US/docs/Web/API/Observable/flatMap"},
     ]).encode(), "/en-US/docs/Web/JavaScript/Array/flatMap"),
    ("Iterator", "https://doc.rust-lang.org", "/std/all.html",
     b'<a href="iter/trait.Iterator.html">iter::Iterator</a>', "/std/iter/trait.Iterator.html"),
    ("printf", "https://en.cppreference.com", "/c/index",
     b'<a href="/c/io/fprintf">printf()</a>', "/c/io/fprintf"),
])
async def test_documentation_matches_symbols_from_published_indexes(monkeypatch, query, origin, index, resource, expected):
    source = next(source for source in references.SOURCES if source.origin == origin and source.index == index)
    monkeypatch.setattr(references, "SOURCES", (source,))
    fetch = AsyncMock(return_value=(resource, "application/octet-stream", origin + index))
    monkeypatch.setattr(references, "fetch", fetch)
    provider = references.ReferenceDocs()
    first = await provider.search(None, SearchRequest(query, 5))
    second = await provider.search(None, SearchRequest(query + " usage", 5))
    assert [row["url"] for row in first] == [origin + expected]
    assert [row["url"] for row in second] == [origin + expected]
    fetch.assert_awaited_once()


async def test_mcp_search_keeps_exact_docs_hits_and_reports_unverified_versions(monkeypatch):
    source = next(source for source in references.SOURCES if source.name == "React")
    monkeypatch.setattr(references, "SOURCES", (source,))
    wikipedia = federation.catalogs.Wikipedia()
    wikipedia.min_interval = 0
    monkeypatch.setattr(wikipedia, "search", AsyncMock(return_value=[
        wikipedia.result("https://en.wikipedia.org/wiki/React_(software)", "React", "Overview of React and Hooks"),
    ]))
    monkeypatch.setattr(federation, "PROVIDERS", (references.ReferenceDocs(), wikipedia))
    monkeypatch.setattr(references, "fetch", AsyncMock(return_value=(
        b'<a href="/versions">v<span>19.3</span></a><a href="/reference/react/useEffect">useEffect</a>',
        "text/html", "https://react.dev/reference/react",
    )))
    monkeypatch.setattr(search, "_validate_urls", lambda urls, **kwargs: urls)
    scrape = AsyncMock(return_value={"content": None})
    monkeypatch.setattr(search, "_scrape_cached", scrape)

    async def rerank(query, documents):
        # The exact reference still qualifies if a broad result scores higher.
        return [(idx, 0.01 if "useEffect" in document else 0.5) for idx, document in enumerate(documents)]

    monkeypatch.setattr(search, "_rerank_scored", rerank)
    memory = AsyncMock()
    monkeypatch.setattr(search.semantic, "search", memory)

    async with Client(server.mcp) as client:
        for query in ("useEffect cleanup", "React 18 useEffect cleanup"):
            reply = await client.call_tool("search", {"query": query})
            results = reply.structured_content["results"]
            assert [row["url"] for row in results] == [
                "https://react.dev/reference/react/useEffect", "https://en.wikipedia.org/wiki/React_(software)",
            ]
            assert reply.structured_content["meta"]["scrape_top"] == 1
        assert results[0]["metadata"]["reference_version"] == "Requested version 18 unverified"
        reply = await client.call_tool("search", {"query": "React 19 useEffect cleanup"})
        assert reply.structured_content["results"][0]["metadata"]["reference_version"] == "19.3"
    memory.assert_not_called()
    assert {call.args[0] for call in scrape.await_args_list} == {"https://react.dev/reference/react/useEffect"}


async def test_qualified_python_symbol_uses_requested_minor_version(monkeypatch):
    index_url = "https://docs.python.org/3.12/searchindex.js"
    index = {"docnames": ["library/asyncio-task"], "titles": ["Coroutines and tasks"],
             "objects": {"asyncio": [[0, 0, 1, "", "TaskGroup"]]}}
    fetch = AsyncMock(return_value=(
        f"Search.setIndex({json.dumps(index)})".encode(), "application/javascript", index_url,
    ))
    monkeypatch.setattr(sites, "fetch", fetch)
    provider = references.ReferenceDocs()
    rows = await provider.search(None, SearchRequest(
        "Python 3.12 asyncio.TaskGroup", 5, include_domains=("docs.python.org",),
    ))
    assert rows[0]["url"] == "https://docs.python.org/3.12/library/asyncio-task.html"
    assert rows[0]["reference_version"] == "3.12"
    assert fetch.await_args.args[1] == index_url


@pytest.mark.parametrize(("name", "query", "path", "resource", "fragment", "version", "excerpt"), [
    ("Nix", "Nix 2.24 builtins.readFile", "/manual/nix/2.24/language/builtins.html",
     b'<title>Built-ins - Nix Reference Manual</title><dl><dt id="builtins-readFile">readFile path</dt>'
     b'<dd>Return the specified file as a string.</dd></dl>', "builtins-readFile", "2.24", "readFile path"),
    ("Nixpkgs", "lib.strings.escapeShellArg", "/manual/nixpkgs/stable/",
     b'<div class="section"><h3 id="function-library-lib.strings.escapeShellArg">lib.strings.escapeShellArg</h3>'
     b'<p>Quote a string for use in a shell.</p></div>', "function-library-lib.strings.escapeShellArg",
     None, "Quote a string"),
])
async def test_nix_reference_uses_published_section(monkeypatch, name, query, path, resource, fragment, version, excerpt):
    source = next(source for source in references.SOURCES if source.name == name)
    monkeypatch.setattr(references, "SOURCES", (source,))
    fetch = AsyncMock(return_value=(resource, "text/html", source.origin + path))
    monkeypatch.setattr(references, "fetch", fetch)
    rows = await references.ReferenceDocs().search(None, SearchRequest(query, 5))
    assert [row["url"] for row in rows] == [f"{source.origin}{path}#{fragment}"]
    assert rows[0].get("reference_version") == version
    assert excerpt in rows[0]["content"] and rows[0]["reference_excerpt"]
    assert fetch.await_args.args[1] == source.origin + path


async def test_unversioned_nix_uses_latest_release_alias(monkeypatch):
    source = next(source for source in references.SOURCES if source.name == "Nix")
    monkeypatch.setattr(references, "SOURCES", (source,))
    published = "https://nix.dev/manual/nix/2.36/language/builtins.html"
    fetch = AsyncMock(return_value=(
        b'<title>Built-ins - Nix 2.36.0 Reference Manual</title><dl><dt id="builtins-readFile">readFile path</dt>'
        b'<dd>Return the specified file as a string.</dd></dl>', "text/html", published,
    ))
    monkeypatch.setattr(references, "fetch", fetch)

    rows = await references.ReferenceDocs().search(None, SearchRequest("builtins.readFile", 5))

    assert fetch.await_args.args[1] == "https://nix.dev/manual/nix/latest/language/builtins.html"
    assert rows[0]["url"] == published + "#builtins-readFile"
    assert rows[0]["reference_version"] == "2.36.0"


async def test_perldoc_resolves_minor_release_from_its_version_menu(monkeypatch):
    source = next(source for source in references.SOURCES if source.name == "Perl")
    monkeypatch.setattr(references, "SOURCES", (source,))
    default_url = source.origin + "/functions"
    pinned_url = source.origin + "/5.40.5/functions"
    fetch = AsyncMock(side_effect=[
        (b'<a href="/5.40.1/functions">5.40.1</a><a href="/5.40.5/functions">5.40.5</a>'
         b'<a href="/5.40.6-RC1/functions">5.40.6-RC1</a>', "text/html", default_url),
        (b'<a class="dropdown-toggle">5.40.5</a><a href="/5.40.5/functions/open">open</a>'
         b'<a href="https://example.org/functions/open">open</a>', "text/html", pinned_url),
    ])
    monkeypatch.setattr(references, "fetch", fetch)
    provider = references.ReferenceDocs()
    rows = await provider.search(None, SearchRequest("Perl 5.40 open", 5))
    assert [row["url"] for row in rows] == [pinned_url + "/open"]
    assert rows[0]["reference_version"] == "5.40.5"
    assert [call.args[1] for call in fetch.await_args_list] == [default_url, pinned_url]


async def test_mcp_javadoc_verifies_member_on_the_matching_release(monkeypatch):
    source = next(source for source in references.SOURCES if source.name == "Java")
    other = next(source for source in references.SOURCES if source.name == "React")
    monkeypatch.setattr(references, "SOURCES", (source, other))
    monkeypatch.setattr(federation, "PROVIDERS", (references.ReferenceDocs(),))
    root = javadoc.ORIGIN + "/en/java/javase/21/docs/api/"
    page = root + "java.base/java/util/List.html"
    upstream = {
        root + "package-search-index.js": b'packageSearchIndex = [{"l":"java.util","m":"java.base"}];',
        root + "type-search-index.js": b'typeSearchIndex = [{"l":"List","p":"java.util"}];',
        page: b'<section class="detail" id="of()"><div class="member-signature">static &lt;E&gt; List&lt;E&gt; of()</div>'
              b'<div class="block">Returns an unmodifiable list.</div></section>',
    }

    async def fetch(client, url, **kwargs):
        assert kwargs["origin"] == javadoc.ORIGIN
        return upstream[url], "text/html", url

    monkeypatch.setattr(javadoc, "fetch", fetch)
    unrelated_index = AsyncMock()
    monkeypatch.setattr(references, "fetch", unrelated_index)
    scrape = AsyncMock()
    monkeypatch.setattr(search, "_scrape_cached", scrape)
    async with Client(server.mcp) as client:
        reply = await client.call_tool("search", {"query": "Java 21 java.util.List.of"})
        result = reply.structured_content["results"][0]
    assert result["url"] == page + "#of()"
    assert result["metadata"]["reference_version"] == "21"
    assert "List<E> of()" in result["passages"][0]["text"]
    scrape.assert_not_awaited()
    unrelated_index.assert_not_awaited()


async def test_empty_reference_attempt_can_recover_after_the_indexes_load(monkeypatch):
    provider = references.ReferenceDocs()
    hit = provider.result("https://react.dev/reference/react/useEffect", "useEffect")
    mock_search = AsyncMock(side_effect=[[], [hit]])
    monkeypatch.setattr(provider, "search", mock_search)
    monkeypatch.setattr(federation, "PROVIDERS", (provider,))
    args = {
        "query": "useEffect", "intent": "technical_documentation", "language": "en", "time_range": None,
        "include_domains": [], "exclude_domains": [], "source_types": None,
        "candidate_budget": 5, "requested": 1, "max_age": None,
    }

    first, *_ = await federation.collect(**args)
    second, *_ = await federation.collect(**args)
    third, *_ = await federation.collect(**args)

    assert first == []
    assert second == third == [hit]
    assert mock_search.await_count == 2
