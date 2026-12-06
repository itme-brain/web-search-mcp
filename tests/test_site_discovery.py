import json
from unittest.mock import AsyncMock

import httpx
import pytest

from web_search_mcp.discovery import federation, sites
from web_search_mcp.http import site as site_http

ORIGIN = "https://docs.example.org"


def test_robots_rules_select_agent_and_honor_specific_wildcards():
    policy = sites._parse_robots("""
User-agent: *
Disallow: /
Sitemap: https://docs.example.org/sitemap.xml
User-agent: web-search-mcp
Disallow: /docs/*/draft$
Allow: /docs/public/draft$
Disallow: /account
Disallow: /literal/%24
Crawl-delay: 1.5
""")
    assert policy["sitemaps"] == [ORIGIN + "/sitemap.xml"]
    assert policy["delay"] == 1.5
    assert sites.allows(policy, ORIGIN + "/docs/public/draft")
    assert not sites.allows(policy, ORIGIN + "/docs/private/draft")
    assert sites.allows(policy, ORIGIN + "/docs/private/drafts")
    assert not sites.allows(policy, ORIGIN + "/account/profile")
    assert not sites.allows(policy, ORIGIN + "/docs/../account/profile")
    assert not sites.allows(policy, ORIGIN + "/literal/%24")


async def test_pinned_fetch_rechecks_robots_on_same_origin_redirect(monkeypatch):
    monkeypatch.setattr(site_http, "_public_ip", AsyncMock(return_value="93.184.215.14"))
    requests = []

    def handler(request):
        requests.append(request)
        assert request.url.host == "93.184.215.14"
        assert request.headers["host"] == "docs.example.org"
        return httpx.Response(302, headers={"Location": "/private"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(site_http.SiteFetchError, match="robots rules"):
            await site_http.fetch(
                client, ORIGIN + "/public", origin=ORIGIN, max_bytes=500,
                allowed=lambda url: not url.endswith("/private"),
            )
    assert len(requests) == 1


async def test_site_fallback_filters_sitemap_to_allowed_same_origin_urls(monkeypatch):
    root = ORIGIN + "/"
    policy = {"rules": [("/private", False)], "delay": 0.2, "sitemaps": [ORIGIN + "/sitemap.xml"]}
    monkeypatch.setattr(sites, "site_policy", AsyncMock(return_value=policy))
    body = b"""<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
      <url><loc>https://docs.example.org/guide/taskgroup.html</loc></url>
      <url><loc>https://docs.example.org/private/taskgroup.html</loc></url>
      <url><loc>https://other.example.org/guide/taskgroup.html</loc></url>
    </urlset>"""
    fetch = AsyncMock(return_value=(body, "text/xml", root + "sitemap.xml"))
    monkeypatch.setattr(sites, "fetch", fetch)
    monkeypatch.setattr(federation, "PROVIDERS", ())
    results, steps, warnings, degraded = await federation.collect(
        "TaskGroup", intent="technical_documentation", language="en", time_range=None,
        include_domains=["docs.example.org"], exclude_domains=[], source_types=None,
        candidate_budget=12, requested=1, max_age=None,
    )
    assert [item["url"] for item in results] == [ORIGIN + "/guide/taskgroup.html"]
    assert steps[0]["provider"] == "site" and not degraded and not warnings
    fetch.assert_awaited_once()


async def test_site_fallback_uses_declared_sphinx_index(monkeypatch):
    root = ORIGIN + "/3/"
    navigation = b'''<title>Docs</title><script src="_static/documentation_options.js"></script>
      <form action="search.html"></form><a href="library/index.html">Reference</a>'''
    index = {
        "docnames": ["library/asyncio-task", "library/logging"],
        "titles": ["Tasks and coroutines", "Logging"],
        "terms": {"taskgroup": 0}, "titleterms": {},
    }
    payload = f"Search.setIndex({json.dumps(index)})".encode()
    documents = {
        ORIGIN + "/robots.txt": (b"User-agent: *", "text/plain", ORIGIN + "/robots.txt"),
        ORIGIN + "/sitemap.xml": None,
        ORIGIN + "/": (navigation, "text/html", root),
        root + "searchindex.js": (payload, "application/javascript", root + "searchindex.js"),
    }

    async def fetch(client, url, **kwargs):
        return documents[url]

    monkeypatch.setattr(sites, "fetch", fetch)
    monkeypatch.setattr(federation, "PROVIDERS", ())
    results, _, warnings, _ = await federation.collect(
        "TaskGroup", intent="technical_documentation", language="en", time_range=None,
        include_domains=["docs.example.org"], exclude_domains=[], source_types=None,
        candidate_budget=12, requested=1, max_age=None,
    )
    assert not warnings
    assert [row["url"] for row in results] == [root + "library/asyncio-task.html"]
