import httpx
import pytest

from trawlr.config import routing
from trawlr.discovery import catalogs, federation
from trawlr.discovery.provider import SearchRequest

PACKAGE = {
    "packageKey": {"system": "GO", "name": "github.com/gin-gonic/gin"},
    "versions": [
        {"versionKey": {"version": "v1.9.0"}, "isDefault": False},
        {"versionKey": {"version": "v1.12.0"}, "isDefault": True},
    ],
}
VERSION = {
    "licenses": ["MIT"], "advisoryKeys": [{"id": "GHSA-2c4m-59x9-fr2g"}],
    "links": [{"label": "SOURCE_REPO", "url": "https://github.com/gin-gonic/gin"}],
    "publishedAt": "2023-02-21T09:20:32Z", "isDeprecated": False,
}


@pytest.mark.parametrize("query, supported", [
    ("github.com/gin-gonic/gin v1.9.0", True),
    ("com.google.guava:guava latest version", True),
    ("nuget Newtonsoft.Json license", True),
    ("rails gem 7.0.0", True),
    ("requests pypi", False),          # PyPI keeps its own provider
    ("best go web framework", False),  # no single package named
])
def test_depsdev_answers_only_named_packages_in_its_ecosystems(query, supported):
    assert catalogs.DepsDev().supports(SearchRequest(query, 5)) is supported


async def _run(query, routes):
    seen = []

    def handler(request):
        seen.append(request)
        path = request.url.raw_path.decode()
        for suffix, body in routes.items():
            if path.endswith(suffix):
                return httpx.Response(200, json=body)
        return httpx.Response(404, json={})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        response = await catalogs.DepsDev().run(client, SearchRequest(query, 5), timeout=2)
    return response["results"], seen


@pytest.mark.asyncio
async def test_requested_version_is_described_with_latest_and_advisories():
    results, seen = await _run("github.com/gin-gonic/gin v1.9.0", {
        "/packages/github.com%2Fgin-gonic%2Fgin": PACKAGE,
        "/packages/github.com%2Fgin-gonic%2Fgin/versions/v1.9.0": VERSION,
    })
    assert [r.url.raw_path.decode() for r in seen] == [
        "/v3/systems/GO/packages/github.com%2Fgin-gonic%2Fgin",
        "/v3/systems/GO/packages/github.com%2Fgin-gonic%2Fgin/versions/v1.9.0",
    ]
    result = results[0]
    assert result["url"] == "https://deps.dev/go/github.com%2Fgin-gonic%2Fgin/v1.9.0"
    assert result["title"] == "github.com/gin-gonic/gin v1.9.0"
    assert result["content"] == (
        "Go package. Latest version v1.12.0. License: MIT. 1 known advisory: GHSA-2c4m-59x9-fr2g. "
        "Source: https://github.com/gin-gonic/gin."
    )


@pytest.mark.asyncio
async def test_unknown_version_falls_back_to_latest_and_says_so():
    results, seen = await _run("github.com/gin-gonic/gin v9.9.9", {
        "/packages/github.com%2Fgin-gonic%2Fgin": PACKAGE,
        "/versions/v1.12.0": {**VERSION, "advisoryKeys": []},
    })
    assert seen[-1].url.raw_path.decode().endswith("/versions/v1.12.0")
    assert "Version v9.9.9 is not published; describing the latest." in results[0]["content"]
    assert "This is the latest version." in results[0]["content"]
    assert "No known advisories." in results[0]["content"]


@pytest.mark.asyncio
async def test_missing_package_returns_nothing():
    results, _ = await _run("github.com/nobody/nothing", {})
    assert results == []


def test_package_coordinates_route_without_keywords():
    for query in ("github.com/gin-gonic/gin", "com.google.guava:guava"):
        categories = routing.provider_categories(query, "general_web_research")
        assert "packages" in categories
        names = [p.name for p in federation._routes(SearchRequest(query, 5), categories, include=[], exclude=[])]
        assert "depsdev" in names[:3], names
    assert not routing.names_package_coordinate("see https://example.com/a/b for details")
