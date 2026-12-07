import httpx
import pytest

from trawlr.config import routing
from trawlr.discovery import catalogs, federation
from trawlr.discovery.provider import SearchRequest

ISSUE = {
    "html_url": "https://github.com/vercel/next.js/issues/48748", "number": 48748,
    "repository_url": "https://api.github.com/repos/vercel/next.js",
    "title": "TypeError: Cannot read properties of undefined (reading 'call')",
    "state": "closed", "comments": 37, "body": "After upgrading to 13.3 the dev server crashes.",
    "created_at": "2023-04-23T10:00:00Z",
}
REPO = {"html_url": "https://github.com/tokio-rs/tokio", "full_name": "tokio-rs/tokio",
        "description": "A runtime for asynchronous Rust", "created_at": "2016-09-09T00:00:00Z"}


@pytest.mark.parametrize("query, expected", [
    ("TypeError: Cannot read properties of undefined", True),
    ("thread 'main' panicked at src/main.rs", True),
    ("python Traceback ModuleNotFoundError numpy", True),
    ("error[E0502]: cannot borrow as mutable", True),
    ("segmentation fault core dumped after upgrade", True),
    ("process exited with exit code 137", True),
    ("best async runtime for rust", False),
    ("error handling patterns in go", False),
])
def test_error_report_detection(query, expected):
    assert routing.looks_like_error_report(query) is expected


def test_error_reports_route_to_programming_without_keywords():
    assert routing.provider_categories("TypeError: Cannot read properties of undefined", "general_web_research")[0] == "programming"


async def _run(provider, query, data, **kwargs):
    seen = []

    def handler(request):
        seen.append(request)
        return httpx.Response(200, json=data)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        response = await provider.run(client, SearchRequest(query, 5, **kwargs), timeout=1)
    return response["results"], seen[0]


@pytest.mark.asyncio
async def test_error_queries_search_issues_and_name_the_repository():
    results, request = await _run(catalogs.GitHub(), "TypeError: Cannot read properties of undefined", {"items": [ISSUE]})
    assert request.url.path == "/search/issues"
    assert request.url.params["q"].endswith(" is:issue comments:>=5")
    result = results[0]
    assert result["url"] == ISSUE["html_url"]
    assert result["title"].startswith("vercel/next.js#48748: TypeError")
    assert result["content"].startswith("closed, 37 comments. After upgrading")


@pytest.mark.asyncio
async def test_other_queries_still_search_repositories():
    results, request = await _run(catalogs.GitHub(), "async runtime", {"items": [REPO]})
    assert request.url.path == "/search/repositories"
    assert results[0]["title"] == "tokio-rs/tokio"


@pytest.mark.asyncio
async def test_explicit_source_type_still_wins():
    _, request = await _run(catalogs.GitHub(), "TypeError in parser", {"items": [REPO]}, source_types=("repo",))
    assert request.url.path == "/search/repositories"


@pytest.mark.asyncio
async def test_issue_and_repository_searches_cache_separately():
    github = catalogs.GitHub()
    assert github.cache_key(SearchRequest("TypeError x", 5)) != github.cache_key(SearchRequest("TypeError x", 5, source_types=("repo",)))


@pytest.mark.asyncio
async def test_token_authenticates_and_shortens_the_interval(monkeypatch):
    monkeypatch.setattr(catalogs.settings, "github_token", "github_pat_test")
    github = catalogs.GitHub()
    assert github.min_interval == 2.1
    _, request = await _run(github, "async runtime", {"items": [REPO]})
    assert request.headers["authorization"] == "Bearer github_pat_test"


@pytest.mark.asyncio
async def test_without_token_no_authorization_header(monkeypatch):
    monkeypatch.setattr(catalogs.settings, "github_token", "")
    github = catalogs.GitHub()
    assert github.min_interval == 13
    _, request = await _run(github, "async runtime", {"items": [REPO]})
    assert "authorization" not in request.headers


@pytest.mark.asyncio
async def test_error_query_reaches_github_in_first_batch():
    query = "TypeError: Cannot read properties of undefined"
    categories = routing.provider_categories(query, "general_web_research")
    names = [p.name for p in federation._routes(SearchRequest(query, 5), categories, include=[], exclude=[])]
    assert "github" in names[:3]
