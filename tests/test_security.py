import json

import httpx
import pytest

from trawlr.config import routing
from trawlr.discovery import federation, security
from trawlr.discovery.packages import PackageRef, parse_package
from trawlr.discovery.provider import SearchRequest

IGNORE = routing.SECURITY_TERMS

JINJA_VULN = {
    "id": "GHSA-462w-v97r-4m45", "aliases": ["CVE-2019-10906", "PYSEC-2019-217"],
    "summary": "Jinja2 sandbox escape via string formatting", "details": "In Pallets Jinja before 2.10.1 ...",
    "published": "2019-04-10T14:30:24Z", "database_specific": {"severity": "HIGH"},
    "affected": [{"package": {"name": "jinja2", "ecosystem": "PyPI"}, "ranges": [
        {"type": "ECOSYSTEM", "events": [{"introduced": "0"}, {"fixed": "2.10.1"}]},
        {"type": "GIT", "events": [{"introduced": "0"}, {"fixed": "a2a6c930bcca591a25d2b316fcfd2d6793897b26"}]},
    ]}],
}
LOW_VULN = {**JINJA_VULN, "id": "GHSA-aaaa-bbbb-cccc", "database_specific": {"severity": "LOW"}, "aliases": []}


@pytest.mark.parametrize("query, expected", [
    ("is jinja2 2.4.1 vulnerable", PackageRef("jinja2", "2.4.1", None)),
    ("lodash@4.17.15 vulnerabilities", PackageRef("lodash", "4.17.15", None)),
    ("pip Requests 2.19.0 security advisories", PackageRef("requests", "2.19.0", "PyPI")),
    ("github.com/gin-gonic/gin v1.9.0 vulnerabilities", PackageRef("github.com/gin-gonic/gin", "v1.9.0", "Go")),
    ("org.apache.logging.log4j:log4j-core 2.14.1 vulnerable", PackageRef("org.apache.logging.log4j:log4j-core", "2.14.1", "Maven")),
    ("vulnerabilities in @angular/core 11.0.0", PackageRef("@angular/core", "11.0.0", "npm")),
    ("jinja2 version 2.10 cve", PackageRef("jinja2", "2.10", None)),
    ("log4j-core vulnerabilities", PackageRef("log4j-core", None, None)),
    ("is my python app secure", None),
    ("best practices for security", None),
])
def test_parse_package(query, expected):
    assert parse_package(query, ignore=IGNORE) == expected


def _transport(responses: dict, seen: list):
    def handler(request):
        seen.append(request)
        key = request.url.path
        for prefix, response in responses.items():
            if key.startswith(prefix):
                return httpx.Response(200, json=response(request) if callable(response) else response)
        return httpx.Response(404, json={})
    return httpx.MockTransport(handler)


async def _run(query, responses):
    seen = []
    provider = security.OSV()
    request = SearchRequest(query, 5)
    if not provider.supports(request):
        return None, seen
    async with httpx.AsyncClient(transport=_transport(responses, seen)) as client:
        response = await provider.run(client, request, timeout=2)
    return response["results"], seen


@pytest.mark.asyncio
async def test_known_ecosystem_queries_osv_and_ranks_by_severity():
    results, seen = await _run("pip jinja2 2.4.1 vulnerable", {"/v1/query": {"vulns": [LOW_VULN, JINJA_VULN]}})
    body = json.loads(seen[0].content)
    assert body == {"package": {"name": "jinja2", "ecosystem": "PyPI"}, "version": "2.4.1"}
    first = results[0]
    assert first["url"] == "https://osv.dev/vulnerability/GHSA-462w-v97r-4m45"
    assert first["title"] == "GHSA-462w-v97r-4m45: Jinja2 sandbox escape via string formatting (CVE-2019-10906)"
    assert first["content"].startswith("Severity HIGH; affects PyPI jinja2 2.4.1; fixed in 2.10.1.")
    assert "a2a6c930" not in first["content"]  # git commit "fixes" are not versions
    assert results[1]["url"].endswith("GHSA-aaaa-bbbb-cccc")


@pytest.mark.asyncio
async def test_clean_version_gets_an_explicit_no_advisories_result():
    results, _ = await _run("pip jinja2 3.1.6 vulnerabilities", {"/v1/query": {}})
    assert len(results) == 1
    assert results[0]["title"] == "No known OSV advisories for PyPI jinja2 3.1.6"
    assert "not proof" in results[0]["content"]


@pytest.mark.asyncio
async def test_unknown_ecosystem_batches_then_fetches_details():
    def batch(request):
        queries = json.loads(request.content)["queries"]
        return {"results": [{"vulns": [{"id": "GHSA-462w-v97r-4m45"}]} if q["package"]["ecosystem"] == "PyPI" else {}
                            for q in queries]}

    results, seen = await _run("is jinja2 2.4.1 vulnerable", {
        "/v1/querybatch": batch, "/v1/vulns/GHSA-462w-v97r-4m45": JINJA_VULN,
    })
    assert [r.url.path for r in seen] == ["/v1/querybatch", "/v1/vulns/GHSA-462w-v97r-4m45"]
    assert "affects PyPI jinja2 2.4.1" in results[0]["content"]


@pytest.mark.asyncio
async def test_advisory_ids_are_looked_up_directly():
    results, seen = await _run("what is ghsa-462W-V97R-4M45", {"/v1/vulns/": JINJA_VULN})
    assert seen[0].url.path == "/v1/vulns/GHSA-462w-v97r-4m45"
    assert "affects PyPI jinja2" in results[0]["content"]


@pytest.mark.asyncio
async def test_osv_stays_out_of_unrelated_queries():
    results, seen = await _run("security best practices for web apps", {})
    assert results is None and seen == []


def test_advisory_ids_route_to_security_first():
    assert routing.provider_categories("CVE-2021-44228", "general_web_research")[0] == "security"
    categories = routing.provider_categories("is jinja2 2.4.1 vulnerable", "general_web_research")
    names = [p.name for p in federation._routes(SearchRequest("is jinja2 2.4.1 vulnerable", 5), categories, include=[], exclude=[])]
    assert names[0] == "osv"
