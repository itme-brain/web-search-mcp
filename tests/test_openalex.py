import httpx
import pytest

from trawlr.discovery import publications
from trawlr.discovery.provider import SearchRequest

CROSSREF = {"message": {"items": [
    {"DOI": "10.1038/nature14539", "title": ["Deep learning"], "container-title": ["Nature"],
     "published": {"date-parts": [[2015, 5, 27]]}},
    {"DOI": "10.1145/3292500.3330701", "title": ["Closed paper"], "container-title": ["KDD"]},
]}}
OPENALEX = {"results": [
    {"doi": "https://doi.org/10.1038/nature14539", "cited_by_count": 113308,
     "open_access": {"is_oa": True, "oa_status": "green"},
     "best_oa_location": {"pdf_url": None, "landing_page_url": "https://hal.science/hal-04206682"}},
    {"doi": "https://doi.org/10.1145/3292500.3330701", "cited_by_count": 14299,
     "open_access": {"is_oa": False, "oa_status": "closed"}, "best_oa_location": None},
]}


async def _search(openalex_response, provider=None):
    seen = []

    def handler(request):
        seen.append(request)
        if request.url.host == "api.crossref.org":
            return httpx.Response(200, json=CROSSREF)
        return openalex_response(request) if callable(openalex_response) else openalex_response

    provider = provider or publications.Crossref()
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        response = await provider.run(client, SearchRequest("deep learning", 5), timeout=5)
    return response["results"], seen


@pytest.mark.asyncio
async def test_open_access_copy_replaces_doi_link_and_citations_are_noted():
    results, seen = await _search(httpx.Response(200, json=OPENALEX))
    openalex = [r for r in seen if r.url.host == "api.openalex.org"]
    assert len(openalex) == 1
    assert openalex[0].url.params["filter"] == "doi:10.1038/nature14539|10.1145/3292500.3330701"
    free, closed = results
    assert free["url"] == "https://hal.science/hal-04206682"
    assert free["content"].startswith("Cited by 113308. Open access copy; DOI https://doi.org/10.1038/nature14539.")
    assert closed["url"] == "https://doi.org/10.1145/3292500.3330701"
    assert closed["content"].startswith("Cited by 14299.")
    assert all("doi" not in result for result in results)


@pytest.mark.asyncio
async def test_enrichment_failure_keeps_crossref_results():
    results, _ = await _search(httpx.Response(503))
    assert [r["url"] for r in results] == [
        "https://doi.org/10.1038/nature14539", "https://doi.org/10.1145/3292500.3330701",
    ]


@pytest.mark.asyncio
async def test_rate_limit_pauses_enrichment_until_reset():
    provider = publications.Crossref()
    await _search(httpx.Response(429, headers={"Retry-After": "600"}), provider)
    provider._next_request = 0  # skip the provider's own spacing for the second call
    _, seen = await _search(httpx.Response(200, json=OPENALEX), provider)
    assert not any(r.url.host == "api.openalex.org" for r in seen)
