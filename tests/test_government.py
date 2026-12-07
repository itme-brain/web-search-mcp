from datetime import date, datetime, timezone

import httpx
import pytest

from trawlr.config import routing
from trawlr.config.query_dates import query_window
from trawlr.discovery import federation, government
from trawlr.discovery.provider import SearchRequest

# Trimmed from a real Congress.gov v3 response for H.R. 1 (118th Congress).
BILL = {"bill": {
    "congress": 118, "type": "HR", "number": "1", "title": "Lower Energy Costs Act",
    "introducedDate": "2023-03-14",
    "latestAction": {"actionDate": "2023-03-30", "text": "The Clerk was authorized to correct section numbers."},
    "sponsors": [{"fullName": "Rep. Scalise, Steve [R-LA-1]", "party": "R", "state": "LA"}],
    "policyArea": {"name": "Energy"},
}}


@pytest.mark.parametrize("query, expected", [
    ("H.R. 1", ("hr", 1, None)),
    ("status of HR 815", ("hr", 815, None)),
    ("S. 2226 118th congress", ("s", 2226, 118)),
    ("senate bill S 5", ("s", 5, None)),
    ("H.J.Res. 7", ("hjres", 7, None)),
    ("hres 12", ("hres", 12, None)),
    ("S 5 tips", None),
    ("the 5S methodology", None),
])
def test_parse_bill(query, expected):
    assert government.parse_bill(query) == expected


@pytest.mark.parametrize("day, congress", [
    (date(2026, 12, 7), 119), (date(2027, 1, 2), 119), (date(2027, 1, 3), 120), (date(2025, 1, 3), 119),
])
def test_current_congress_turns_over_on_january_3_of_odd_years(day, congress):
    assert government.current_congress(day) == congress


async def _run(provider, query, handler, **kwargs):
    seen = []

    def wrapped(request):
        seen.append(request)
        return handler(request)

    async with httpx.AsyncClient(transport=httpx.MockTransport(wrapped)) as client:
        response = await provider.run(client, SearchRequest(query, 5, **kwargs), timeout=2)
    return response["results"], seen


@pytest.mark.asyncio
async def test_cited_bill_is_described_and_key_stays_out_of_the_url(monkeypatch):
    monkeypatch.setattr(government.settings, "data_gov_api_key", "secret-key")
    results, seen = await _run(government.CongressBills(), "H.R. 1 118th Congress", lambda r: httpx.Response(200, json=BILL))
    assert len(seen) == 1
    assert seen[0].url.path == "/v3/bill/118/hr/1"
    assert seen[0].headers["x-api-key"] == "secret-key"
    assert "secret-key" not in str(seen[0].url)
    result = results[0]
    assert result["url"] == "https://www.congress.gov/bill/118th-congress/house-bill/1"
    assert result["title"] == "HR 1 (118th Congress): Lower Energy Costs Act"
    assert result["content"] == (
        "Latest action 2023-03-30: The Clerk was authorized to correct section numbers. "
        "Sponsor: Rep. Scalise, Steve [R-LA-1]. Introduced 2023-03-14. Policy area: Energy."
    )


@pytest.mark.asyncio
async def test_uncited_congress_tries_current_then_previous(monkeypatch):
    monkeypatch.setattr(government, "current_congress", lambda today=None: 119)

    def handler(request):
        return httpx.Response(404, json={}) if "/119/" in request.url.path else httpx.Response(200, json=BILL)

    results, seen = await _run(government.CongressBills(), "status of H.R. 1", handler)
    assert [r.url.path for r in seen] == ["/v3/bill/119/hr/1", "/v3/bill/118/hr/1"]
    assert results[0]["url"].endswith("/118th-congress/house-bill/1")


@pytest.mark.asyncio
async def test_federal_register_search_sends_window_and_normalizes():
    now = datetime(2026, 12, 7, tzinfo=timezone.utc)
    _, window = query_window("ai rules last month", now=now, zone=timezone.utc)
    document = {
        "title": "NIST Artificial Intelligence Consortium", "type": "Notice", "publication_date": "2026-11-29",
        "html_url": "https://www.federalregister.gov/documents/2026/11/29/2026-10779/nist",
        "abstract": "NIST invites organizations to join.",
        "agencies": [{"name": "Commerce Department"}, {"name": "National Institute of Standards and Technology"}],
    }
    results, seen = await _run(
        government.FederalRegister(), "artificial intelligence", lambda r: httpx.Response(200, json={"results": [document]}),
        date_window=window,
    )
    params = seen[0].url.params
    assert params["conditions[term]"] == "artificial intelligence"
    assert params["conditions[publication_date][gte]"] == "2026-11-01"
    assert params["conditions[publication_date][lte]"] == "2026-11-30"
    assert "agencies" in params.get_list("fields[]")
    assert results[0]["content"].startswith("Notice · Commerce Department, National Institute of Standards and Technology. NIST invites")
    assert results[0]["publishedDate"].startswith("2026-11-29")


def test_bill_citations_route_to_law_first():
    assert routing.provider_categories("H.R. 1", "general_web_research")[0] == "law"
    assert routing.provider_categories("S. 2226", "general_web_research")[0] == "law"
    assert "law" not in routing.provider_categories("S 5 tips", "general_web_research")


def test_congress_is_enabled_only_with_the_shared_data_gov_key(monkeypatch):
    monkeypatch.setattr(federation.settings, "data_gov_api_key", "")
    assert "congress" not in {p.name for p in federation._configured_providers()}
    monkeypatch.setattr(federation.settings, "data_gov_api_key", "key")
    names = {p.name for p in federation._configured_providers()}
    assert {"congress", "datagov", "federalregister"} <= names
