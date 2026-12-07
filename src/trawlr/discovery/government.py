"""US federal law and regulation: the Federal Register and Congress.gov."""

from __future__ import annotations

from datetime import date
import re

from trawlr.config import routing
from trawlr.config.settings import settings
from trawlr.discovery.provider import Provider

# Bill type -> (Congress.gov API code, congress.gov page segment)
_BILL_TYPES = {
    "hr": ("hr", "house-bill"), "s": ("s", "senate-bill"),
    "hjres": ("hjres", "house-joint-resolution"), "sjres": ("sjres", "senate-joint-resolution"),
    "hconres": ("hconres", "house-concurrent-resolution"), "sconres": ("sconres", "senate-concurrent-resolution"),
    "hres": ("hres", "house-resolution"), "sres": ("sres", "senate-resolution"),
}
_CONGRESS = re.compile(r"\b(\d{2,3})(?:st|nd|rd|th)\s+congress\b", re.IGNORECASE)
_SENATE_CUES = frozenset({"bill", "senate", "congress", "act", "legislation", "sponsor", "cosponsor"})


def current_congress(today: date | None = None) -> int:
    """Each Congress starts on January 3 of an odd year; the 1st began in 1789."""
    today = today or date.today()
    year = today.year
    if year % 2 == 1 and (today.month, today.day) < (1, 3):
        year -= 1
    return (year - 1789) // 2 + 1


def _ordinal(number: int) -> str:
    suffix = "th" if 10 <= number % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(number % 10, "th")
    return f"{number}{suffix}"


def parse_bill(query: str) -> tuple[str, int, int | None] | None:
    """Return (bill type, number, congress or None) for a cited bill."""
    match = routing.BILL_CITATION.search(query)
    if not match:
        return None
    kind = re.sub(r"[^a-z]", "", match.group(1).lower())
    if kind == "s":
        # A bare "S 5" is ambiguous; require a legislative cue alongside it.
        words = set(re.findall(r"[a-z]+", query.lower()))
        if not match.group(1).endswith(".") and "." not in match.group(0) and not words & _SENATE_CUES:
            return None
    if kind not in _BILL_TYPES:
        return None
    congress = _CONGRESS.search(query)
    return kind, int(match.group(2)), int(congress.group(1)) if congress else None


class FederalRegister(Provider):
    """Rules, proposed rules, notices, and presidential documents (no key)."""

    name = "federalregister"
    categories = ("government", "law")
    domains = ("federalregister.gov",)
    filters = ("time_range",)
    dated_results = True
    timeout = 4
    min_interval = 1

    async def search(self, client, request):
        params = [
            ("conditions[term]", request.query[:500]), ("per_page", str(request.limit)), ("order", "relevance"),
            *[("fields[]", field) for field in ("title", "html_url", "abstract", "publication_date", "type", "agencies")],
        ]
        if request.cutoff:
            params.append(("conditions[publication_date][gte]", request.cutoff.date().isoformat()))
        if request.inclusive_end:
            params.append(("conditions[publication_date][lte]", request.inclusive_end.date().isoformat()))
        data = await self.fetch(client, "https://www.federalregister.gov/api/v1/documents.json", params)
        results = []
        for document in data.get("results") or []:
            agencies = ", ".join(a["name"] for a in document.get("agencies") or [] if a.get("name"))
            lead = " · ".join(filter(None, (document.get("type"), agencies)))
            snippet = f"{lead}. {document.get('abstract') or ''}".strip() if lead else document.get("abstract")
            if result := self.result(
                document.get("html_url"), document.get("title"), snippet, document.get("publication_date"),
            ):
                results.append(result)
        return results


class CongressBills(Provider):
    """Status of a cited bill from Congress.gov, using the shared api.data.gov key.

    Congress.gov has no keyword search, so this answers only queries that cite
    a bill such as "H.R. 1" or "S. 2226 118th Congress".
    """

    name = "congress"
    categories = ("government", "law")
    domains = ("congress.gov",)
    dated_results = True
    max_results = 1
    timeout = 4
    min_interval = 1

    def supports(self, request):
        return parse_bill(request.query) is not None

    async def search(self, client, request):
        kind, number, congress = parse_bill(request.query)
        api_code, segment = _BILL_TYPES[kind]
        # The key goes in a header, never the URL, so it stays out of request logs.
        headers = {"X-Api-Key": settings.data_gov_api_key}
        candidates = [congress] if congress else [current_congress(), current_congress() - 1]
        for candidate in candidates:
            data = await self.fetch(
                client, f"https://api.congress.gov/v3/bill/{candidate}/{api_code}/{number}",
                {"format": "json"}, headers=headers, allow_missing=True,
            )
            if data and (bill := data.get("bill")):
                break
        else:
            return []
        latest = bill.get("latestAction") or {}
        sponsors = ", ".join(
            f"{s['fullName']}" for s in bill.get("sponsors") or [] if s.get("fullName")
        )
        facts = [
            f"Latest action {latest.get('actionDate')}: {latest['text'].rstrip('.')}." if latest.get("text") else None,
            f"Sponsor: {sponsors}." if sponsors else None,
            f"Introduced {bill['introducedDate']}." if bill.get("introducedDate") else None,
            f"Policy area: {bill['policyArea']['name']}." if (bill.get("policyArea") or {}).get("name") else None,
        ]
        label = f"{bill.get('type', api_code.upper())} {bill.get('number', number)} ({_ordinal(candidate)} Congress)"
        result = self.result(
            f"https://www.congress.gov/bill/{_ordinal(candidate)}-congress/{segment}/{number}",
            f"{label}: {bill.get('title')}", " ".join(filter(None, facts)), latest.get("actionDate"),
        )
        return [result] if result else []
