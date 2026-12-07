"""Research publications, public news discovery, and publisher feeds."""

import asyncio
from datetime import datetime, timedelta, timezone
import hashlib
import re
import time
from urllib.parse import quote, urljoin

from trawlr.config import routing
from trawlr.config.freshness import parse_source_date
from trawlr.config.settings import settings
from trawlr.discovery.provider import Provider, ProviderError, public_url
from trawlr.ranking.terms import query_terms

_ATOM = "{http://www.w3.org/2005/Atom}"
_NCBI = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"


class Arxiv(Provider):
    name = "arxiv"
    categories = ("ai", "science")
    domains = ("arxiv.org",)
    source_types = ("paper", "pdf")
    filters = ("time_range", "source_type")
    timeout = 4
    min_interval = 7

    def cache_key(self, request):
        return (*super().cache_key(request), "pdf" in request.source_types)

    async def search(self, client, request):
        terms = re.findall(r"[^\W_]+(?:[-.][^\W_]+)*", request.query)
        terms = query_terms(request.query) or terms[:8]
        if not terms:
            return []
        # Preserve subject terms while translating to arXiv field syntax.
        clauses = [f'all:"{term}"' for term in terms]
        query = "(" + " AND ".join(clauses) + ")"
        if request.cutoff:
            query += (
                f" AND submittedDate:[{request.cutoff:%Y%m%d%H%M} "
                f"TO {request.inclusive_end or datetime.now(timezone.utc):%Y%m%d%H%M}]"
            )
        feed = await self.fetch(client, "https://export.arxiv.org/api/query", {
            "search_query": query, "max_results": request.limit,
        }, response_type="xml")
        if feed.tag != _ATOM + "feed":
            raise ProviderError("invalid_response", "Expected an arXiv Atom feed")
        results = []
        for entry in feed.findall(_ATOM + "entry"):
            identifier = entry.findtext(_ATOM + "id", "")
            match = re.fullmatch(r"https?://arxiv\.org/abs/((?:[a-z.-]+/)?[0-9.]+)(?:v[0-9]+)?", identifier, re.IGNORECASE)
            if not match:
                continue
            path = f"pdf/{match[1]}.pdf" if "pdf" in request.source_types else f"abs/{match[1]}"
            result = self.result(
                f"https://arxiv.org/{path}", entry.findtext(_ATOM + "title"),
                entry.findtext(_ATOM + "summary"), entry.findtext(_ATOM + "published"),
            )
            if result:
                results.append(result)
        return results


class PubMed(Provider):
    name = "pubmed"
    categories = ("science",)
    domains = ("pubmed.ncbi.nlm.nih.gov",)
    source_types = ("paper",)
    filters = ("time_range",)
    timeout = 4
    min_interval = 2

    async def search(self, client, request):
        common = {"db": "pubmed", "retmode": "json", "tool": "trawlr"}
        if "@" in settings.search_contact:
            common["email"] = settings.search_contact
        params = {**common, "term": request.query, "retmax": request.limit, "sort": "relevance"}
        if request.cutoff:
            params.update(
                datetype="pdat", mindate=request.cutoff.strftime("%Y/%m/%d"),
                maxdate=(request.inclusive_end or datetime.now(timezone.utc)).strftime("%Y/%m/%d"),
            )
        ids = (await self.fetch(client, f"{_NCBI}/esearch.fcgi", params))["esearchresult"]["idlist"]
        ids = [item for item in ids[:request.limit] if item.isdecimal()]
        if not ids:
            return []
        data = await self.fetch(client, f"{_NCBI}/esummary.fcgi", {**common, "id": ",".join(ids)})
        records = data["result"]
        results = []
        for identifier in ids:
            item = records.get(identifier) or {}
            raw_date = item.get("epubdate") or item.get("pubdate") or ""
            date = None
            try:
                date = datetime.strptime(raw_date, "%Y %b %d").date().isoformat()
            except ValueError:
                pass
            result = self.result(
                f"https://pubmed.ncbi.nlm.nih.gov/{identifier}/", item.get("title"),
                item.get("fulljournalname"), date,
            )
            if result:
                results.append(result)
        return results


class Crossref(Provider):
    """Bibliographic search, enriched with OpenAlex open-access links and citations.

    OpenAlex bills a keyword search at 10 of its 1,000 free daily credits but a
    batch DOI filter at 1, so Crossref does the searching and a single OpenAlex
    call per search adds where each paper can be read for free.
    """

    name = "crossref"
    categories = ("science", "ai")
    domains = ("doi.org",)
    source_types = ("paper",)
    filters = ("time_range",)
    min_interval = 2.1
    timeout = 6
    enrichment_timeout = 2

    def __init__(self) -> None:
        super().__init__()
        self._openalex_paused_until = 0.0

    async def search(self, client, request):
        params = {
            "query.bibliographic": request.query, "rows": request.limit,
            "select": "DOI,title,abstract,container-title,published",
        }
        if request.cutoff:
            params["filter"] = f"from-pub-date:{request.cutoff.date().isoformat()}"
            if request.inclusive_end:
                params["filter"] += f",until-pub-date:{request.inclusive_end.date().isoformat()}"
        if "@" in settings.search_contact:
            params["mailto"] = settings.search_contact
        data = await self.fetch(client, "https://api.crossref.org/works", params)
        results = []
        for item in data["message"]["items"]:
            parts = ((item.get("published") or {}).get("date-parts") or [[]])[0]
            date = None
            if len(parts) == 3:
                try:
                    date = datetime(*parts).date().isoformat()
                except (TypeError, ValueError):
                    pass
            title = (item.get("title") or [""])[0]
            journal = (item.get("container-title") or [""])[0]
            if doi := item.get("DOI"):
                result = self.result(
                    f"https://doi.org/{quote(doi, safe='/')}", title, item.get("abstract") or journal, date,
                )
                if result:
                    result["doi"] = doi.lower()
                    results.append(result)
        await self._enrich(client, results)
        for result in results:
            result.pop("doi", None)
        return results

    async def _enrich(self, client, results: list[dict]) -> None:
        dois = [r["doi"] for r in results if "|" not in r["doi"] and "," not in r["doi"]]
        if not dois or time.monotonic() < self._openalex_paused_until:
            return
        params = {
            "filter": "doi:" + "|".join(dois), "per-page": len(dois),
            "select": "doi,cited_by_count,open_access,best_oa_location",
        }
        if "@" in settings.search_contact:
            params["mailto"] = settings.search_contact
        try:
            async with asyncio.timeout(self.enrichment_timeout):
                data = await self.fetch(client, "https://api.openalex.org/works", params)
        except Exception as exc:
            error = self.classify_error(exc)
            if error.kind == "rate_limited":
                self._openalex_paused_until = time.monotonic() + (error.retry_after or 3600)
            return
        works = {
            str(work.get("doi") or "").removeprefix("https://doi.org/").lower(): work
            for work in data.get("results") or []
        }
        for result in results:
            work = works.get(result["doi"])
            if not work:
                continue
            notes = []
            if isinstance(cited := work.get("cited_by_count"), int):
                notes.append(f"Cited by {cited}.")
            location = work.get("best_oa_location") or {}
            free_copy = location.get("pdf_url") or location.get("landing_page_url")
            if (work.get("open_access") or {}).get("is_oa") and public_url(free_copy) and "doi.org/" not in free_copy:
                notes.append(f"Open access copy; DOI {result['url']}.")
                result["url"] = free_copy
            if notes:
                result["content"] = " ".join(notes) + " " + result["content"]


class GDELT(Provider):
    name = "gdelt"
    categories = ("news",)
    filters = ("time_range", "language")
    timeout = 4
    min_interval = 10

    def cache_key(self, request):
        return (*super().cache_key(request), request.include_domains, request.exclude_domains)

    def supports(self, request):
        return not request.window_end or request.window_end > datetime.now(timezone.utc) - timedelta(days=365)

    async def search(self, client, request):
        query = "news" if routing.headline_window(request.query) else request.query
        if request.include_domains:
            domains = " OR ".join(f"domain:{domain}" for domain in request.include_domains)
            query += f" ({domains})" if len(request.include_domains) > 1 else f" {domains}"
        for domain in request.exclude_domains:
            query += f" -domain:{domain}"
        if request.language and request.language.lower().split("-", 1)[0] == "en":
            query += " sourcelang:english"
        params = {
            "query": query, "mode": "artlist", "format": "json",
            "maxrecords": max(5, request.limit),
        }
        if request.date_window and not request.time_range:
            now = datetime.now(timezone.utc)
            start = max(request.date_window.start, now - timedelta(days=365))
            end = min(request.window_end or now, now)
            if start >= end:
                return []
            params.update(startdatetime=start.strftime("%Y%m%d%H%M%S"), enddatetime=end.strftime("%Y%m%d%H%M%S"))
        else:
            params["timespan"] = {"day": "1d", "week": "7d", "month": "30d", "year": "90d"}.get(request.time_range, "30d")
        data = await self.fetch(client, "https://api.gdeltproject.org/api/v2/doc/doc", params)
        if data == {}:
            return []
        # GDELT's seendate is when it indexed an article. Page extraction can
        # establish publication time for a strict date filter.
        return [
            result for item in data["articles"]
            if (result := self.result(item.get("url"), item.get("title")))
        ]


class PublisherFeed(Provider):
    categories = ("news",)
    dated_results = True
    supports_headlines = True
    max_results = 100
    min_interval = 60

    def __init__(self, url: str):
        super().__init__()
        self.url = url
        self.name = "rss-" + hashlib.sha256(url.encode()).hexdigest()[:12]

    def cache_key(self, request):
        return (self.name,)

    async def search(self, client, request):
        root = await self.fetch(client, self.url, response_type="xml")
        results = []
        if root.tag == _ATOM + "feed":
            for entry in root.findall(_ATOM + "entry")[:self.max_results]:
                link = next(
                    (node.get("href", "") for node in entry.findall(_ATOM + "link")
                     if node.get("rel", "alternate") == "alternate"), "",
                )
                if link and (result := self.result(
                    urljoin(self.url, link), entry.findtext(_ATOM + "title"),
                    entry.findtext(_ATOM + "summary") or entry.findtext(_ATOM + "content"),
                    entry.findtext(_ATOM + "published"),
                )):
                    results.append(result)
        elif root.tag == "rss":
            for item in root.findall("./channel/item")[:self.max_results]:
                link = item.findtext("link")
                if link and (result := self.result(
                    urljoin(self.url, link), item.findtext("title"),
                    item.findtext("description"), item.findtext("pubDate"),
                )):
                    results.append(result)
        else:
            raise ProviderError("invalid_response", "Expected an RSS 2.0 or Atom feed")
        return results

    def select(self, results, request):
        now = datetime.now(timezone.utc)
        headlines = routing.headline_window(request.query) is not None
        terms = {term.casefold() for term in query_terms(request.query)}
        if not terms:
            terms = set(re.findall(r"[^\W_]+", request.query.casefold()))
        if routing.is_news_query(request.query):
            terms = routing.news_topic_terms(terms)
        scored = []
        for result in results:
            published = request.date_window.parse_date(result.get("publishedDate")) if request.date_window else parse_source_date(result.get("publishedDate"))
            if request.date_window:
                if published is None or not request.date_window.contains(published, now):
                    continue
            elif published and (published > now or (request.cutoff and published < request.cutoff)):
                continue
            if headlines:
                if published:
                    scored.append((published, result))
                continue
            title_words = set(re.findall(r"[^\W_]+", result["title"].casefold()))
            snippet_words = set(re.findall(r"[^\W_]+", result["content"].casefold()))
            score = 2 * len(terms & title_words) + len(terms & snippet_words)
            if score:
                scored.append((score, result))
        scored.sort(key=lambda item: item[0], reverse=True)
        return [result for _, result in scored[:request.limit]]
