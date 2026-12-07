"""Encyclopedias, developer platforms, registries, and public catalogs."""

from datetime import datetime, timezone
import re
from time import time
from urllib.parse import quote

from trawlr.config.settings import settings
from trawlr.discovery.provider import Provider, ProviderError, plain_text


def _wiki_language(language: str | None) -> str:
    base = (language or "en").lower().split("-", 1)[0]
    return base if re.fullmatch(r"[a-z]{2,12}", base) else "en"


def _wiki_results(data: dict, *keys: str) -> list:
    if error := data.get("error"):
        if error.get("code") in {"maxlag", "ratelimited"}:
            raise ProviderError("rate_limited", "Wikimedia requested backoff", retry_after=60)
        raise ProviderError("request_rejected", "Wikimedia rejected the query")
    for key in keys:
        data = data[key]
    if not isinstance(data, list):
        raise ProviderError("invalid_response", "Expected a list of Wikimedia results")
    return data


class Wikipedia(Provider):
    name = "wikipedia"
    categories = ("general", "geography")
    domains = ("wikipedia.org",)
    filters = ("language",)
    min_interval = 2

    async def search(self, client, request):
        host = f"{_wiki_language(request.language)}.wikipedia.org"
        data = await self.fetch(client, f"https://{host}/w/api.php", {
            "action": "query", "list": "search", "srnamespace": 0, "srlimit": request.limit,
            "srsearch": request.query, "srprop": "snippet", "format": "json",
        })
        return [
            result for item in _wiki_results(data, "query", "search")
            if (result := self.result(
                f"https://{host}/wiki/{quote(item['title'].replace(' ', '_'), safe='')}",
                item["title"], item.get("snippet"),
            ))
        ]


class Wikidata(Provider):
    name = "wikidata"
    categories = ("general", "geography")
    domains = ("wikidata.org",)
    filters = ("language",)
    min_interval = 2

    async def search(self, client, request):
        data = await self.fetch(client, "https://www.wikidata.org/w/api.php", {
            "action": "wbsearchentities", "search": request.query, "type": "item",
            "language": _wiki_language(request.language), "uselang": _wiki_language(request.language),
            "limit": request.limit, "format": "json",
        })
        return [
            result for item in _wiki_results(data, "search")
            if re.fullmatch(r"Q[0-9]+", item.get("id", "")) and (result := self.result(
                f"https://www.wikidata.org/wiki/{item['id']}", item.get("label"), item.get("description"),
            ))
        ]


class GitHub(Provider):
    name = "github"
    categories = ("programming", "packages", "ai")
    domains = ("github.com",)
    source_types = ("repo", "issue_tracker")
    filters = ("time_range", "source_type")
    min_interval = 13

    def cache_key(self, request):
        return (*super().cache_key(request), request.source_types)

    async def search(self, client, request):
        issues = "issue_tracker" in request.source_types and "repo" not in request.source_types
        endpoint = "issues" if issues else "repositories"
        query = request.query[:256]
        if issues:
            query += " is:issue"
        if request.cutoff:
            query += f" created:>={request.cutoff.date().isoformat()}"
        if request.inclusive_end:
            query += f" created:<={request.inclusive_end.date().isoformat()}"
        data = await self.fetch(client, f"https://api.github.com/search/{endpoint}", {
            "q": query, "per_page": request.limit,
        }, headers={"Accept": "application/vnd.github+json"})
        return [
            result for item in data["items"]
            if (result := self.result(
                item.get("html_url"), item.get("title") if issues else item.get("full_name"),
                item.get("body") if issues else item.get("description"), item.get("created_at"),
            ))
        ]


class StackExchange(Provider):
    name = "stackexchange"
    categories = ("programming",)
    domains = ("stackoverflow.com",)
    source_types = ("qa",)
    filters = ("time_range",)
    min_interval = 4

    async def search(self, client, request):
        params = {"q": request.query, "site": "stackoverflow", "pagesize": request.limit, "sort": "relevance"}
        if request.cutoff:
            params["fromdate"] = int(request.cutoff.timestamp())
        if request.inclusive_end:
            params["todate"] = int(request.inclusive_end.timestamp())
        data = await self.fetch(client, "https://api.stackexchange.com/2.3/search/advanced", params)
        if backoff := data.get("backoff"):
            self._back_off(float(backoff))
        if data.get("quota_remaining") == 0:
            # The anonymous quota resets at midnight UTC.
            self._back_off(86400 - time() % 86400)
        return [
            result for item in data["items"]
            if (result := self.result(
                item.get("link"), item.get("title"), "Tags: " + ", ".join(item.get("tags") or []),
                _epoch_date(item.get("creation_date")),
            ))
        ]


def _epoch_date(value: object) -> str | None:
    if isinstance(value, int) and 0 <= value < 253402300800:
        return datetime.fromtimestamp(value, timezone.utc).isoformat()
    return None


class PyPI(Provider):
    name = "pypi"
    categories = ("packages",)
    domains = ("pypi.org",)
    max_results = 1
    dated_results = True

    def supports(self, request):
        return bool(re.fullmatch(r"[A-Za-z0-9](?:[A-Za-z0-9_.-]{0,198}[A-Za-z0-9])?", request.query))

    def cache_key(self, request):
        return self.name, re.sub(r"[-_.]+", "-", request.query).lower()

    async def search(self, client, request):
        name = self.cache_key(request)[1]
        data = await self.fetch(client, f"https://pypi.org/pypi/{name}/json", allow_missing=True)
        if data is None:
            return []
        info = data["info"]
        uploaded = min(
            (file["upload_time_iso_8601"] for file in data.get("urls", []) if file.get("upload_time_iso_8601")),
            default=None,
        )
        result = self.result(
            info.get("project_url"), f"{info['name']} {info['version']}", info.get("summary"), uploaded,
        )
        return [result] if result else []


class Npm(Provider):
    name = "npm"
    categories = ("packages",)
    domains = ("npmjs.com",)
    min_interval = 2
    dated_results = True

    async def search(self, client, request):
        data = await self.fetch(client, "https://registry.npmjs.org/-/v1/search", {
            "text": request.query, "size": request.limit,
        })
        return [
            result for item in data["objects"] if (package := item.get("package")) and (result := self.result(
                f"https://www.npmjs.com/package/{quote(package['name'], safe='@/')}",
                f"{package['name']} {package['version']}", package.get("description"), package.get("date"),
            ))
        ]


class Crates(Provider):
    name = "crates"
    categories = ("packages",)
    domains = ("crates.io",)
    min_interval = 2
    dated_results = True

    async def search(self, client, request):
        data = await self.fetch(client, "https://crates.io/api/v1/crates", {
            "q": request.query, "per_page": request.limit,
        })
        return [
            result for item in data["crates"] if (result := self.result(
                f"https://crates.io/crates/{quote(item['id'], safe='')}",
                item.get("name"), item.get("description"), item.get("created_at"),
            ))
        ]


class HuggingFace(Provider):
    name = "huggingface"
    categories = ("ai",)
    domains = ("huggingface.co",)
    dated_results = True

    async def search(self, client, request):
        data = await self.fetch(client, "https://huggingface.co/api/models", {
            "search": request.query, "limit": request.limit, "expand": ["createdAt", "pipeline_tag", "tags"],
        })
        if not isinstance(data, list):
            raise ProviderError("invalid_response", "Expected a list of Hugging Face models")
        return [
            result for item in data if (result := self.result(
                f"https://huggingface.co/{quote(item['id'], safe='/')}", item["id"],
                " · ".join(filter(None, [item.get("pipeline_tag"), *(item.get("tags") or [])[:12]])),
                item.get("createdAt"),
            ))
        ]


class WorldBank(Provider):
    name = "worldbank"
    categories = ("economics", "government", "geography")
    domains = ("worldbank.org",)

    async def search(self, client, request):
        if re.fullmatch(r"[a-z]{2,5}(?:\.[a-z0-9-]+){2,6}", request.query, re.IGNORECASE):
            indicator = request.query.upper()
            data = await self.fetch(client, f"https://api.worldbank.org/v2/indicator/{indicator}", {
                "format": "json", "source": 2,
            })
            if isinstance(data, list) and len(data) == 2:
                return [
                    result for item in data[1] or [] if (result := self.result(
                        f"https://data.worldbank.org/indicator/{indicator}", item.get("name"), item.get("sourceNote"),
                    ))
                ]
            if isinstance(data, list) and data and data[0].get("message"):
                return []
            raise ProviderError("invalid_response", "Expected World Bank indicator metadata")
        data = await self.fetch(client, "https://microdata.worldbank.org/index.php/api/catalog/search", {
            "sk": request.query, "ps": request.limit,
        })
        return [
            result for item in data["result"]["rows"] if (result := self.result(
                item.get("url"), item.get("title"), item.get("abstract") or item.get("authoring_entity"),
            ))
        ]


class DataGov(Provider):
    name = "datagov"
    categories = ("government", "economics", "geography")
    domains = ("catalog.data.gov",)
    min_interval = 5
    rate_limit_cooldown = 3600

    async def search(self, client, request):
        data = await self.fetch(client, "https://api.gsa.gov/technology/datagov/v4/search", {
            "q": request.query, "per_page": request.limit,
        }, headers={"X-Api-Key": settings.data_gov_api_key})
        return [
            result for item in data["results"] if (result := self.result(
                f"https://catalog.data.gov/dataset/{quote(item['slug'], safe='')}",
                item.get("title"), item.get("description") or item.get("publisher"),
            ))
        ]


class EDGAR(Provider):
    name = "edgar"
    categories = ("finance", "government")
    domains = ("sec.gov",)
    filters = ("time_range",)
    min_interval = 3

    async def search(self, client, request):
        if cik := re.fullmatch(r"(?:CIK\s*)?(\d{1,10})", request.query, re.IGNORECASE | re.ASCII):
            return await self._company_filings(client, request, int(cik[1]))
        params = {"q": request.query, "size": request.limit}
        if request.cutoff:
            params.update(dateRange="custom", startdt=request.cutoff.date().isoformat())
        if request.inclusive_end:
            params["enddt"] = request.inclusive_end.date().isoformat()
        data = await self.fetch(client, "https://efts.sec.gov/LATEST/search-index", params)
        results = []
        for item in data["hits"]["hits"]:
            source = item["_source"]
            accession, _, filename = item.get("_id", "").partition(":")
            cik = next(iter(source.get("ciks") or []), "")
            if not (cik.isascii() and cik.isdecimal()):
                continue
            form = plain_text(source.get("form"), 100)
            company = ", ".join((source.get("display_names") or [])[:2])
            result = self._filing(
                int(cik), accession, filename, company, form, source.get("file_date"),
                source.get("file_description") or source.get("file_type"),
            )
            if result:
                results.append(result)
        return results

    def _filing(self, cik, accession, filename, company, form, date, description):
        if not re.fullmatch(r"[0-9]{10}-[0-9]{2}-[0-9]{6}", accession) or not filename:
            return None
        directory = f"https://www.sec.gov/Archives/edgar/data/{cik}/{accession.replace('-', '')}"
        return self.result(
            f"{directory}/{quote(filename, safe='')}", f"{company} · {form} · {date or ''}", description, date,
        )

    async def _company_filings(self, client, request, cik):
        data = await self.fetch(client, f"https://data.sec.gov/submissions/CIK{cik:010d}.json", allow_missing=True)
        if data is None:
            return []
        filings = data["filings"]["recent"]
        results = []
        for accession, filename, form, date, description in zip(
            filings["accessionNumber"], filings["primaryDocument"], filings["form"],
            filings["filingDate"], filings["primaryDocDescription"],
        ):
            if request.cutoff and date < request.cutoff.date().isoformat():
                continue
            if request.inclusive_end and date > request.inclusive_end.date().isoformat():
                continue
            result = self._filing(cik, accession, filename, data["name"], form, date, description)
            if result:
                results.append(result)
            if len(results) >= request.limit:
                break
        return results
