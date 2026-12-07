"""Encyclopedias, developer platforms, registries, and public catalogs."""

from datetime import datetime, timezone
import re
from time import time
from urllib.parse import quote

from trawlr.config import routing
from trawlr.discovery import packages
from trawlr.config.settings import settings
from trawlr.discovery.provider import Provider, ProviderError, plain_text
from trawlr.http import validators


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
    """Repository search, or issue search for error reports.

    Unauthenticated search allows 10 requests a minute; a GITHUB_TOKEN (no
    scopes needed for public data) raises that to 30.
    """

    name = "github"
    categories = ("programming", "packages", "ai")
    domains = ("github.com",)
    source_types = ("repo", "issue_tracker")
    filters = ("time_range", "source_type")
    min_issue_comments = 5

    def __init__(self) -> None:
        super().__init__()
        self.token = settings.github_token.strip()
        self.min_interval = 2.1 if self.token else 13

    def searches_issues(self, request) -> bool:
        if request.source_types:
            return "issue_tracker" in request.source_types and "repo" not in request.source_types
        return routing.looks_like_error_report(request.query)

    def cache_key(self, request):
        return (*super().cache_key(request), request.source_types, self.searches_issues(request))

    async def search(self, client, request):
        issues = self.searches_issues(request)
        endpoint = "issues" if issues else "repositories"
        query = request.query[:256]
        if issues:
            # Best match alone favours fresh bot-filed telemetry issues; a real
            # discussion is where an error's fix usually lives.
            query += f" is:issue comments:>={self.min_issue_comments}"
        if request.cutoff:
            query += f" created:>={request.cutoff.date().isoformat()}"
        if request.inclusive_end:
            query += f" created:<={request.inclusive_end.date().isoformat()}"
        headers = {"Accept": "application/vnd.github+json", "X-GitHub-Api-Version": "2022-11-28"}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        data = await self.fetch(client, f"https://api.github.com/search/{endpoint}", {
            "q": query, "per_page": request.limit,
        }, headers=headers)
        if not issues:
            return [
                result for item in data["items"]
                if (result := self.result(
                    item.get("html_url"), item.get("full_name"), item.get("description"), item.get("created_at"),
                ))
            ]
        results = []
        for item in data["items"]:
            repository = str(item.get("repository_url") or "").removeprefix("https://api.github.com/repos/")
            title = f"{repository}#{item.get('number')}: {item.get('title')}" if repository else item.get("title")
            summary = f"{item.get('state', 'open')}, {item.get('comments', 0)} comments. {plain_text(item.get('body'), 2800)}"
            if result := self.result(item.get("html_url"), title, summary, item.get("created_at")):
                results.append(result)
        return results


# Stack Exchange site -> (domain, topic words). One request per search goes to
# the best-matching site; the anonymous quota is 300 requests a day per IP.
STACK_EXCHANGE_SITES: dict[str, tuple[str, frozenset[str]]] = {
    "stackoverflow": ("stackoverflow.com", frozenset()),
    "askubuntu": ("askubuntu.com", frozenset({"ubuntu", "kubuntu", "xubuntu", "apt", "snap", "snapd", "ppa"})),
    "unix": ("unix.stackexchange.com", frozenset({
        "linux", "unix", "bash", "zsh", "shell", "posix", "grep", "sed", "awk", "systemd", "cron", "crontab",
        "chmod", "chown", "ssh", "tmux", "debian", "fedora", "arch", "nixos", "freebsd", "kernel", "fstab",
    })),
    "serverfault": ("serverfault.com", frozenset({
        "nginx", "apache", "httpd", "haproxy", "iptables", "nftables", "firewall", "dhcp", "dns", "bind9",
        "postfix", "raid", "lvm", "zfs", "kvm", "proxmox", "vmware", "ldap", "sysadmin",
    })),
    "superuser": ("superuser.com", frozenset({
        "windows", "macos", "bios", "uefi", "usb", "ssd", "hdd", "bluetooth", "wifi", "laptop", "monitor",
        "keyboard", "excel", "outlook", "powershell", "chrome", "firefox", "router",
    })),
    "math": ("math.stackexchange.com", frozenset({"integral", "derivative", "theorem", "proof", "eigenvalue", "matrix", "calculus"})),
    "stats": ("stats.stackexchange.com", frozenset({"regression", "variance", "bayesian", "p-value", "anova", "statistics", "statistical"})),
    "security": ("security.stackexchange.com", frozenset({"xss", "csrf", "tls", "encryption", "pentest", "malware", "hashing"})),
    "dba": ("dba.stackexchange.com", frozenset({"dba", "replication", "deadlock", "vacuum", "innodb", "postgresql", "mysql"})),
    "tex": ("tex.stackexchange.com", frozenset({"latex", "tikz", "bibtex", "biblatex", "overleaf", "pdflatex"})),
    "datascience": ("datascience.stackexchange.com", frozenset({"datascience", "pandas", "scikit-learn", "sklearn", "keras"})),
}


class StackExchange(Provider):
    name = "stackexchange"
    categories = ("programming", "computing")
    domains = tuple(domain for domain, _ in STACK_EXCHANGE_SITES.values())
    source_types = ("qa",)
    filters = ("time_range",)
    min_interval = 4

    def site(self, request) -> str:
        """Pick the scoped site, else the one whose topic words the query uses most."""
        for site, (domain, _) in STACK_EXCHANGE_SITES.items():
            if any(validators.match_domain(domain, [host]) for host in request.include_domains):
                return site
        words = set(re.findall(r"[\w-]+", request.query.casefold()))
        scores = {site: len(words & topics) for site, (_, topics) in STACK_EXCHANGE_SITES.items()}
        best = max(scores, key=scores.get)
        return best if scores[best] else "stackoverflow"

    def cache_key(self, request):
        return (*super().cache_key(request), self.site(request))

    async def search(self, client, request):
        params = {"q": request.query, "site": self.site(request), "pagesize": request.limit, "sort": "relevance"}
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


class DepsDev(Provider):
    """Exact-name package facts from deps.dev for ecosystems without their own provider.

    Covers Go, Maven, NuGet, and RubyGems: latest version, licences, known
    advisories, and source repository. deps.dev has no keyword search, so it
    answers only when the query names one package in one of these ecosystems.
    """

    name = "depsdev"
    categories = ("packages",)
    domains = ("deps.dev",)
    dated_results = True
    max_results = 1
    timeout = 5
    min_interval = 1
    ecosystems = ("Go", "Maven", "NuGet", "RubyGems")
    _topic_words = frozenset({
        "license", "licence", "licenses", "licences", "dependencies", "dependency", "deps",
        "deprecated", "changelog", "current", "stable", "release", "releases",
    })

    def _package(self, request) -> packages.PackageRef | None:
        ref = packages.parse_package(request.query, ignore=self._topic_words | routing.SECURITY_TERMS)
        return ref if ref and ref.ecosystem in self.ecosystems else None

    def supports(self, request):
        return self._package(request) is not None

    async def search(self, client, request):
        ref = self._package(request)
        if ref is None:
            return []
        system = packages.DEPS_DEV_SYSTEMS[ref.ecosystem]
        base = f"https://api.deps.dev/v3/systems/{system}/packages/{quote(ref.name, safe='')}"
        package = await self.fetch(client, base, allow_missing=True)
        if not package or not package.get("versions"):
            return []
        name = package["packageKey"]["name"]
        listed = [entry["versionKey"]["version"] for entry in package["versions"]]
        latest = next((e["versionKey"]["version"] for e in package["versions"] if e.get("isDefault")), listed[-1])
        version = ref.version if ref.version in listed else latest
        details = await self.fetch(client, f"{base}/versions/{quote(version, safe='')}", allow_missing=True) or {}

        facts = [f"{ref.ecosystem} package."]
        if ref.version and ref.version not in listed:
            facts.append(f"Version {ref.version} is not published; describing the latest.")
        facts.append(f"Latest version {latest}." if version != latest else "This is the latest version.")
        if licenses := details.get("licenses"):
            facts.append("License: " + ", ".join(licenses[:3]) + ".")
        advisories = [item["id"] for item in details.get("advisoryKeys") or [] if item.get("id")]
        if advisories:
            noun = "advisory" if len(advisories) == 1 else "advisories"
            facts.append(f"{len(advisories)} known {noun}: " + ", ".join(advisories[:5]) + ".")
        elif details:
            facts.append("No known advisories.")
        if details.get("isDeprecated"):
            facts.append("Deprecated" + (f": {details['deprecatedReason'].rstrip('.')}." if details.get("deprecatedReason") else "."))
        source = next((link["url"] for link in details.get("links") or [] if link.get("label") == "SOURCE_REPO"), None)
        if source:
            facts.append(f"Source: {source}.")
        result = self.result(
            f"https://deps.dev/{system.lower()}/{quote(name, safe='')}/{quote(version, safe='')}",
            f"{name} {version}", " ".join(facts), details.get("publishedAt"),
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
