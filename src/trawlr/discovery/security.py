"""Vulnerability advisories from OSV.dev (free, no key)."""

from __future__ import annotations

import asyncio
from datetime import datetime
from urllib.parse import quote

from trawlr.config import routing
from trawlr.discovery.packages import OSV_ECOSYSTEMS, PackageRef, parse_package
from trawlr.discovery.provider import Provider, plain_text

_API = "https://api.osv.dev/v1"
_SEVERITY_RANK = {"CRITICAL": 0, "HIGH": 1, "MODERATE": 2, "MEDIUM": 2, "LOW": 3}


def _advisory_id(raw: str) -> str:
    prefix, _, rest = raw.partition("-")
    prefix = prefix.upper()
    return f"{prefix}-{rest.lower()}" if prefix == "GHSA" else f"{prefix}-{rest.upper()}"


def _severity(vuln: dict) -> str | None:
    label = (vuln.get("database_specific") or {}).get("severity")
    return label.upper() if isinstance(label, str) and label else None


def _fixed_versions(vuln: dict, package: PackageRef | None) -> list[str]:
    fixed = []
    for affected in vuln.get("affected") or []:
        name = (affected.get("package") or {}).get("name", "")
        if package and name.lower() != package.name.lower():
            continue
        for version_range in affected.get("ranges") or []:
            if version_range.get("type") == "GIT":
                continue  # commit hashes, not versions a reader can act on
            fixed += [event["fixed"] for event in version_range.get("events") or [] if event.get("fixed")]
    return list(dict.fromkeys(fixed))


def _affected_packages(vuln: dict) -> list[str]:
    names = [
        f"{package.get('ecosystem')} {package.get('name')}"
        for affected in vuln.get("affected") or []
        if (package := affected.get("package") or {}).get("name") and package.get("ecosystem")
    ]
    return list(dict.fromkeys(names))


class OSV(Provider):
    """Advisory lookups by ID, and known vulnerabilities for a package version."""

    name = "osv"
    categories = ("security",)
    domains = ("osv.dev",)
    dated_results = True
    timeout = 6
    min_interval = 1
    max_results = 10

    def _package(self, request) -> PackageRef | None:
        terms = {word.lower() for word in request.query.split()}
        if not terms & routing.SECURITY_TERMS:
            return None
        return parse_package(request.query, ignore=routing.SECURITY_TERMS)

    def supports(self, request):
        return bool(routing.ADVISORY_ID.search(request.query) or self._package(request))

    async def search(self, client, request):
        ids = list(dict.fromkeys(_advisory_id(match) for match in routing.ADVISORY_ID.findall(request.query)))
        if ids:
            vulns = await self._details(client, ids[:request.limit])
            return self._results(vulns, None, request.limit)
        package = self._package(request)
        if package is None:
            return []
        if package.ecosystem:
            body = {"package": {"name": package.name, "ecosystem": package.ecosystem}}
            if package.version:
                body["version"] = package.version
            data = await self.fetch(client, f"{_API}/query", json_body=body)
            vulns = [(vuln, package.ecosystem) for vuln in data.get("vulns") or []]
            if not vulns and package.version:
                return [clean] if (clean := self._clean_result(package)) else []
            return self._results(vulns, package, request.limit)
        # No ecosystem named: ask every major ecosystem in one batch, then fetch details.
        queries = [
            {"package": {"name": package.name, "ecosystem": ecosystem}, **({"version": package.version} if package.version else {})}
            for ecosystem in OSV_ECOSYSTEMS
        ]
        data = await self.fetch(client, f"{_API}/querybatch", json_body={"queries": queries})
        matches = [
            (vuln["id"], ecosystem)
            for ecosystem, result in zip(OSV_ECOSYSTEMS, data.get("results") or [])
            for vuln in (result or {}).get("vulns") or []
        ]
        ecosystems = dict(matches[:request.limit])
        details = await self._details(client, list(ecosystems))
        return self._results([(vuln, ecosystems[vuln["id"]]) for vuln, _ in details], package, request.limit)

    async def _details(self, client, ids: list[str]) -> list[tuple[dict, str | None]]:
        found = await asyncio.gather(*(
            self.fetch(client, f"{_API}/vulns/{quote(advisory, safe='')}", allow_missing=True) for advisory in ids
        ))
        return [(vuln, None) for vuln in found if vuln]

    def _results(self, vulns: list[tuple[dict, str | None]], package: PackageRef | None, limit: int) -> list[dict]:
        vulns.sort(key=lambda item: (
            _SEVERITY_RANK.get(_severity(item[0]) or "", 4), -_timestamp(item[0].get("published")),
        ))
        results = []
        for vuln, ecosystem in vulns[:limit]:
            advisory = vuln.get("id")
            if not isinstance(advisory, str):
                continue
            aliases = [alias for alias in vuln.get("aliases") or [] if alias.startswith("CVE-")]
            title = f"{advisory}: {vuln.get('summary') or plain_text(vuln.get('details'), 120) or 'advisory'}"
            if aliases and not advisory.startswith("CVE-"):
                title += f" ({', '.join(aliases[:2])})"
            facts = []
            if severity := _severity(vuln):
                facts.append(f"Severity {severity}")
            if package:
                where = " ".join(filter(None, (ecosystem or package.ecosystem, package.name)))
                facts.append(f"affects {where} {package.version}" if package.version else f"affects {where}")
            elif affected := _affected_packages(vuln):
                facts.append("affects " + ", ".join(affected[:3]) + (" and others" if len(affected) > 3 else ""))
            if fixed := _fixed_versions(vuln, package):
                facts.append("fixed in " + ", ".join(fixed[:4]))
            snippet = "; ".join(facts) + (". " if facts else "") + plain_text(vuln.get("details"), 2000)
            if result := self.result(f"https://osv.dev/vulnerability/{advisory}", title, snippet, vuln.get("published")):
                results.append(result)
        return results

    def _clean_result(self, package: PackageRef) -> dict | None:
        url = f"https://osv.dev/list?q={quote(package.name, safe='')}&ecosystem={quote(package.ecosystem or '', safe='')}"
        return self.result(
            url, f"No known OSV advisories for {package.ecosystem} {package.name} {package.version}",
            f"OSV.dev lists no published vulnerabilities affecting {package.ecosystem} {package.name} "
            f"{package.version}. Absence from OSV is not proof the version is safe.",
        )


def _timestamp(value: object) -> float:
    try:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00")).timestamp()
    except ValueError:
        return 0.0
