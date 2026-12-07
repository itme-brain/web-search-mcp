"""Route bounded batches of direct searches and merge partial results."""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
from contextlib import suppress
from dataclasses import replace
from datetime import datetime, timezone

import httpx

from trawlr.common import dedup_results, filter_results_by_domain, make_warning
from trawlr.http import urls as url_utils
from trawlr.http import validators
from trawlr.config import freshness, routing
from trawlr.config.settings import settings
from trawlr.discovery import catalogs, community, government, publications, references, security
from trawlr.discovery.provider import Provider, ProviderError, SearchRequest, public_url
from trawlr.discovery.sites import SiteDirectory
from trawlr.discovery.yacy import YaCy
from trawlr.ranking.search import has_candidate_coverage
from trawlr.ranking import source_quality
from trawlr.discovery import searxng
from trawlr.storage.cache import discovery_cache


class SearXNG(Provider):
    name = "searxng"
    categories = ()
    source_types = ()
    filters = ("language", "time_range")
    timeout = 3
    min_interval = 1

    def cache_key(self, request):
        return (*super().cache_key(request), request.engines)

    async def search(self, client, request):
        data = await searxng.search(
            request.query, num_results=request.limit, language=request.language,
            time_range=request.time_range, engines=request.engines or None,
        )
        if data.get("unresponsive_engines") and not data["results"]:
            raise ProviderError("unavailable", "Fallback engines returned no results")
        return [
            result for item in data["results"] if (result := self.result(
                item.get("url"), item.get("title"), item.get("content"),
                item.get("publishedDate") or item.get("published_date"),
            ))
        ]


def _configured_providers() -> tuple[Provider, ...]:
    providers: list[Provider] = [
        # DepsDev answers only exact Go/Maven/NuGet/RubyGems names, so it can lead.
        references.ReferenceDocs(), catalogs.DepsDev(), catalogs.Wikipedia(), catalogs.Wikidata(), catalogs.GitHub(), catalogs.StackExchange(),
        community.HackerNews(), security.OSV(),
        catalogs.PyPI(), catalogs.Npm(), catalogs.Crates(), catalogs.HuggingFace(),
        publications.Arxiv(), publications.PubMed(), publications.Crossref(),
        catalogs.WorldBank(), government.FederalRegister(),
    ]
    if settings.data_gov_api_key:
        # One api.data.gov key serves both Data.gov and Congress.gov.
        providers += [catalogs.DataGov(), government.CongressBills()]
    if "@" in settings.search_contact:
        providers.append(catalogs.EDGAR())
    feeds = dict.fromkeys(url.strip() for url in settings.search_rss_feeds.split(",") if url.strip())
    for url in list(feeds)[:7]:
        if not public_url(url) or not url.startswith("https://"):
            raise ValueError("SEARCH_RSS_FEEDS must contain public HTTPS feed URLs")
        providers.append(publications.PublisherFeed(url))
    providers.append(publications.GDELT())
    disabled = {name.strip().lower() for name in settings.search_disabled_providers.split(",")}
    return tuple(provider for provider in providers if provider.name not in disabled)


PROVIDERS = _configured_providers()
FALLBACK = SearXNG()
YACY = YaCy(settings.yacy_url) if settings.yacy_url else None


def provider_health() -> dict:
    active = PROVIDERS if settings.search_mode == "federated" else ()
    providers = {provider.name: provider.health() for provider in active}
    if settings.search_mode == "federated":
        if YACY:
            providers[YACY.name] = YACY.health()
        if settings.enable_searxng_fallback:
            providers[FALLBACK.name] = FALLBACK.health()
    return providers


def interleave(groups: list[list[dict]]) -> list[dict]:
    return [
        group[position]
        for position in range(max(map(len, groups), default=0))
        for group in groups
        if position < len(group)
    ]


def _domain_eligible(provider: Provider, include: list[str], exclude: list[str]) -> bool:
    if not provider.domains:
        return True
    return any(
        (not include or validators.match_domain(domain, include) or any(validators.match_domain(host, [domain]) for host in include))
        and not validators.match_domain(domain, exclude)
        for domain in provider.domains
    )


def _routes(
    request: SearchRequest, categories: tuple[routing.Category, ...], *,
    include: list[str], exclude: list[str],
) -> list[Provider]:
    eligible = [
        provider for provider in PROVIDERS
        if provider.supports(request) and _domain_eligible(provider, include, exclude)
        and (not request.source_types or source_quality.matches_kind(provider.source_types, request.source_types))
    ]
    preferred = [
        provider for category in categories for provider in eligible if category in provider.categories
    ]
    if categories == ("news",):
        # Keep topical news indexes in the first batch even with several feeds configured.
        return sorted(dict.fromkeys(preferred), key=lambda provider: provider.supports_headlines)

    if include or request.source_types:
        preferred.extend(provider for provider in eligible if provider.domains)

    if not request.source_types or "web" in request.source_types:
        scoped = [
            SiteDirectory(host) for host in include[:2]
            if re.fullmatch(r"(?:[a-z0-9-]+\.)+[a-z0-9-]+", host)
            and public_url(f"https://{host}/") and not validators.match_domain(host, exclude)
            and not any(
                not isinstance(provider, references.ReferenceDocs)
                and provider.domains and any(validators.match_domain(host, [domain]) for domain in provider.domains)
                for provider in eligible
            )
        ]
        preferred = [provider for provider in eligible if isinstance(provider, references.ReferenceDocs)] + scoped + preferred

    ordered = list(dict.fromkeys(preferred))
    if request.cutoff:
        # Preserve category order for providers with native date filtering or
        # dated records, but save undated encyclopedias for the second batch.
        ordered.sort(key=lambda provider: not (provider.dated_results or "time_range" in provider.filters))
    return ordered


async def _dispatch(
    provider: Provider, request: SearchRequest, *, deadline: float, max_age: int | None,
) -> tuple[list[dict], dict, dict | None]:
    clock = asyncio.get_running_loop().time
    request = replace(request, limit=min(request.limit, provider.max_results))
    key = hashlib.sha256(json.dumps(provider.cache_key(request)).encode()).hexdigest()
    step = {"query": request.query, "provider": provider.name, "page": 1, "results": 0, "failed": False}
    if request.time_range and "time_range" in provider.filters:
        step["upstream_time_range"] = request.time_range

    async def load():
        # The cache task owns the connection, including when its first caller
        # cancels while another caller is waiting for the same response.
        async with httpx.AsyncClient(follow_redirects=False) as client:
            return await provider.run(client, request, timeout=max(0, deadline - clock()))

    try:
        async with asyncio.timeout_at(deadline):
            payload = await discovery_cache.get_or_load(
                key, load, max_age_seconds=max_age,
                cache_if=lambda data: provider.cache_empty_results or bool(data["results"]),
            )
            results = provider.select(payload["results"], request)
    except Exception as exc:
        error = provider.classify_error(exc)
        step.update(failed=True, error=error.kind)
        kind = "provider_skipped" if error.kind in {"cooldown", "local_rate_limit"} else "search_failed"
        return [], step, make_warning(kind, provider.name, f"{error.kind}: {error}")
    step["results"] = len(results)
    return results, step, None


async def collect(
    query: str, *, intent: str,
    language: str | None, time_range: str | None, include_domains: list[str],
    exclude_domains: list[str], source_types: list[str] | None, candidate_budget: int,
    requested: int, max_age: int | None, date_window: freshness.DateWindow | None = None,
    now: datetime | None = None,
) -> tuple[list[dict], list[dict], list[dict], bool]:
    now = now or datetime.now(timezone.utc)
    if date_window is None and time_range:
        date_window = freshness.rolling_window(time_range, now)
    cutoff = date_window.start if date_window else None
    clock = asyncio.get_running_loop().time
    deadline = clock() + settings.discovery_timeout
    categories = routing.provider_categories(query, intent)
    headlines = routing.headline_window(query) is not None
    request = SearchRequest(
        query=query, limit=min(20, max(requested, (candidate_budget + 2) // 3)),
        language=language, time_range=time_range, source_types=tuple(source_types or ()),
        include_domains=tuple(include_domains), exclude_domains=tuple(exclude_domains), intent=intent,
        date_window=date_window,
    )
    ordered = _routes(request, categories, include=include_domains, exclude=exclude_domains)
    if headlines:
        ordered = [provider for provider in ordered if provider.supports_headlines]
    groups: list[list[dict]] = []
    steps: list[dict] = []
    warnings: list[dict] = []

    async def run_batch(providers: list[Provider], batch_request: SearchRequest) -> list[dict]:
        calls = await asyncio.gather(*[
            _dispatch(provider, batch_request, deadline=deadline, max_age=max_age) for provider in providers
        ])
        for results, step, warning in calls:
            groups.append(results)
            steps.append(step)
            if warning:
                warnings.append(warning)
        merged = filter_results_by_domain(interleave(groups), include_domains, exclude_domains)
        return dedup_results([
            result for result in merged if source_quality.matches_source_types(result["url"], source_types)
        ])

    def underfilled(results: list[dict]) -> bool:
        if date_window:
            results = [
                result for result in results
                if (date := date_window.parse_date(result.get("publishedDate"))) and date_window.contains(date, now)
            ]
        return len(results) < requested or (
            (headlines or len(categories) > 1) and not include_domains and not source_types
            and len({url_utils.domain_from_url(result["url"]) for result in results}) < 2
        )

    # Roundups need a cross-section of publishers even when one feed can fill the page.
    primary_count = 5 if headlines else 3
    results = await run_batch(ordered[:primary_count], request)
    secondary = ordered[primary_count:primary_count + 2]
    if secondary and underfilled(results) and clock() < deadline:
        results = await run_batch(secondary, request)

    if (
        YACY and not include_domains and not date_window and not headlines
        and (not source_types or "web" in source_types) and clock() < deadline
    ):
        exact_reference = any(
            references.strong_match(result) and not result.get("reference_version", "").endswith(" unverified")
            for result in results
        )
        if not exact_reference:
            broad = intent in {"general_web_research", "comparison", "product_research"}
            with suppress(TimeoutError):
                async with asyncio.timeout_at(deadline):
                    sufficient = await has_candidate_coverage(
                        query, results, minimum=requested, domain_limit=min(2, requested) if broad else 1,
                    )
                if not sufficient and clock() < deadline:
                    results = await run_batch([YACY], request)

    if settings.enable_searxng_fallback and underfilled(results) and clock() < deadline:
        engines = routing.fallback_engines(intent, categories[0], dated=bool(cutoff))
        scoped_query = query
        if len(include_domains) == 1:
            scoped_query += f" site:{include_domains[0]}"
        fallback_request = replace(
            request, query=scoped_query, engines=engines,
            time_range=time_range if engines == ("bing news",) else None,
        )
        results = await run_batch([FALLBACK], fallback_request)

    if not steps:
        detail = "No configured provider supports this scope"
        if headlines and not any(provider.supports_headlines for provider in PROVIDERS):
            detail = "Headline discovery requires publisher feeds in SEARCH_RSS_FEEDS"
        warnings.append(make_warning("no_matching_provider", "federation", detail))
    return results[:candidate_budget], steps, warnings, bool(steps) and all(step["failed"] for step in steps)
