"""Return a bounded outline using navigation and published sitemap URLs."""

import asyncio
import logging
import time
from urllib.parse import urlsplit, urlunsplit
import uuid

from trawlr import observability
from trawlr.common import _warning
from trawlr.http import urls as url_utils
from trawlr.config.settings import _MAX_MAP_URLS
from trawlr.crawling.operations import _crawl_url_in_scope
from trawlr.discovery import sites
from trawlr.http import validators
from trawlr.http.site import origin_of
from trawlr.presentation import models

log = logging.getLogger("trawlr")
_MAX_DEEPER_PAGES = 2


def _parent_path(url: str, known: dict[str, dict], root_url: str) -> str:
    parsed = urlsplit(url)
    path = parsed.path.rstrip("/")
    while "/" in path and path:
        path = path.rsplit("/", 1)[0]
        candidate = url_utils.normalize_url(urlunsplit((parsed.scheme, parsed.netloc, path, "", "")))
        if candidate in known:
            return known[candidate]["url"]
    return root_url


async def map_impl(
    url: str,
    max_urls: int = 25,
    include_patterns: list[str] | None = None,
    observe: bool = True,
) -> dict:
    """Outline one site or subtree from public navigation and sitemaps."""
    root_url = (await validators.validate_public_urls([url], maximum=1))[0]
    request_id = uuid.uuid4().hex
    max_urls = validators.validate_positive_int("max_urls", max_urls, maximum=_MAX_MAP_URLS)
    include_patterns = validators.normalize_glob_patterns(include_patterns, field_name="include_patterns")
    started = time.monotonic()
    warnings: list[dict] = []
    pages_visited = 0
    root = {
        "url": root_url, "domain": url_utils.domain_from_url(root_url), "title": None,
        "depth": 0, "discovered_from": None, "link_type": "seed",
    }
    entries = {url_utils.normalize_url(root_url): root}
    limit_reached = False

    def add(candidate: str, title: str | None, parent: str):
        nonlocal limit_reached
        if not _crawl_url_in_scope(
            candidate, root_url=root_url, same_domain_only=True, include_patterns=include_patterns,
        ):
            return
        normalized = url_utils.normalize_url(candidate)
        if normalized in entries:
            return
        if len(entries) >= max_urls:
            limit_reached = True
            return
        entries[normalized] = {
            "url": candidate, "domain": url_utils.domain_from_url(candidate), "title": title,
            "depth": entries[url_utils.normalize_url(parent)]["depth"] + 1,
            "discovered_from": parent, "link_type": "internal",
        }

    def add_navigation(links: list[dict], parent: str) -> None:
        for link in links:
            add(link["url"], link.get("title") or sites.page_label(link["url"]), parent)

    def warn(source: str, error: BaseException) -> None:
        warnings.append(_warning("link_discovery_failed", source, str(error) or type(error).__name__))

    try:
        origin = origin_of(root_url)
        policy = await sites.site_policy(origin)
    except Exception as exc:
        warn("robots", exc)
    else:
        async def get_links(page: str) -> dict:
            nonlocal pages_visited
            try:
                result = await sites.navigation(page, origin, policy)
            except Exception as exc:
                warn("navigation", exc)
                return {}
            pages_visited += int(result["visited"])
            return result

        sitemap, home = await asyncio.gather(
            sites.sitemap_urls(origin, policy), get_links(root_url), return_exceptions=True,
        )
        if isinstance(home, BaseException):
            raise home
        root["title"] = home.get("title")
        add_navigation(home.get("links", []), root_url)
        navigation_pages = [entry["url"] for entry in list(entries.values())[1:]]
        if isinstance(sitemap, Exception):
            warn("sitemap", sitemap)
        elif isinstance(sitemap, BaseException):
            raise sitemap
        else:
            def sitemap_priority(candidate: str) -> tuple[bool, int]:
                return _parent_path(candidate, entries, root_url) == root_url, urlsplit(candidate).path.count("/")

            for candidate in sorted(sitemap, key=sitemap_priority):
                add(candidate, sites.page_label(candidate), _parent_path(candidate, entries, root_url))
                if limit_reached:
                    break

        for page in navigation_pages[:_MAX_DEEPER_PAGES]:
            if len(entries) >= max_urls:
                break
            deeper = await get_links(page)
            add_navigation(deeper.get("links", []), page)

    results = [{"rank": rank, **entry} for rank, entry in enumerate(entries.values(), 1)]
    response = models.dump_response(models.MapResponseModel, {
        "url": root_url,
        "results": results,
        "meta": {
            "request_id": request_id, "max_urls_requested": max_urls,
            "urls_returned": len(results), "pages_visited": pages_visited,
            "limit_reached": limit_reached, "warnings": warnings,
            "timings_ms": {"total": int((time.monotonic() - started) * 1000)},
        },
    })
    if observe:
        observability.observe_tool_response("map", response)
    log.info("request_id=%s map url=%s returned=%d warnings=%d", request_id, root_url, len(results), len(warnings))
    return response
