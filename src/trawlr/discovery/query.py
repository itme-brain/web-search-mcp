"""Search query operators that scope discovery (`site:`)."""

import re

from trawlr.http import validators


_SITE_FILTER = re.compile(r"(?<!\S)site:([a-z0-9][a-z0-9.-]*\.[a-z0-9]+)(?!\S)", re.IGNORECASE)


def site_filter(query: str, include_domains: list[str]) -> tuple[str, list[str]]:
    sites = validators.normalize_domains(_SITE_FILTER.findall(query), field_name="site")
    if not sites:
        return query, include_domains
    if include_domains:
        intersections = []
        for site in sites:
            for domain in include_domains:
                if validators.match_domain(site, [domain]):
                    intersections.append(site)
                elif validators.match_domain(domain, [site]):
                    intersections.append(domain)
        sites = intersections
        if not sites:
            raise ValueError("site: and include_domains must share at least one domain")
    return validators.validate_query(_SITE_FILTER.sub("", query)), list(dict.fromkeys(sites))
