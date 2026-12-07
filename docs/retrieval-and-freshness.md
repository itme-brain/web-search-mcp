# Search retrieval and freshness

SearXNG returns candidates for every search and manages its own engines.
Compose mounts [searxng/config/trawlr.yml](../searxng/config/trawlr.yml) to enable
JSON responses with SearXNG's defaults. `just setup` stores the signing secret
in `.env`.

Valkey caches SearXNG responses. Concurrent matching searches share one
request on a cache miss. Per-engine errors appear in search warnings, and
available results remain usable. News roundups use SearXNG's News category.

Use `site:example.org` or `include_domains` to scope a search. Domain and source
filters also apply to the returned URLs. The `map` tool outlines a site from
its public navigation and sitemaps.

Search returns ranked links and previews. Use `read` to fetch a result page
and get document and chunk handles. When a live page is blocked or unavailable,
`read` can use the Internet Archive and label the capture date. Archived copies
stay out of the live page cache.

Put dates in the `query` argument. `Today`, `yesterday`, `this week`, `last week`,
and the equivalent month and year phrases select calendar periods in
`SEARCH_TIMEZONE`. Weeks start on Monday. `Past week` and `last 7 days` select
rolling windows. An explicit date or range works as a qualifier for roundups and
queries such as `papers published from 2026-12-01 to 2026-12-05`. Dates that form
the subject, such as the year in `2024 election`, stay in the search terms.

Trawlr passes rolling time ranges to SearXNG and applies publication date
filters to the returned results. Strict date windows exclude sources with
unknown or out-of-window publication dates. Cached search responses
get tighter age limits for dated requests, and page and semantic memory are
bypassed. The result's
`meta.date_filter` includes the cutoff, window end, and exclusion counts.

Unbounded searches can attach stored passages to URLs returned by SearXNG. Page snapshots, optional semantic chunks, and
document and chunk handles expire in Valkey. Compose caps Valkey memory with
eviction. The local reranking and embedding backends operate on retrieved text.
