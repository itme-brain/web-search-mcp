# Federated retrieval and freshness

`search` routes the supplied query to direct providers using lexical cues, filters,
and the existing intent classifier. For example, a
`site:github.com` query can select GitHub even when its text has no programming
keywords. Domain filters also run against the returned URLs. Use `site:domain` in the
query or pass `include_domains` and `exclude_domains`.

For a named domain without a matching native provider, search can match the
query against public sitemap URLs and navigation labels. It can also read
published Sphinx search data when the site advertises it. Scoped discovery
uses short-lived per-site cache entries and observes robots rules and
upstream backoff. A sitemap modification time never serves as a publication
date. [Robots Exclusion Protocol](https://www.rfc-editor.org/rfc/rfc9309)
[Sitemap protocol](https://www.sitemaps.org/protocol.html)
[Sphinx search data](https://www.sphinx-doc.org/en/master/usage/restructuredtext/directives.html)

`map` combines links from the starting page and available sitemaps. It visits
at most two child pages for sparse outlines. The returned tree is scoped to
the starting URL, and the response reports when its URL limit is reached.

Search tries up to three providers in parallel and can broaden to five when
the initial pool underfills. Results are interleaved, deduplicated, and capped at
`MAX_CANDIDATES` before the existing reranker runs. An enabled SearXNG fallback
may contribute one request within the same discovery deadline. General queries
have encyclopedia and entity coverage by default, with additional sources
selected by topical cues. Known page URLs can be opened with `read`.

## Programming references

Symbol-shaped and documentation queries can look up published reference indexes
alongside other providers. For example, `useEffect cleanup` can surface React's
reference and `Array.flatMap` can find its MDN page. `site:` scopes the candidates
to one domain. The built-in references use fixed upstream catalogs and expiring
cache snapshots. Exact lookups enrich up to two matching references, while
other providers can contribute snippets. Ordinary site discovery and Stack
Overflow are still available.

An explicit Python minor version, Rust release, JDK release, Nix minor version,
or Perl release selects its published reference. Java resolves classes through
Oracle's Javadoc indexes and verifies member anchors against the class page.
Nix builtins use the Nix reference manual, `lib.*` uses the stable Nixpkgs manual,
and Perl uses Perldoc's builtin and core module lists. These lookups use HTTPS
and the shared cache. Unversioned lookups use the latest released documentation
published by the project, or its current rolling reference when it uses one.
Results show the published version when available and label an unconfirmed
requested version explicitly. C and C++ symbol lookup uses cppreference, a
community-maintained reference.

## Provider operations

Every adapter declares its categories, native request filters, deadline,
result limit, and minimum interval. Its normalized results include a URL,
title, snippet, provider name, and a publication date when the source supplies
one. Provider payloads are limited to 2 MiB. Add an implementation of
`discovery.provider.Provider` and register it in
`discovery.federation._configured_providers`. Retain the existing Valkey cache
and pipeline when adding sources.

- `DISCOVERY_TIMEOUT` defaults to 5 seconds across discovery. Per-provider
  deadlines can be shorter. Partial successes survive timeouts and access errors.
- Providers limit concurrency and enforce a minimum interval per process.
  HTTP rate limits, Retry-After, and Stack Exchange backoff start a cooldown.
  Deployment replicas sharing a public IP also share the upstream quota.
- The Valkey discovery cache uses a five-minute TTL by default. Successful
  provider responses, including valid empty responses, can be cached. Concurrent
  matching requests in one process share an upstream call. RSS feeds use a
  single cached snapshot per URL and match the query locally.
- `/health` and `/ready` show passive provider health and cooldowns. Default
  readiness checks local Crawl4AI and Valkey. A direct provider outage leaves
  the server available for other sources.
- `meta.retrieval_steps` shows the provider, results, error class, and any
  native date filter. The structured result's `provider` identifies its
  discovery source. An underfilled response with provider or page-fetch
  failures is marked degraded. Confirmed partial coverage is still returned.

OSV.dev answers security questions without a key. An advisory ID (CVE, GHSA,
PYSEC, RUSTSEC, GO, and similar) is looked up directly. A security question that
names one package, optionally with a version and an ecosystem cue (`pip`, `npm`,
`cargo`, `golang`, `maven`, `nuget`, `gem`, `composer`) or an ecosystem-shaped
name (a Go module path, Maven `group:artifact`, or a scoped npm package), lists
the advisories affecting it, most severe first, with fixed versions. Without an
ecosystem cue one batched request checks every major ecosystem. A version with no
advisories in a named ecosystem returns an explicit "no known advisories" result.
Crossref results are enriched with one OpenAlex request per search (a batch DOI
filter, 1 of OpenAlex's 1,000 free daily credits; a keyword search would cost 10).
Each result gains its citation count, and a paper with an open-access copy links
to that copy, so `read` reaches the full text; the DOI stays in the snippet.
Enrichment has a two-second budget and never fails the Crossref results; a rate
limit pauses it until OpenAlex's reset.
deps.dev answers exact package names in Go, Maven, NuGet, and RubyGems, the
ecosystems without their own provider: the latest version, licences, known
advisories, and source repository, for the version named in the query or the
latest. A Go module path or Maven `group:artifact` routes to it without any
keyword. deps.dev has no keyword search, so PyPI, npm, and crates.io keep their
own providers.
The Federal Register searches rules, proposed rules, notices, and presidential
documents without a key, with publication dates filtered upstream. Congress.gov
has no keyword search, so it answers queries that cite a bill (`H.R. 1`,
`S. 2226 118th Congress`, `H.J.Res. 7`) with its title, latest action, sponsor,
and policy area. It uses `DATA_GOV_API_KEY`, sent as a header so the key never
appears in request URLs or logs, and is enabled only when that key is set. Without
a named Congress it tries the current one, then the previous.
PyPI is an exact-name lookup using the public project JSON endpoint. GDELT
searches its recent news index and reports article links. Its index timestamp
cannot establish a publication date. GitHub searches repositories, or issues
for error reports: queries carrying an exception name, a panic, a traceback, a
segfault, an exit code, or a compiler error code. Issue search keeps threads with
at least five comments, where a fix is usually discussed, and error reports also
route to the programming providers when they contain no programming keyword.
GitHub allows 10 unauthenticated searches a minute; an optional `GITHUB_TOKEN`
(a fine-grained token with no permissions is enough) raises that to 30.
Stack Exchange sends each search to one site: the
one a `site:` scope names, otherwise the site whose topic words the query uses
most (Unix & Linux, Ask Ubuntu, Server Fault, Super User, Mathematics, Cross
Validated, Information Security, Database Administrators, TeX, Data Science),
falling back to Stack Overflow. Desktop, server, and shell questions route to it
even without programming keywords. The anonymous quota is 300 requests a day per
IP. Hugging Face searches model repositories. Hacker News searches stories through
Algolia, keeps those with at least three comments, and links each result to its
discussion page. Data.gov returns catalog metadata.
EDGAR availability depends on the SEC's access rules for the deployment's
network. [PyPI JSON API](https://docs.pypi.org/api/json/)
[GDELT DOC API](https://blog.gdeltproject.org/gdelt-doc-2-0-api-debuts/)
[Stack Exchange advanced search](https://api.stackexchange.com/docs/advanced-search)
[Hugging Face Hub endpoints](https://huggingface.co/docs/hub/api)
[Hacker News search API](https://hn.algolia.com/api)
[OSV API](https://google.github.io/osv.dev/api/)
[OpenAlex API](https://docs.openalex.org/)
[deps.dev API](https://docs.deps.dev/api/v3/)
[Federal Register API](https://www.federalregister.gov/developers/documentation/api/v1)
[Congress.gov API](https://api.congress.gov/)
[GitHub search rate limits](https://docs.github.com/en/rest/search/search#rate-limit)

## Fetching and freshness

General headline queries use the first five configured feeds in parallel. The server orders each
feed by publication time and interleaves results across feeds. It defaults to
the last 24 hours unless the caller requests another window. The first page
contains headlines and feed snippets. For older windows with sparse feed
coverage, Trawlr can query GDELT with date bounds and verify publication dates
on the resulting pages. Article extraction on demand runs through `read`.

Search reranks titles, snippets, and URLs before fetching selected pages.
It targets three evidence pages for a first page. Fetches are bounded by `MAX_SCRAPE` and
`SEARCH_FETCH_TIMEOUT` (10 seconds by default). Rejected or timed-out fetches
retain provider snippets. The response shows up to ten distinct sources, with
one short passage per leading result and brief snippets further down. Structured
`scrape_top` counts attempted pages. The shared page cache also serves `read`.

When `read` cannot get a page (an access challenge, an HTTP error, a timeout, or a
host with no DNS answer), it asks the Internet Archive for the latest successful
capture and extracts that instead. The response says it is an archived copy and
includes the capture date, the archive link, and the live error in metadata
(`source`, `archived_at`, `archive_url`, `live_error`). Archived copies are never
written to the shared page cache, so searches and later reads still try the live
page first. There is no fallback when the live attempt was refused for safety (a
target or redirect in private address space) or exceeded the size limits.
[Wayback availability API](https://archive.org/help/wayback_api.php)

Put dates in the `query` argument. `Today`, `yesterday`, `this week`, `last week`,
and the equivalent month and year phrases select calendar periods in
`SEARCH_TIMEZONE`. Weeks start on Monday. `Past week` and `last 7 days` select
rolling windows. An explicit date or range works as a qualifier for roundups and
queries such as `papers published from 2026-12-01 to 2026-12-05`. Dates that form
the subject, such as the year in `2024 election`, stay in the search terms.

Providers with date filtering receive an upstream filter where supported. The
pipeline excludes sources with unknown dates or dates outside the interval. A
provider publication date takes precedence over an extracted page date.
Cached discovery responses and pages get tighter age limits for dated
requests, and page and semantic memory are bypassed. The result's
`meta.date_filter` includes the cutoff, window end, and exclusion counts.
Coverage and popularity signals come from the configured providers. Historical
engagement rankings require a source with dated rankings or engagement history.

Unbounded requests can reuse existing page or semantic evidence with its
retrieval source attached. Page snapshots, optional semantic chunks, and
document and chunk handles expire in Valkey. Compose caps Valkey memory with
eviction. The local reranking and embedding backends operate on retrieved text.
