# trawlr

Self-hosted MCP web retrieval for local and hosted LLM agents. Discovery queries free public sources directly.

What it does:

- web search with ranked links and source snippets
- stable document/chunk handles for targeted follow-up reads
- full-page document extraction for known URLs
- bounded site outlines
- intent-aware candidate reranking, freshness-safe caching, and optional semantic retrieval
- no paid search API required

The server is designed for small tool-using models: few tools, sane defaults, transparent output, and minimal knobs exposed to the model.

*This server is intended to run behind a reverse proxy that handles TLS or on a trusted local network.*
*It is not recommended to expose the raw MCP port directly to the internet.*

## Install

Download a tagged version from the repository's **Tags** page on GitHub,
extract it, and `cd` into the extracted directory.

Nix provides the pinned development and deployment tools. The host must provide
a running Docker daemon.

```sh
nix run .#deploy
```

The MCP endpoint will be available at:

```text
http://localhost:8002/mcp
```

## Connect

Use a URL reachable from the client backend. The MCP endpoint has no
authentication, so the host port listens on `127.0.0.1` only. If the client
runs in a container, attach it to the `trawlr_default` network and use
`http://trawlr:8000/mcp`, or put a reverse proxy in front. Set
`MCP_BIND_ADDRESS=0.0.0.0` only when a firewall guards the port: Docker's
published ports bypass host firewalls such as ufw.

### Open WebUI

Add a connection under **Admin Settings → Integrations**. Select **MCP (Streamable
HTTP)** and enter the server's `/mcp` URL. [Open WebUI integration guide](https://docs.openwebui.com/tutorials/integrations/mcp-notion/)

### LibreChat

Add a Streamable HTTP server in MCP Settings or in `librechat.yaml`. For a
private network address, add its exact host and port under
`mcpSettings.allowedAddresses`. [LibreChat MCP configuration](https://www.librechat.ai/docs/configuration/librechat_yaml/object_structure/mcp_servers)

```yaml
mcpServers:
  trawlr:
    type: streamable-http
    url: http://trawlr:8000/mcp
```

### Pi

Add this to your Pi MCP server config:

```json
{
  "mcpServers": {
    "trawlr": {
      "type": "streamable-http",
      "url": "http://localhost:8002/mcp"
    }
  }
}
```

## Tool guide

| Tool | Use it for |
|---|---|
| `search(query)` | Find up to ten sources with short previews. Use `read` to open a result URL. |
| `map(url)` | See up to 25 pages in a site tree built from navigation and sitemaps. |
| `read(target)` | Open a URL or expand an evidence reference. |

Search accepts optional date and domain filters. Reads return up to three
chunks. Follow the continuation's document reference and `chunk_start` to
read more. When a page is blocked, broken, or its domain is gone, `read`
returns the Internet Archive's latest capture instead, labelled with its
capture date.

## Config example

Copy `env.sample` to `.env` and start with the defaults. The top section is all most users need.

```sh
cp env.sample .env
```

Core defaults:

```dotenv
MCP_HOST_PORT=8002
REQUEST_TIMEOUT=30

RERANK_BACKEND=flashrank
RERANK_MODEL=ms-marco-MiniLM-L-12-v2
RERANK_DEVICE=cpu

ENABLE_SEMANTIC_CACHE=1
```

Notes:

- Advanced config options are documented in `env.sample`
- FastMCP 4 is deliberately pinned to the `4.0.0b1` beta; the server negotiates
  both modern sessionless and legacy session-based MCP transports

### Direct sources

`search` selects providers using the query and its filters. It broadens
discovery when the first group underfills.

| Query topic | Providers |
|---|---|
| General knowledge | Wikipedia and Wikidata |
| Programming | Published references for Python, React, Rust, MDN, Java, Nix, Nixpkgs, Perl, and C/C++ (cppreference), plus GitHub (issues for error messages), Stack Exchange, and Hacker News |
| Computing | Stack Exchange sites by topic: Unix & Linux, Ask Ubuntu, Server Fault, Super User, and others |
| Discussion | Hacker News stories with active discussion (ask for `hn` or scope to `news.ycombinator.com`) |
| Security | OSV.dev advisories by ID (CVE, GHSA, PYSEC, ...) or for a package and version, e.g. `is jinja2 2.4.1 vulnerable` |
| Packages | PyPI exact package lookup, npm, crates.io; deps.dev for named Go, Maven, NuGet, and RubyGems packages (latest version, licence, advisories, source) |
| AI and ML | Hugging Face model metadata, arXiv, Crossref (with OpenAlex), GitHub |
| Science | arXiv, PubMed, Crossref with OpenAlex open-access links and citation counts |
| News | GDELT and configured publisher RSS 2.0 or Atom feeds |
| Economics | World Bank Microdata Library and indicator lookup, Data.gov with a free key |
| Government | World Bank Microdata Library, Data.gov with a free key, SEC EDGAR with a contact email |
| US law and regulation | Federal Register rules, notices, and executive orders; Congress.gov status for cited bills (`H.R. 1`) with the Data.gov key |
| Finance | SEC EDGAR with a contact email |
| Geography | Wikipedia, Wikidata, World Bank Microdata Library, Data.gov with a free key |

Set `SEARCH_CONTACT` to your technical contact email for upstream identification
and EDGAR access. Set `DATA_GOV_API_KEY` if you have a free Data.gov key; the
same api.data.gov key also enables Congress.gov bill lookups.
Set `GITHUB_TOKEN` to raise GitHub's search limit from 10 to 30 requests a
minute; a fine-grained token with no permissions is enough. Supply
up to seven comma-separated HTTPS publisher feeds in `SEARCH_RSS_FEEDS` to
enable general headline searches such as `latest news today`. Choose feeds
published for your intended use. Headlines use the publisher's publication time
and a rolling 24-hour window by default. Put dates in the query, such as
`yesterday's headlines` or `papers published last month`. Calendar periods use
`SEARCH_TIMEZONE` (UTC by default). Use `read` to open an article.
[SEC fair access](https://www.sec.gov/about/developer-resources)
[Data.gov API keys](https://resources.data.gov/catalog-api/)
[api.data.gov keys](https://api.data.gov/signup/)

The default stack runs MCP, Valkey, and Crawl4AI. For open-web discovery,
you can run a local YaCy peer and search its shared peer-to-peer index.

```sh
COMPOSE_PROFILES=yacy YACY_URL=http://yacy:8090 just up
```

YaCy can fill gaps after direct discovery for searches without a required domain
or date range. A strong documentation match or enough relevant direct results
can satisfy the query before YaCy is contacted. Global searches contact other
YaCy peers. The bundled peer listens on the Compose network and needs time to
connect on first startup. To use an existing peer, set `YACY_URL` to its base URL
as seen from `trawlr`.

SearXNG is also available when direct providers and any configured YaCy peer
leave room for more results within the discovery deadline.

```sh
COMPOSE_PROFILES=searxng ENABLE_SEARXNG_FALLBACK=1 just up
```

Use `SEARCH_MODE=searxng` with the same Compose profile to route searches
through SearXNG. The MCP tools use the caller's query and return retrieved
evidence for the caller to reason over.

See [retrieval and freshness](docs/retrieval-and-freshness.md) for budgets,
filter semantics, and provider health.

## Developer workflows

```sh
nix develop --command just setup-python
nix develop --command just test
nix develop --command just smoke --url http://localhost:8002/mcp
```

## Layout

```
Dockerfile                          MCP server image
docker-compose.yml                  MCP + Crawl4AI + Valkey, optional YaCy and SearXNG
env.sample                          default environment variables
flake.nix                           Nix devshell + deploy/teardown
justfile                            task runner recipes
requirements.in / .txt              Python deps (uv-compiled, hash-locked)
src/
  trawlr/
    server.py                       FastMCP entry point, tool wrappers, health/metrics
    common.py                       shared warnings and result dedup/filter helpers
    config/                         settings, search budgets, freshness policy
    http/                           request policy, URL utilities, target validators, safe public fetching
    storage/                        Valkey cache, durable evidence, semantic index, retrieval memory
    extraction/                     HTML/text/PDF extraction and provider adapters
    crawling/                       Crawl4AI client and result parsing for page reads
    ranking/                        intent, reranker lifecycle, candidate/passage ranking, source quality
    discovery/                      direct source adapters, federated routing, SearXNG
    presentation/                   Pydantic models, search response shaping, markdown formatters
    tools/                          search, map, and read tool entry points
searxng/config/
  settings.yml.template             engine allowlist, weights, safesearch
tests/                              pytest suite
eval/                               benchmark queries, scorer, live smoke tests
```
