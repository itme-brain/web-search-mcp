# trawlr

Self-hosted MCP web retrieval for local and hosted LLM agents. Search uses a self-hosted SearXNG instance.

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

## Configuration

Setup creates `.env` and generates the internal service credentials.
Use `.env` for local overrides. Compose reads default settings and image
versions from [docker-compose.yml](docker-compose.yml). See
[env.sample](env.sample) for the available overrides.

On an existing install, remove copied image pins from `.env` to follow the
versions in Compose.

FastMCP 4 is deliberately pinned to the `4.0.0b1` beta. The server negotiates
both modern sessionless and legacy session-based MCP transports.

### Search

The default stack includes SearXNG, Crawl4AI, and Valkey. SearXNG runs on the
internal Compose network and uses its default engines. The
[checked-in settings](searxng/config/trawlr.yml) enable JSON responses. The setup
command generates the signing secret in `.env`.

Trawlr sends one SearXNG request on a cache miss and ranks the results.
Use `site:example.org` or the `include_domains` argument to scope a query.

See [retrieval and freshness](docs/retrieval-and-freshness.md) for caching and
date filters.

## Developer workflows

```sh
nix develop --command just setup-python
nix develop --command just test
nix develop --command just smoke --url http://localhost:8002/mcp
```

## Layout

```
Dockerfile                          MCP server image
docker-compose.yml                  MCP + SearXNG + Crawl4AI + Valkey
env.sample                          credential placeholders and optional overrides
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
    discovery/                      SearXNG search and site navigation
    presentation/                   Pydantic models, search response shaping, markdown formatters
    tools/                          search, map, and read tool entry points
searxng/config/
  trawlr.yml                        enabled engines and ranking weights
tests/                              pytest suite
eval/                               benchmark queries, scorer, live smoke tests
```
