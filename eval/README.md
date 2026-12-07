# Evaluation

The benchmark calls the public MCP `search` tool with the same arguments a
client can send. It records the first page, request latency, response size,
Markdown size, warnings, and any fallback use.

## Run

Start the server and run the bundled cases.

```sh
just eval
```

For a paired run, point to two instances that share the same settings except
for `ENABLE_SEARXNG_FALLBACK`. Use separate cache databases and the same
egress network. The runner alternates which endpoint gets each query first.

```sh
just eval --mcp-url http://localhost:8002/mcp --fallback-url http://<second-instance>/mcp --repeats 2
just eval-score eval/runs/<timestamp>.jsonl
```

Each run writes JSONL under `eval/runs/`. The scorer reports each variant and
query separately. The first repetition includes cold queries if the caches
start empty. Later repetitions show the effect of any entries still cached.

## Metrics

- End-to-end p50 and p95 latency, failed calls, empty pages, and fallback attempts.
- Response and Markdown bytes.
- Source usefulness in the first 3, 5, and 10 results. A query can specify
  `expected_urls` for precise pages and `expected_domains` for broader coverage.
  Without labels, the scorer counts results that carry retrieved page evidence.
- Eligible dated results for freshness-sensitive cases.

These scores are proxies for source usefulness. Review the excerpts for cases
where exact answerability matters.

## Reranker comparisons

`just eval-rerankers` starts each configured backend in a fresh Python process
and calls the same public tool over the in-process MCP transport. The local
retrieval services must be reachable from that process.

```sh
just eval-rerankers \
  --spec flashrank=flashrank:ms-marco-MiniLM-L-12-v2 \
  --spec minilm-l12=sentence-transformers:cross-encoder/ms-marco-MiniLM-L-12-v2
```
