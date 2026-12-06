# Architecture notes

1. Route the caller's query using its filters and deterministic intent rules.
2. Query the matching direct providers concurrently and interleave their results.
3. Rerank title and snippet candidates before spending the page-fetch budget.
4. Fetch selected pages and merge eligible cached evidence.
5. Rerank extracted passages and persist evidence with expiry in Valkey.
6. Return passages, source URLs, and MCP document and chunk handles.

- [Federated retrieval and freshness](retrieval-and-freshness.md)
- [Evidence resources](evidence-resources.md)
- [Production canary](production-canary.md)
