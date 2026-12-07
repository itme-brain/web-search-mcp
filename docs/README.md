# Architecture notes

1. Route the caller's query using its filters and deterministic intent rules.
2. Query the matching direct providers concurrently and interleave their results.
3. Rank title and snippet candidates and merge eligible stored evidence.
4. Return source URLs and previews.
5. Open pages on demand through `read` and store their document and chunk handles in Valkey.

- [Federated retrieval and freshness](retrieval-and-freshness.md)
- [Evidence resources](evidence-resources.md)
