# Architecture notes

1. Apply the caller's search scope and date qualifiers.
2. Send one request to SearXNG on a cache miss and use its selected engines.
3. Rank title and snippet candidates and attach eligible stored evidence to matching URLs.
4. Return source URLs and previews.
5. Open pages on demand through `read` and store their document and chunk handles in Valkey.

- [Search retrieval and freshness](retrieval-and-freshness.md)
- [Evidence resources](evidence-resources.md)
