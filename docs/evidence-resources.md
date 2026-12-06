# Evidence resources

Every successfully scraped search document is stored in shared Valkey under a
content-derived SHA-256 identifier. Its chunks receive identifiers derived from
the document ID, position, and text. These stable handles are exposed as:

- `web-search://documents/{document_id}`
- `web-search://chunks/{chunk_id}`

Search passages include their chunk URI when available, and search results
include the document URI. `read(target)` returns up to three chunks for a URL
or document reference and one passage for a chunk reference. When more text
is available, continue with the returned `resource_uri` and use
`next_chunk_start` as the next call's `chunk_start`.

MCP resource reads also resolve these handles. The payload expires according to
`EVIDENCE_TTL_S` and can be resolved by any replica connected to the same Valkey.
