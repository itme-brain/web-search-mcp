"""Typed response models for MCP tool structured output."""

from typing import Any

from pydantic import BaseModel, ConfigDict


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class WarningModel(StrictModel):
    type: str
    source: str
    detail: str


class TimingModel(StrictModel):
    search: int | None = None
    candidate_rerank: int | None = None
    scrape: int | None = None
    semantic: int | None = None
    rerank: int | None = None
    total: int


class RerankerModel(StrictModel):
    name: str
    model: str


class DocumentMetadataModel(StrictModel):
    """Citation metadata that accompanies a page response.

    Structural info (headings, code blocks, links) is not duplicated
    here — trafilatura's markdown output already carries it inline in
    the `content` field where the LLM can see it directly.
    """
    author: str | None = None
    date: str | None = None
    site_name: str | None = None
    description: str | None = None
    word_count: int | None = None
    language: str | None = None
    reference_version: str | None = None
    canonical_url: str | None = None
    final_url: str | None = None
    source: str | None = None
    api_url: str | None = None
    pageid: int | None = None
    diagnostic: str | None = None
    http_status: int | None = None
    retry_after_seconds: float | None = None
    error: str | None = None
    archived_at: str | None = None
    archive_url: str | None = None
    live_error: str | None = None


class SearchPassageModel(StrictModel):
    citation: str | None = None
    text: str
    score: float | None = None
    chunk_id: str | None = None
    resource_uri: str | None = None


class SearchResultModel(StrictModel):
    rank: int
    title: str
    url: str
    domain: str
    source_type: str | None = None
    provider: str | None = None
    retrieval_source: str | None = None
    best_score: float | None = None
    latest_date: str | None = None
    snippet: str | None = None
    content: str | None = None
    passages: list[SearchPassageModel] = []
    scraped: bool
    seen_recently: bool
    metadata: DocumentMetadataModel | None = None
    document_id: str | None = None
    resource_uri: str | None = None


class EvidenceReadResponseModel(StrictModel):
    reference: str
    status: str
    kind: str
    document_id: str | None = None
    chunk_id: str | None = None
    url: str
    title: str | None = None
    content: str
    resource_uri: str | None = None
    cached: bool
    error: str | None = None
    metadata: DocumentMetadataModel | None = None
    chunk_start: int | None = None
    chunks_returned: int | None = None
    total_chunks: int | None = None
    next_chunk_start: int | None = None
    truncated: bool = False
    chunk_resource_uris: list[str] = []


class RetrievalStepModel(StrictModel):
    query: str
    provider: str | None = None
    error: str | None = None
    page: int
    results: int
    failed: bool
    upstream_time_range: str | None = None
    upstream_category: str | None = None


class DateFilterModel(StrictModel):
    policy: str
    cutoff: str
    window_end: str
    excluded_undated: int
    excluded_outside_window: int
    eligible: int


class SearchMetaModel(StrictModel):
    request_id: str | None = None
    profile: str = "search"
    intent: str = "general_web_research"
    candidate_pool_size: int = 0
    next_actions: list[str] = []
    num_results_requested: int
    num_results_returned: int
    scrape_top: int
    max_passages: int | None = None
    max_chars_per_result: int | None = None
    search_queries: list[str] = []
    source_types: list[str] | None = None
    search_backend: str
    retrieval_steps: list[RetrievalStepModel] = []
    date_filter: DateFilterModel | None = None
    reranker: RerankerModel
    semantic_hits: int = 0
    degraded: bool
    warnings: list[WarningModel]
    timings_ms: TimingModel


class SearchResponseModel(StrictModel):
    query: str
    time_range: str | None = None
    include_domains: list[str] | None = None
    exclude_domains: list[str] | None = None
    results: list[SearchResultModel]
    meta: SearchMetaModel


class MapResultModel(StrictModel):
    rank: int
    url: str
    domain: str
    title: str | None = None
    link_text: str | None = None
    depth: int
    discovered_from: str | None = None
    link_type: str


class MapMetaModel(StrictModel):
    request_id: str | None = None
    max_urls_requested: int
    urls_returned: int
    pages_visited: int
    limit_reached: bool = False
    warnings: list[WarningModel]
    timings_ms: TimingModel


class MapResponseModel(StrictModel):
    url: str
    results: list[MapResultModel]
    meta: MapMetaModel


def dump_response(model_cls: type[BaseModel], payload: dict[str, Any]) -> dict[str, Any]:
    """Validate a tool payload and preserve omitted optional keys."""
    return model_cls.model_validate(payload).model_dump(mode="python", exclude_unset=True)
