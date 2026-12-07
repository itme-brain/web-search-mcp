"""Environment-backed settings and shared constants."""

import re
from typing import Literal
from zoneinfo import ZoneInfo

from pydantic import Field
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    searxng_url: str = "http://searxng:8080"
    search_mode: Literal["federated", "searxng"] = "federated"
    enable_searxng_fallback: bool = False
    discovery_timeout: float = Field(default=5.0, gt=0, le=30)
    search_fetch_timeout: float = Field(default=10.0, gt=0, le=60)
    search_contact: str = ""
    search_rss_feeds: str = ""
    search_timezone: ZoneInfo = ZoneInfo("UTC")
    search_disabled_providers: str = ""
    data_gov_api_key: str = ""
    crawl4ai_url: str = "http://crawl4ai:11235"
    crawl4ai_api_token: str = ""
    rerank_backend: str = "flashrank"
    rerank_model: str = "ms-marco-MiniLM-L-12-v2"
    rerank_device: str | None = None
    rerank_batch_size: int = 16
    rerank_max_length: int = 512
    request_timeout: int = 30
    max_results: int = 10
    max_scrape: int = 5
    max_candidates: int = 60
    max_pdf_bytes: int = 25 * 1024 * 1024
    max_text_bytes: int = 10 * 1024 * 1024


settings = Settings()

SEARXNG_URL = settings.searxng_url
CRAWL4AI_URL = settings.crawl4ai_url
CRAWL4AI_API_TOKEN = settings.crawl4ai_api_token
RERANK_BACKEND = settings.rerank_backend
RERANK_MODEL = settings.rerank_model
RERANK_DEVICE = settings.rerank_device
RERANK_BATCH_SIZE = settings.rerank_batch_size
RERANK_MAX_LENGTH = settings.rerank_max_length
REQUEST_TIMEOUT = settings.request_timeout
MAX_RESULTS = settings.max_results
MAX_SCRAPE = settings.max_scrape
MAX_CANDIDATES = settings.max_candidates
MAX_PDF_BYTES = settings.max_pdf_bytes
MAX_TEXT_BYTES = settings.max_text_bytes

_HTTP_TIMEOUT = max(REQUEST_TIMEOUT // 2, 10)
_MAX_CONTENT_CHARS = 20000
_MAX_EXTRACT_CONTENT_CHARS = 200000
_TITLE_DEDUP_THRESHOLD = 97.0
_TOP_CHUNKS = 3
_MAX_CHUNKS_PER_PAGE = 10
_CHUNK_GAP = "\n\n[…]\n\n"
_MAX_EXTRACT_URLS = 20
_MAX_MAP_URLS = 50
_SNIFF_MAX_BYTES = 8192
_DOWNLOAD_CHUNK_BYTES = 65536
_DISPLAY_CHUNK_COUNT = 3
_MIN_RELEVANCE_SCORE = 0.05

VALID_TIME_RANGES = frozenset({"day", "week", "month", "year"})

_WHITESPACE = re.compile(r"\s+")
_PILCROW_LINK = re.compile(r"\[¶\]\([^)]*\)")
_MARKDOWN_LINK = re.compile(r"\[[^\]]+\]\([^)]+\)")
