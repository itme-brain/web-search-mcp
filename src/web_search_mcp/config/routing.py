"""Deterministic discovery routes."""

import re
from typing import Literal

Category = Literal[
    "general", "programming", "packages", "ai", "science", "news",
    "economics", "government", "finance", "geography",
]

_CATEGORY_TERMS: dict[Category, set[str]] = {
    "finance": {"edgar", "sec", "filing", "filings", "10-k", "10-q", "8-k", "xbrl"},
    "packages": {"pypi", "npm", "crates", "package", "packages", "crate", "pip"},
    "ai": {"huggingface", "llm", "llms", "gguf", "arxiv", "checkpoint"},
    "science": {"pubmed", "crossref", "doi", "journal", "systematic", "preprint", "clinical"},
    "government": {"census", "govinfo", "government", "datagov"},
    "economics": {"gdp", "inflation", "unemployment", "economic", "economics", "fred", "bls"},
    "geography": {"geography", "geographic", "geospatial", "coordinates", "wikidata"},
    "programming": {"github", "stackoverflow", "python", "javascript", "rust", "typescript", "kubernetes"},
}
_INTENT_CATEGORIES: dict[str, Category] = {
    "technical_documentation": "programming",
    "academic_research": "science",
    "current_events": "news",
}


def provider_categories(query: str, intent: str) -> tuple[Category, ...]:
    terms = set(re.findall(r"[\w-]+", query.casefold()))
    categories = [category for category, keywords in _CATEGORY_TERMS.items() if keywords & terms]
    if intent_category := _INTENT_CATEGORIES.get(intent):
        if intent_category not in categories:
            categories.append(intent_category)
    return tuple((*categories, "general"))


def fallback_engines(intent: str, category: Category, *, dated: bool) -> tuple[str, ...]:
    if category == "news":
        return ("bing news",) if dated else ("bing news", "fynd")
    # Direct providers already cover GitHub, Wikipedia, and arXiv.
    allowed = {"bing", "yandex", "fynd", "wiby"}
    engines = dict.fromkeys(engine for stage in engine_stages(intent) for engine in stage)
    return tuple(engine for engine in engines if engine in allowed)


_GENERAL = (("bing", "yandex"), ("fynd", "wiby"))
_ROUTES = {
    "technical_documentation": (("bing", "yandex"), ("github", "stackoverflow", "fynd")),
    "current_events": (("bing news", "google news"), ("bing", "yandex"), ("fynd",)),
    "academic_research": (("bing", "arxiv"), ("yandex", "wikipedia", "fynd")),
    "factual_lookup": (("bing", "wikipedia"), ("yandex", "fynd", "wiby")),
}


def engine_stages(intent: str, *, time_range: str | None = None) -> tuple[tuple[str, ...], ...]:
    """Return staged engine groups for legacy SearXNG discovery."""
    stages = _ROUTES.get(intent, _GENERAL)
    if time_range and intent == "current_events":
        stages = (("bing news",), ("bing", "yandex", "fynd"))
    return (stages[0], tuple(engine for stage in stages[1:] for engine in stage))
