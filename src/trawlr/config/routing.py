"""Deterministic discovery routes."""

import re
from typing import Literal

Category = Literal[
    "general", "programming", "packages", "ai", "science", "news",
    "economics", "government", "finance", "geography", "discussion",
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
    "discussion": {"hn", "hackernews", "ycombinator"},
}
_INTENT_CATEGORIES: dict[str, Category] = {
    "technical_documentation": "programming",
    "academic_research": "science",
    "current_events": "news",
}

_NEWS_TERMS = {"news", "headline", "headlines"}
_NEWS_MODIFIERS = {"breaking", "current", "latest", "recent", "today", "todays"}
_HEADLINE_WORDS = _NEWS_TERMS | _NEWS_MODIFIERS | {
    "a", "find", "for", "get", "give", "global", "happening", "in", "international", "me",
    "month", "of", "on", "search", "show", "stories", "the", "this", "top", "update",
    "updates", "week", "whats", "world",
}


def _news_words(query: str) -> list[str]:
    return re.findall(r"[^\W_]+(?:-[^\W_]+)*", query.casefold().replace("'", "").replace("’", ""))


def headline_window(query: str) -> str | None:
    """Recognize requests for a general news roundup and infer its window."""
    words = set(_news_words(query))
    if not words & _NEWS_TERMS or words - _HEADLINE_WORDS:
        return None
    if "month" in words:
        return "month"
    if "week" in words:
        return "week"
    return "day"


def is_news_query(query: str) -> bool:
    words = _news_words(query)
    terms = set(words)
    return bool(terms & _NEWS_TERMS) and (
        bool(headline_window(query)) or bool(terms & _NEWS_MODIFIERS)
        or any(first in _NEWS_TERMS and second in {"about", "on"} for first, second in zip(words, words[1:]))
    )


def news_topic_terms(terms: set[str]) -> set[str]:
    return terms - _HEADLINE_WORDS - {"about"}


def provider_categories(query: str, intent: str) -> tuple[Category, ...]:
    if is_news_query(query):
        return ("news",)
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
    """Return staged engine groups for SearXNG discovery (SEARCH_MODE=searxng)."""
    stages = _ROUTES.get(intent, _GENERAL)
    if time_range and intent == "current_events":
        stages = (("bing news",), ("bing", "yandex", "fynd"))
    return (stages[0], tuple(engine for stage in stages[1:] for engine in stage))
