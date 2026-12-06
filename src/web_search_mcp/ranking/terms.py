"""Shared lexical token selection for direct-source queries."""

import re

_STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "by", "for", "from", "how", "in", "is",
    "it", "of", "on", "or", "the", "to", "used", "using", "what", "when", "where",
    "which", "who", "why", "with",
    # Skip request modifiers when an upstream needs subject terms.
    "best", "current", "latest", "practice", "practices", "recent",
}


def query_terms(query: str) -> list[str]:
    terms = [term for term in re.findall(r"[A-Za-z0-9_.+-]{3,}", query) if term.lower() not in _STOP_WORDS]
    return terms[:8]
