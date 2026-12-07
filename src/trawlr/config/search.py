"""Internal search budgets and lightweight validators."""

from trawlr.common import _validate_positive_int
from trawlr.config.settings import MAX_CANDIDATES

def candidate_budget(num_results: int) -> int:
    """Return a broad pre-scrape pool independent of the output budget."""
    return min(max(num_results * 4, 12), MAX_CANDIDATES)


def validate_optional_positive_int(name: str, value: int | None, *, maximum: int) -> int | None:
    if value is None:
        return None
    return _validate_positive_int(name, value, maximum=maximum)
