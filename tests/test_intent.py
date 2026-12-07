from trawlr.config.search import candidate_budget
from trawlr.ranking.intent import classify
from trawlr.ranking import source_quality
import pytest


def test_time_range_forces_current_events_intent():
    profile = classify("AI model announcements", time_range="month")

    assert profile.name == "current_events"


@pytest.mark.parametrize("query, expected", [
    ("Python asyncio API documentation", "technical_documentation"),
    ("transformer attention arxiv paper", "academic_research"),
    ("compare laptop prices versus desktop prices", "comparison"),
])
def test_time_range_preserves_topical_intent(query, expected):
    profile = classify(query, time_range="month")
    assert profile.name == expected


def test_comparison_intent_precedes_product_keywords():
    profile = classify("compare laptop prices versus desktop prices")

    assert profile.name == "comparison"


def test_candidate_pool_is_larger_than_final_result_budget():
    assert candidate_budget(3) > 3
    assert candidate_budget(8) > 8


@pytest.mark.parametrize("url", [
    "https://superuser.com/questions/1", "https://serverfault.com/questions/1",
    "https://askubuntu.com/questions/1", "https://unix.stackexchange.com/questions/1",
])
def test_network_sites_classify_as_qa(url):
    assert source_quality.source_type(url) == "qa"
