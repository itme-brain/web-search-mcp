from web_search_mcp.config.search import candidate_budget
from web_search_mcp.ranking.intent import classify
from web_search_mcp.ranking.terms import query_terms
from web_search_mcp.tools.search import _interleave_result_groups
import pytest


def test_time_range_forces_current_events_intent():
    profile = classify("AI model announcements", time_range="month")

    assert profile.name == "current_events"
    assert profile.freshness_sensitive is True


@pytest.mark.parametrize("query, expected", [
    ("Python asyncio API documentation", "technical_documentation"),
    ("transformer attention arxiv paper", "academic_research"),
    ("compare laptop prices versus desktop prices", "comparison"),
])
def test_time_range_preserves_topical_intent(query, expected):
    profile = classify(query, time_range="month")
    assert profile.name == expected
    assert profile.freshness_sensitive


def test_comparison_intent_precedes_product_keywords():
    profile = classify("compare laptop prices versus desktop prices")

    assert profile.name == "comparison"


def test_provider_terms_drop_query_modifiers():
    assert query_terms("What are current best practices for microservices architecture?") == [
        "microservices", "architecture",
    ]


def test_candidate_merge_fairly_represents_provider_groups():
    groups = [
        [{"url": f"https://broad.example/{i}"} for i in range(10)],
        [{"url": f"https://subject.example/{i}"} for i in range(10)],
        [{"url": f"https://official.example/{i}"} for i in range(10)],
    ]

    bounded = _interleave_result_groups(groups)[:6]

    assert [result["url"] for result in bounded] == [
        "https://broad.example/0",
        "https://subject.example/0",
        "https://official.example/0",
        "https://broad.example/1",
        "https://subject.example/1",
        "https://official.example/1",
    ]


def test_candidate_pool_is_larger_than_final_result_budget():
    assert candidate_budget(3) > 3
    assert candidate_budget(8) > 8
