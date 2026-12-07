from datetime import datetime
from zoneinfo import ZoneInfo

import pytest

from trawlr.config.freshness import filter_dated_entries
from trawlr.config.query_dates import query_window


ZONE = ZoneInfo("America/New_York")
NOW = datetime.fromisoformat("2026-12-06T20:00:00-05:00")


@pytest.mark.parametrize(("phrase", "start", "end"), [
    ("today", "2026-12-06T05:00:00+00:00", None),
    ("yesterday's", "2026-12-05T05:00:00+00:00", "2026-12-06T05:00:00+00:00"),
    ("yesterdays", "2026-12-05T05:00:00+00:00", "2026-12-06T05:00:00+00:00"),
    ("this week", "2026-11-30T05:00:00+00:00", None),
    ("last week", "2026-11-23T05:00:00+00:00", "2026-11-30T05:00:00+00:00"),
    ("this month", "2026-12-01T05:00:00+00:00", None),
    ("last month", "2026-11-01T04:00:00+00:00", "2026-12-01T05:00:00+00:00"),
    ("this year", "2026-01-01T05:00:00+00:00", None),
    ("last year", "2025-01-01T05:00:00+00:00", "2026-01-01T05:00:00+00:00"),
    ("past week", "2026-11-30T01:00:00+00:00", None),
    ("last 7 days", "2026-11-30T01:00:00+00:00", None),
    ("past 30 days", "2026-11-07T01:00:00+00:00", None),
    ('"December 5, 2026"', "2026-12-05T05:00:00+00:00", "2026-12-06T05:00:00+00:00"),
    ("December 1–5, 2026", "2026-12-01T05:00:00+00:00", "2026-12-06T05:00:00+00:00"),
    ("2026-12-01 to 2026-12-05", "2026-12-01T05:00:00+00:00", "2026-12-06T05:00:00+00:00"),
])
def test_date_qualifiers_resolve_calendar_and_rolling_windows(phrase, start, end):
    query, window = query_window(f"top memes {phrase}", now=NOW, zone=ZONE)
    assert query == "top memes"
    assert window and window.start.isoformat() == start
    assert (window.end.isoformat() if window.end else None) == end


@pytest.mark.parametrize("query", [
    "What happened in the 2024 election?",
    "What happened on December 5, 2026?",
    'how to parse "last week" in Python',
    "news for February 30, 2026",
])
def test_topic_and_invalid_dates_remain_search_text(query):
    assert query_window(query, now=NOW, zone=ZONE) == (query, None)


def test_closed_windows_respect_local_dates_and_exclude_the_end_boundary():
    _, window = query_window("yesterday's top memes", now=NOW, zone=ZONE)
    dates = ["2026-12-05", "2026-12-06T04:59:59Z", "2026-12-06T05:00:00Z", "2026-12-04", ""]
    entries = [{"metadata": {"date": value}} for value in dates]
    eligible, report = filter_dated_entries(entries, window, now=NOW)
    assert eligible == entries[:2]
    assert report["excluded_outside_window"] == 2
    assert report["excluded_undated"] == 1
