"""Freshness policy shared by live retrieval and durable memory boundaries."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone, tzinfo
from email.utils import parsedate_to_datetime

_WINDOW_DAYS = {"day": 1, "week": 7, "month": 30, "year": 365}


@dataclass(frozen=True)
class DateWindow:
    label: str
    start: datetime
    end: datetime | None = None
    rolling: bool = False
    zone: tzinfo = timezone.utc

    @classmethod
    def trailing(cls, label: str, days: int, now: datetime) -> DateWindow:
        return cls(label, now.astimezone(timezone.utc) - timedelta(days=days), rolling=True)

    def contains(self, date: datetime, now: datetime) -> bool:
        return self.start <= date <= now and (self.end is None or date < self.end)

    def includes_older_dates(self, now: datetime) -> bool:
        return self.end is not None or self.start < now - timedelta(days=1)

    def parse_date(self, value: object) -> datetime | None:
        return parse_source_date(value, date_zone=self.zone)

    def cache_key(self) -> tuple[str, ...]:
        if self.rolling:
            return (self.label,)
        return (self.start.isoformat(), self.end.isoformat() if self.end else "")


def rolling_window(time_range: str, now: datetime) -> DateWindow:
    return DateWindow.trailing(time_range, _WINDOW_DAYS[time_range], now)


def parse_source_date(value: object, *, date_zone: tzinfo = timezone.utc) -> datetime | None:
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        stripped = value.strip()
        parsed = datetime.fromisoformat(stripped.replace("Z", "+00:00"))
        if len(stripped) == 10 and parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=date_zone)
    except ValueError:
        try:
            parsed = parsedate_to_datetime(value)
        except (ValueError, TypeError, OverflowError):
            return None
    return parsed.replace(tzinfo=timezone.utc) if parsed.tzinfo is None else parsed.astimezone(timezone.utc)


def normalized_source_date(value: object) -> str | None:
    parsed = parse_source_date(value)
    if parsed is None:
        return None
    if isinstance(value, str) and value.strip() == parsed.date().isoformat():
        return value.strip()
    return parsed.isoformat()


def filter_dated_entries(entries: list[dict], window: DateWindow | str, *, now: datetime | None = None) -> tuple[list[dict], dict]:
    """Exclude undated entries and dates outside the requested interval."""
    now = now or datetime.now(timezone.utc)
    if isinstance(window, str):
        window = rolling_window(window, now)
    end = min(window.end, now) if window.end else now
    report = {"policy": "strict", "cutoff": window.start.isoformat(), "window_end": end.isoformat(),
              "excluded_undated": 0, "excluded_outside_window": 0, "eligible": 0}
    eligible = []
    for entry in entries:
        date = window.parse_date((entry.get("metadata") or {}).get("date"))
        if date is None:
            report["excluded_undated"] += 1
        elif not window.contains(date, now):
            report["excluded_outside_window"] += 1
        else:
            eligible.append(entry)
    report["eligible"] = len(eligible)
    return eligible, report


_PAGE_MAX_AGE_SECONDS = {
    "day": 15 * 60,
    "week": 60 * 60,
    "month": 6 * 60 * 60,
    "year": 24 * 60 * 60,
}
_SEARCH_MAX_AGE_SECONDS = {
    "day": 5 * 60,
    "week": 10 * 60,
    "month": 15 * 60,
    "year": 15 * 60,
}


@dataclass(frozen=True)
class FreshnessPolicy:
    """Cache and memory rules for a normalized optional time range."""

    time_range: str | None
    page_max_age_seconds: int | None
    search_max_age_seconds: int | None
    allow_unverified_memory: bool


def policy_for(time_range: str | None, *, window: DateWindow | None = None, now: datetime | None = None) -> FreshnessPolicy:
    """Build strict policy; bounded requests exclude unverifiable memory."""
    if window and time_range is None:
        duration = (window.end or now or datetime.now(timezone.utc)) - window.start
        time_range = next((name for name, days in _WINDOW_DAYS.items() if duration <= timedelta(days=days)), "year")
    if time_range is None:
        return FreshnessPolicy(None, None, None, True)
    return FreshnessPolicy(
        time_range=time_range,
        page_max_age_seconds=_PAGE_MAX_AGE_SECONDS[time_range],
        search_max_age_seconds=_SEARCH_MAX_AGE_SECONDS[time_range],
        allow_unverified_memory=False,
    )
