"""Resolve explicit date qualifiers in search queries."""

import re
from datetime import date, datetime, time, timedelta, timezone
from zoneinfo import ZoneInfo

from trawlr.config.freshness import DateWindow

_MONTHS = (
    "january", "february", "march", "april", "may", "june", "july", "august",
    "september", "october", "november", "december",
)
_MONTH_NUMBERS = {name: index for index, month in enumerate(_MONTHS, 1) for name in (month, month[:3])}
_MONTH_NUMBERS["sept"] = 9
_MONTH = "(?:" + "|".join(sorted(_MONTH_NUMBERS, key=len, reverse=True)) + ")"
_ISO = r"\d{4}-\d{2}-\d{2}"
_WRITTEN = rf"{_MONTH}\.?\s+\d{{1,2}}(?:st|nd|rd|th)?(?:,\s*|\s+)\d{{4}}"
_DATE = rf"(?:{_ISO}|{_WRITTEN})"
_RELATIVE = re.compile(
    r"\b(?:today|yesterday)(?:['’]?s)?\b|\b(?:this|last)\s+(?:week|month|year)\b"
    r"|\b(?:past|last)\s+\d{1,4}\s+(?:day|week|month|year)s?\b|\bpast\s+(?:day|week|month|year)\b",
    re.IGNORECASE,
)
_ABSOLUTE = re.compile(
    rf"\b(?:(?P<start>{_DATE})\s*(?:\bto\b|\bthrough\b|\band\b|[–—])\s*(?P<end>{_DATE})"
    rf"|(?P<month>{_MONTH})\.?\s+(?P<first>\d{{1,2}})\s*[-–—]\s*(?P<last>\d{{1,2}})(?:,\s*|\s+)(?P<year>\d{{4}})"
    rf"|(?P<day>{_DATE}))\b",
    re.IGNORECASE,
)
_CONNECTOR = re.compile(r"\b(?:(?:on|for|from|during|in)\s+(?:the|between)|on|for|from|during|in|between|the)\s*$", re.IGNORECASE)
_DATED_SOURCE = re.compile(r"\b(?:posted|published|released|announced|articles|posts|releases|papers)\s*$", re.IGNORECASE)
_RANK_REQUEST = re.compile(r"\b(?:top|best|latest|recent)\b", re.IGNORECASE)
_UNIT_DAYS = {"day": 1, "week": 7, "month": 30, "year": 365}
_NEWS_TERMS = {"news", "headline", "headlines"}
_HEADLINE_WORDS = _NEWS_TERMS | {
    "a", "breaking", "current", "find", "for", "get", "give", "global", "happening", "in",
    "international", "latest", "me", "month", "of", "on", "recent", "search", "show", "stories",
    "the", "this", "today", "todays", "top", "update", "updates", "week", "whats", "world",
}


def headline_window(query: str) -> str | None:
    """Recognize requests for a general news roundup and infer its window."""
    words = set(re.findall(r"[^\W_]+(?:-[^\W_]+)*", query.casefold().replace("'", "").replace("’", "")))
    if not words & _NEWS_TERMS or words - _HEADLINE_WORDS:
        return None
    if "month" in words:
        return "month"
    if "week" in words:
        return "week"
    return "day"


def _calendar(label: str, start: date, end: date | None, zone: ZoneInfo) -> DateWindow:
    start_utc = datetime.combine(start, time.min, zone).astimezone(timezone.utc)
    end_utc = datetime.combine(end, time.min, zone).astimezone(timezone.utc) if end else None
    return DateWindow(label, start_utc, end_utc, zone=zone)


def _relative(label: str, now: datetime, zone: ZoneInfo) -> DateWindow:
    today = now.astimezone(zone).date()
    if label == "today":
        return _calendar(label, today, None, zone)
    if label == "yesterday":
        return _calendar(label, today - timedelta(days=1), today, zone)

    relation, *count, unit = label.split()
    unit = unit.rstrip("s")
    if count or relation == "past":
        amount = int(count[0]) if count else 1
        if amount <= 0:
            raise ValueError("Expected a positive duration")
        return DateWindow.trailing(label, amount * _UNIT_DAYS[unit], now)

    if unit == "week":
        start = today - timedelta(days=today.weekday())
        previous = start - timedelta(days=7)
    else:
        start = today.replace(month=1, day=1) if unit == "year" else today.replace(day=1)
        previous = (start - timedelta(days=1)).replace(day=1)
        if unit == "year":
            previous = previous.replace(month=1)
    return _calendar(label, previous, start, zone) if relation == "last" else _calendar(label, start, None, zone)


def _read_date(raw: str) -> date:
    if raw[0].isdigit():
        return date.fromisoformat(raw)
    month, day, year = re.findall(r"[a-z]+|\d+(?:st|nd|rd|th)?", raw.casefold())
    return date(int(year), _MONTH_NUMBERS[month], int(re.match(r"\d+", day)[0]))


def _absolute(match: re.Match, zone: ZoneInfo) -> DateWindow:
    if match["month"]:
        year, month = int(match["year"]), _MONTH_NUMBERS[match["month"].casefold()]
        first, last = date(year, month, int(match["first"])), date(year, month, int(match["last"]))
    else:
        first = _read_date(match["start"] or match["day"])
        last = _read_date(match["end"]) if match["end"] else first
    if last < first:
        raise ValueError("Expected an ordered date range")
    return _calendar(match[0], first, last + timedelta(days=1), zone)


def query_window(query: str, *, now: datetime, zone: ZoneInfo) -> tuple[str, DateWindow | None]:
    """Return topical terms and a window when the date qualifies the sources."""
    for pattern in (_RELATIVE, _ABSOLUTE):
        for match in pattern.finditer(query):
            prefix, suffix = query[:match.start()], query[match.end():]
            quoted = bool(prefix and suffix and prefix[-1] + suffix[0] in {'""', "''", "“”", "‘’"})
            if quoted:
                prefix, suffix = prefix[:-1], suffix[1:]
            connector = _CONNECTOR.search(prefix)
            subject = prefix[:connector.start()] if connector else prefix
            clean = " ".join(f"{subject} {suffix}".split()).strip(" ,:;–—")
            if (pattern is _ABSOLUTE or quoted) and not (
                headline_window(clean) or _DATED_SOURCE.search(subject)
                or _RANK_REQUEST.search(clean)
                or (connector and connector[0].lower().split()[0] in {"from", "during", "between"})
            ):
                continue
            try:
                if pattern is _RELATIVE:
                    label = " ".join(re.sub(r"^(today|yesterday)['’]?s$", r"\1", match[0].casefold()).split())
                    window = _relative(label, now, zone)
                else:
                    window = _absolute(match, zone)
            except (ValueError, OverflowError):
                continue
            return clean or query, window
    return query, None
