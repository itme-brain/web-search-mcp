"""Internet Archive snapshots for pages that are blocked, broken, or gone."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
import re
from urllib.parse import quote

from trawlr.config.settings import HTTP_TIMEOUT
from trawlr.http import public
from trawlr.http.policy import identifying_user_agent

AVAILABILITY_API = "https://archive.org/wayback/available"
_MAX_RESPONSE_BYTES = 64 * 1024
_TIMESTAMP = re.compile(r"\d{14}")


@dataclass(frozen=True)
class Snapshot:
    raw_url: str
    """The archived bytes as originally served, without the Wayback toolbar or link rewriting."""
    view_url: str
    """The archive page a person would open."""
    archived_at: str
    """When the Internet Archive captured the page (ISO 8601, UTC)."""


async def closest_snapshot(url: str) -> Snapshot | None:
    """Return the most recent successful capture of `url`, if the archive has one."""
    query = f"{AVAILABILITY_API}?url={quote(url, safe='')}"
    headers = {"User-Agent": identifying_user_agent(), "Accept": "application/json"}
    async with public.open_stream(query, timeout=HTTP_TIMEOUT, headers=headers) as (response, _final_url):
        if response.status_code != 200:
            return None
        data = json.loads(await public.read_bounded(response, max_bytes=_MAX_RESPONSE_BYTES))
    closest = (data.get("archived_snapshots") or {}).get("closest") or {}
    timestamp = str(closest.get("timestamp") or "")
    if not closest.get("available") or str(closest.get("status")) != "200" or not _TIMESTAMP.fullmatch(timestamp):
        return None
    captured = datetime.strptime(timestamp, "%Y%m%d%H%M%S").replace(tzinfo=timezone.utc)
    return Snapshot(
        raw_url=f"https://web.archive.org/web/{timestamp}id_/{url}",
        view_url=f"https://web.archive.org/web/{timestamp}/{url}",
        archived_at=captured.isoformat(),
    )
