"""Discover indexed pages through a configured YaCy peer."""

import httpx

from trawlr.discovery.provider import Provider, SearchRequest


class YaCy(Provider):
    name = "yacy"
    categories = ()
    filters = ("language",)
    max_results = 10
    cache_empty_results = False

    def __init__(self, endpoint: str) -> None:
        super().__init__()
        self.endpoint = endpoint.rstrip("/") + "/yacysearch.json"

    def cache_key(self, request: SearchRequest) -> tuple:
        return (*super().cache_key(request), self.endpoint)

    async def search(self, client: httpx.AsyncClient, request: SearchRequest) -> list[dict]:
        params = {
            "query": request.query,
            "maximumRecords": request.limit,
            "contentdom": "text",
            "resource": "global",
            "verify": "cacheonly",
        }
        if request.language and request.language != "all":
            params["lr"] = "lang_" + request.language.partition("-")[0].lower()
        data = await self.fetch(client, self.endpoint, params)
        channels = data["channels"]
        items = channels[0].get("items", []) if channels else []
        return [
            result for item in items[:request.limit]
            if (result := self.result(item.get("link"), item.get("title"), item.get("description")))
        ]
