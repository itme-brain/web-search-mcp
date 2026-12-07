"""Community discussion indexes."""

import re

from trawlr.discovery.provider import Provider

# Words that route a query here but rarely appear in story titles; Algolia
# requires every query word to match, so sending them returns nothing.
_CUE_WORDS = frozenset({
    "hn", "hackernews", "ycombinator", "hacker", "news", "discussion", "discussions",
    "thread", "threads", "comments", "on", "about",
})


class HackerNews(Provider):
    """Discussed Hacker News stories through the free Algolia search API.

    Results link to the HN discussion, which is what HN adds over the article
    itself; the linked article is named in the snippet. Comment search is left
    out: ranked by text match alone it mostly returns job threads and asides,
    while a story's discussion page already carries its comments.
    """

    name = "hackernews"
    categories = ("discussion", "programming")
    domains = ("news.ycombinator.com",)
    source_types = ("forum",)
    filters = ("time_range",)
    dated_results = True
    min_interval = 1
    min_comments = 3

    async def search(self, client, request):
        numeric = [f"num_comments>={self.min_comments}"]
        if request.cutoff:
            numeric.append(f"created_at_i>={int(request.cutoff.timestamp())}")
        if request.window_end:
            numeric.append(f"created_at_i<{int(request.window_end.timestamp())}")
        topic = " ".join(word for word in re.findall(r"\S+", request.query) if word.lower() not in _CUE_WORDS)
        data = await self.fetch(client, "https://hn.algolia.com/api/v1/search", {
            "query": (topic or request.query)[:512], "tags": "story", "hitsPerPage": request.limit,
            "numericFilters": ",".join(numeric),
        })
        results = []
        for hit in data["hits"]:
            item_id = str(hit.get("objectID") or "")
            if not item_id.isdigit():
                continue
            details = [f"{hit.get('points') or 0} points", f"{hit.get('num_comments') or 0} comments"]
            if hit.get("url"):
                details.append(f"links to {hit['url']}")
            snippet = "; ".join(details) + (f". {hit['story_text']}" if hit.get("story_text") else "")
            if result := self.result(
                f"https://news.ycombinator.com/item?id={item_id}", hit.get("title"), snippet, hit.get("created_at"),
            ):
                results.append(result)
        return results
