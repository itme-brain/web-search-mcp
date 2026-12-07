import httpx
import pytest

from trawlr.config import routing
from trawlr.discovery import catalogs, federation
from trawlr.discovery.provider import SearchRequest
from trawlr.ranking import source_quality


@pytest.mark.parametrize("query, site", [
    ("python list comprehension with condition", "stackoverflow"),
    ("bash loop over files with spaces in names", "unix"),
    ("ubuntu apt held broken packages", "askubuntu"),
    ("nginx reverse proxy websocket 502", "serverfault"),
    ("windows 11 bluetooth headset keeps disconnecting", "superuser"),
    ("latex tikz arrow between nodes", "tex"),
    ("logistic regression variance of coefficients", "stats"),
])
def test_stack_exchange_picks_one_topical_site(query, site):
    assert catalogs.StackExchange().site(SearchRequest(query, 5)) == site


def test_scoped_domain_selects_its_site():
    request = SearchRequest("grub boot", 5, include_domains=("superuser.com",))
    assert catalogs.StackExchange().site(request) == "superuser"


def test_sites_cache_separately():
    provider = catalogs.StackExchange()
    assert provider.cache_key(SearchRequest("x", 5)) != provider.cache_key(SearchRequest("x", 5, include_domains=("askubuntu.com",)))


@pytest.mark.asyncio
async def test_request_uses_the_selected_site():
    seen = []

    def handler(request):
        seen.append(request)
        return httpx.Response(200, json={"items": [{
            "link": "https://serverfault.com/questions/1/nginx-502", "title": "nginx 502 with websockets",
            "tags": ["nginx", "websocket"], "creation_date": 1700000000,
        }]})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        response = await catalogs.StackExchange().run(client, SearchRequest("nginx reverse proxy websocket 502", 5), timeout=1)
    assert seen[0].url.params["site"] == "serverfault"
    assert response["results"][0]["url"] == "https://serverfault.com/questions/1/nginx-502"


def test_computing_questions_reach_stack_exchange_without_programming_words():
    query = "windows 11 bluetooth headset keeps disconnecting"
    categories = routing.provider_categories(query, "general_web_research")
    assert "computing" in categories
    names = [p.name for p in federation._routes(SearchRequest(query, 5), categories, include=[], exclude=[])]
    assert "stackexchange" in names[:3]


@pytest.mark.parametrize("url", [
    "https://superuser.com/questions/1", "https://serverfault.com/questions/1",
    "https://askubuntu.com/questions/1", "https://unix.stackexchange.com/questions/1",
])
def test_network_sites_classify_as_qa(url):
    assert source_quality.source_type(url) == "qa"
