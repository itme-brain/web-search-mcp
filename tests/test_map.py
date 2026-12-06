from unittest.mock import AsyncMock, patch

import pytest

from tests.conftest import server_module
from web_search_mcp.discovery import sites


ROOT = "https://docs.example.com/guide/"


@pytest.fixture
def site(monkeypatch):
    navigation = AsyncMock(return_value={"title": "Guide", "links": [], "visited": True})
    sitemap = AsyncMock(return_value=[])
    monkeypatch.setattr(sites, "site_policy", AsyncMock(return_value={}))
    monkeypatch.setattr(sites, "navigation", navigation)
    monkeypatch.setattr(sites, "sitemap_urls", sitemap)
    return navigation, sitemap


async def test_map_validates_url():
    with pytest.raises(ValueError, match="invalid URL"):
        await server_module.map_impl("notaurl")


async def test_map_fills_tree_from_sitemap_without_fetching_children(site):
    navigation, sitemap = site
    section, sibling, child = ROOT + "intro/", ROOT + "api/", ROOT + "intro/install.html"
    navigation.return_value["links"] = [{"url": section, "title": "Intro"}, {"url": sibling, "title": "API"}]
    sitemap.return_value = [child, "https://docs.example.com/unrelated", ROOT + "other"]
    response = await server_module.map_impl(ROOT, max_urls=4)
    tree = {entry["url"]: entry for entry in response["results"]}

    assert set(tree) == {ROOT, section, sibling, child}
    assert tree[child]["discovered_from"] == section
    assert tree[child]["depth"] == 2
    assert response["meta"]["pages_visited"] == 1
    assert response["meta"]["limit_reached"] is True
    navigation.assert_awaited_once()


async def test_map_fetches_a_bounded_number_of_children_when_sparse(site):
    navigation, _ = site
    sections = [ROOT + f"s{i}/" for i in range(3)]
    child = sections[0] + "install.html"

    def get_links(url, origin, policy):
        links = (
            [{"url": section, "title": section} for section in sections] if url == ROOT
            else [{"url": child, "title": "Install"}] if url == sections[0] else []
        )
        return {"title": "Page", "links": links, "visited": True}

    navigation.side_effect = get_links
    result = await server_module.map.fn(ROOT)
    assert [call.args[0] for call in navigation.await_args_list] == [ROOT, *sections[:2]]
    assert result.structured_content["meta"]["pages_visited"] == 3
    text = result.content[0].text
    assert text.index(sections[0]) < text.index(child) < text.index(sections[1])


async def test_map_filters_scope_and_deduplicates_tracking_links(site):
    navigation, sitemap = site
    page = ROOT + "api/installation"
    navigation.return_value["links"] = [
        {"url": page, "title": "Install"},
        {"url": ROOT + "tutorials", "title": "Tutorial"},
        {"url": "https://external.example/guide/api", "title": "External"},
    ]
    sitemap.return_value = [page + "?utm_source=test", ROOT + "manual"]
    result = await server_module.map_impl(ROOT, include_patterns=[ROOT + "api/*"])
    assert [entry["url"] for entry in result["results"]] == [ROOT, page]


async def test_map_retains_sitemap_if_navigation_is_unavailable(site):
    navigation, sitemap = site
    navigation.side_effect = RuntimeError("Origin unavailable")
    sitemap.return_value = [ROOT + "install"]
    result = await server_module.map_impl(ROOT)
    assert [entry["url"] for entry in result["results"]] == [ROOT, ROOT + "install"]
    assert result["meta"]["warnings"][0]["source"] == "navigation"
    assert result["meta"]["pages_visited"] == 0


def _page(url, *, title, depth, parent=None):
    return {"url": url, "title": title, "metadata": {"depth": depth, "parent_url": parent}}


@pytest.mark.asyncio
async def test_deep_crawl_traverses_client_side_without_server_strategy():
    root = _page("https://docs.example.com", title="Root", depth=0)
    root["links"] = {"internal": [
        {"href": "/guide", "text": "Guide"},
        {"href": "https://other.example.net/out", "text": "Outside"},
    ]}
    guide = _page(
        "https://docs.example.com/guide",
        title="Guide",
        depth=1,
        parent="https://docs.example.com",
    )
    crawl_post = AsyncMock(side_effect=[
        {"results": [root]},
        {"results": [guide]},
    ])

    with patch("web_search_mcp.crawling.operations._crawl_post", crawl_post):
        pages = await server_module._deep_crawl(
            ["https://docs.example.com"],
            max_depth=2,
            max_pages=5,
            same_domain_only=True,
        )

    assert [page["url"] for page in pages] == [
        "https://docs.example.com",
        "https://docs.example.com/guide",
    ]
    assert pages[1]["metadata"]["depth"] == 1
    assert pages[1]["metadata"]["parent_url"] == "https://docs.example.com"
    assert all(
        call.kwargs["crawler_config"] == server_module._MAP_CRAWL_CONFIG
        for call in crawl_post.await_args_list
    )


@pytest.mark.asyncio
async def test_deep_crawl_keeps_docs_rs_within_requested_crate_tree():
    root = _page("https://docs.rs/tokio/latest/tokio/", title="Tokio", depth=0)
    root["links"] = {"internal": [
        {"href": "/tokio/1.53.1/tokio/runtime/", "text": "Runtime"},
        {"href": "/mio/latest/mio/", "text": "Mio"},
        {"href": "/parking_lot/latest/parking_lot/", "text": "Parking Lot"},
    ]}
    runtime = _page(
        "https://docs.rs/tokio/1.53.1/tokio/runtime/",
        title="Runtime",
        depth=1,
        parent=root["url"],
    )
    crawl_post = AsyncMock(side_effect=[
        {"results": [root]},
        {"results": [runtime]},
    ])

    with patch("web_search_mcp.crawling.operations._crawl_post", crawl_post):
        pages = await server_module._deep_crawl(
            [root["url"]],
            max_depth=2,
            max_pages=10,
            same_domain_only=True,
        )

    assert [page["url"] for page in pages] == [root["url"], runtime["url"]]
