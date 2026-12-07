from unittest.mock import AsyncMock

import pytest

from tests.conftest import server_module
from trawlr.discovery import sites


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
