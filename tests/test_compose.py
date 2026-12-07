from pathlib import Path

import yaml


def compose_config():
    return yaml.safe_load(Path("docker-compose.yml").read_text())


def test_default_mcp_services_start_without_searxng_or_model_sidecars():
    config = compose_config()
    assert config["name"] == "trawlr"
    services = config["services"]
    assert set(services) == {"trawlr", "searxng", "crawl4ai", "valkey"}
    assert services["searxng"]["profiles"] == ["searxng"]
    assert config["x-mcp-environment"]["SEARCH_MODE"] == "${SEARCH_MODE:-federated}"
    assert set(services["trawlr"]["depends_on"]) == {"crawl4ai", "valkey"}

