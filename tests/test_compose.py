from pathlib import Path

import yaml


def compose_config():
    return yaml.safe_load(Path("docker-compose.yml").read_text())


def test_default_mcp_services_start_without_searxng_or_model_sidecars():
    config = compose_config()
    assert config["name"] == "trawlr"
    services = config["services"]
    assert set(services) == {"trawlr", "trawlr-canary", "searxng", "crawl4ai", "valkey"}
    assert services["searxng"]["profiles"] == ["searxng"]
    assert config["x-mcp-environment"]["SEARCH_MODE"] == "${SEARCH_MODE:-federated}"
    for name in ("trawlr", "trawlr-canary"):
        assert set(services[name]["depends_on"]) == {"crawl4ai", "valkey"}


def test_canary_has_separate_port_and_valkey_databases():
    service = compose_config()["services"]["trawlr-canary"]
    assert service["profiles"] == ["canary"]
    assert service["ports"] == ["${MCP_CANARY_HOST_PORT:-18002}:8000"]
    assert service["environment"]["VALKEY_URL"] == "redis://valkey:6379/2"
