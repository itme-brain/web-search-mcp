from pathlib import Path

import yaml


def compose_config():
    return yaml.safe_load(Path("docker-compose.yml").read_text())


def test_default_mcp_services_start_without_searxng_or_model_sidecars():
    config = compose_config()
    assert config["name"] == "trawlr"
    services = config["services"]
    assert set(services) == {"trawlr", "searxng", "yacy", "crawl4ai", "valkey"}
    assert services["searxng"]["profiles"] == ["searxng"]
    assert services["yacy"]["profiles"] == ["yacy"]
    assert "ports" not in services["yacy"]
    assert config["x-mcp-environment"]["SEARCH_MODE"] == "${SEARCH_MODE:-federated}"
    assert set(services["trawlr"]["depends_on"]) == {"crawl4ai", "valkey"}



def test_mcp_port_binds_loopback_by_default():
    ports = compose_config()["services"]["trawlr"]["ports"]
    assert ports == ["${MCP_BIND_ADDRESS:-127.0.0.1}:${MCP_HOST_PORT:-8002}:8000"]

