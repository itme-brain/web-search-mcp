from pathlib import Path
from unittest.mock import AsyncMock

import yaml
from dotenv import dotenv_values

from trawlr import server


def compose_config():
    return yaml.safe_load(Path("docker-compose.yml").read_text())


def test_default_mcp_services_include_internal_searxng():
    config = compose_config()
    assert config["name"] == "trawlr"
    services = config["services"]
    assert set(services) == {"trawlr", "searxng", "crawl4ai", "valkey"}
    assert "profiles" not in services["searxng"]
    assert "ports" not in services["searxng"]
    assert "./searxng/config/trawlr.yml:/etc/searxng/settings.yml:ro" in services["searxng"]["volumes"]
    assert set(services["trawlr"]["depends_on"]) == {"crawl4ai", "valkey", "searxng"}



def test_mcp_port_binds_loopback_by_default():
    ports = compose_config()["services"]["trawlr"]["ports"]
    assert ports == ["${MCP_BIND_ADDRESS:-127.0.0.1}:${MCP_HOST_PORT:-8002}:8000"]


def test_env_sample_inherits_compose_defaults():
    sample = dotenv_values("env.sample", interpolate=False)
    assert not {name for name, value in sample.items() if value}


async def test_readiness_checks_the_internal_search_backend(monkeypatch):
    probe = AsyncMock(side_effect=lambda url: {"status": "error" if url.endswith("/healthz") else "ok"})
    monkeypatch.setattr(server, "_probe_dependency", probe)
    monkeypatch.setattr(server.cache, "ping", AsyncMock(return_value=True))

    assert (await server.ready(None)).status_code == 503
    assert {call.args[0] for call in probe.await_args_list} == {
        f"{server.CRAWL4AI_URL}/health", f"{server.SEARXNG_URL}/healthz",
    }

