from pathlib import Path

import yaml


def test_searxng_inherits_engines_and_enables_json():
    settings_path = Path(__file__).parents[1] / "searxng/config/trawlr.yml"
    settings = yaml.safe_load(settings_path.read_text())

    assert settings["use_default_settings"] is True
    assert "engines" not in settings
    assert "json" in settings["search"]["formats"]
