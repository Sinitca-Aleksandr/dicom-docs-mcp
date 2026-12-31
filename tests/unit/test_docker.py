"""Tests of the Docker delivery: the baked container config and the Compose example.

Only real behavior is asserted (the config loader, the parsed Compose document); the sources
themselves are deliberately not compared against hard-coded strings.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Final

import yaml

from dicom_docs_mcp.config import load_config

PROJECT_ROOT: Final = Path(__file__).resolve().parents[2]
DOCKER_CONFIG: Final = PROJECT_ROOT / "docker" / "dicom-docs-mcp.toml"
COMPOSE_EXAMPLE: Final = PROJECT_ROOT / "compose.yaml"
IMAGE: Final = "amsinitca/dicom-docs-mcp"
EXAMPLE_TAG: Final = "latest"


def _compose() -> dict[str, Any]:
    """Parse the Compose example with ``BaseLoader``: every scalar stays a string."""
    document = yaml.load(COMPOSE_EXAMPLE.read_text(encoding="utf-8"), Loader=yaml.BaseLoader)
    assert isinstance(document, dict), "compose.yaml is not a mapping"
    return document


def test_container_config_loads_and_points_at_the_data_volume(tmp_path: Path) -> None:
    """The baked config points every data path at /data and listens on all interfaces."""
    config = load_config(path=DOCKER_CONFIG, env={}, cwd=tmp_path)
    anchor = config.base_dir.anchor
    assert config.xml_dir == Path(f"{anchor}data/dicom_standart")
    assert config.cache_dir == Path(f"{anchor}data/.cache")
    assert config.model_cache_dir == Path(f"{anchor}data/.cache/models")
    assert config.settings.server.host == "0.0.0.0"
    assert config.settings.server.transport == "stdio"


def test_compose_example_serves_http_on_the_data_volume() -> None:
    """The example deployment runs the published image over HTTP on the named /data volume."""
    service = _compose()["services"]["dicom-docs-mcp"]
    assert service["image"] == f"{IMAGE}:{EXAMPLE_TAG}"
    assert service["command"] == ["serve", "--transport", "http"]
    assert service["volumes"] == ["dicom-docs-mcp:/data"]
    assert service["ports"] == ["127.0.0.1:8765:8765"]
    healthcheck = service["healthcheck"]
    assert healthcheck["start_period"] == "20m"
    assert any("/health" in item for item in healthcheck["test"])
    assert _compose()["volumes"] == {"dicom-docs-mcp": ""}
