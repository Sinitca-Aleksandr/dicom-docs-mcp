"""Tests of the Docker image: pinned base images, entrypoint, build context and container config."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Final

import yaml

from dicom_docs_mcp.config import load_config

PROJECT_ROOT: Final = Path(__file__).resolve().parents[2]
DOCKERFILE: Final = PROJECT_ROOT / "Dockerfile"
DOCKERIGNORE: Final = PROJECT_ROOT / ".dockerignore"
DOCKER_CONFIG: Final = PROJECT_ROOT / "docker" / "dicom-docs-mcp.toml"
DOCKER_WORKFLOW: Final = PROJECT_ROOT / ".github" / "workflows" / "docker.yml"
COMPOSE_EXAMPLE: Final = PROJECT_ROOT / "compose.yaml"
README: Final = PROJECT_ROOT / "README.md"
IMAGE: Final = "amsinitca/dicom-docs-mcp"
EXAMPLE_TAG: Final = "latest"
BASE_IMAGE: Final = "python:3.12-slim-trixie"
IMAGE_DIGEST: Final = re.compile(r"@sha256:[0-9a-f]{64}$")


def _dockerfile() -> str:
    """Return the text of the ``Dockerfile``."""
    return DOCKERFILE.read_text(encoding="utf-8")


def _compose() -> dict[str, Any]:
    """Parse the Compose example with ``BaseLoader``: every scalar stays a string."""
    document = yaml.load(COMPOSE_EXAMPLE.read_text(encoding="utf-8"), Loader=yaml.BaseLoader)
    assert isinstance(document, dict), "compose.yaml is not a mapping"
    return document


def test_dockerfile_pins_every_image_by_digest() -> None:
    """Base and uv images are pinned by digest; both stages start from the same base reference."""
    text = _dockerfile()
    assert ":latest" not in text
    froms = re.findall(r"^FROM (\S+)(?: AS (\S+))?$", text, re.MULTILINE)
    assert len(froms) == 2
    references = [reference for reference, _ in froms]
    assert references[0] == references[1], "the runtime stage must use the same base as the builder"
    assert all(reference.startswith(BASE_IMAGE) for reference in references)
    stages = {alias for _, alias in froms if alias}
    copies = [
        reference
        for reference in re.findall(r"^COPY --from=(\S+)", text, re.MULTILINE)
        if reference not in stages
    ]
    for reference in references + copies:
        assert IMAGE_DIGEST.search(reference), f"{reference} is not pinned by digest"


def test_dockerfile_entrypoint_and_default_command() -> None:
    """The container runs the CLI, serves over stdio by default, and never runs as root."""
    text = _dockerfile()
    assert 'ENTRYPOINT ["dicom-docs-mcp"]' in text
    assert 'CMD ["serve"]' in text
    assert "EXPOSE 8765" in text
    users = re.findall(r"^USER (\S+)$", text, re.MULTILINE)
    assert users and "root" not in users


def test_dockerignore_excludes_downloaded_data_and_local_config() -> None:
    """The data rule of AGENTS.md: downloaded sources, derived data and local config stay out."""
    patterns = [
        line.strip()
        for line in DOCKERIGNORE.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.startswith("#")
    ]
    for pattern in (".cache", "dicom_standart", "docs", "dicom-docs-mcp.toml", ".venv"):
        assert pattern in patterns, f"{pattern} is not excluded"
    assert ".git" in patterns, "the package comes from PyPI; git history is not needed"


def test_dockerfile_installs_the_published_package_from_pypi() -> None:
    """The image packages the released wheel: no source build, no git, version pinned by ARG."""
    text = _dockerfile()
    assert "ARG DICOM_DOCS_MCP_VERSION" in text
    assert "ARG DICOM_DOCS_MCP_VERSION=" not in text, "the ARG must not carry a default version"
    assert "--build-arg DICOM_DOCS_MCP_VERSION=<version>" in text, (
        "a build without the build-arg must fail with a pointed message"
    )
    assert 'uv pip install "dicom-docs-mcp==${DICOM_DOCS_MCP_VERSION}"' in text
    assert "--no-deps" not in text, (
        "the wheel's declared dependencies must be installed and checked, not assumed from the lock"
    )
    assert '= "${DICOM_DOCS_MCP_VERSION}"' in text, "the installed version must equal the ARG"
    assert "for attempt in 1 2 3 4 5 6" in text, "a fresh PyPI release lags behind the CDN"
    assert "sleep 20" in text
    assert "COPY . ." not in text
    assert "apt-get install -y --no-install-recommends git" not in text


def test_container_config_loads_and_points_at_the_data_volume(tmp_path: Path) -> None:
    """The baked config points every data path at /data and listens on all interfaces."""
    config = load_config(path=DOCKER_CONFIG, env={}, cwd=tmp_path)
    anchor = config.base_dir.anchor
    assert config.xml_dir == Path(f"{anchor}data/dicom_standart")
    assert config.cache_dir == Path(f"{anchor}data/.cache")
    assert config.model_cache_dir == Path(f"{anchor}data/.cache/models")
    assert config.settings.server.host == "0.0.0.0"
    assert config.settings.server.transport == "stdio"
    assert "DICOM_DOCS_MCP_CONFIG=/app/dicom-docs-mcp.toml" in _dockerfile()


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


def test_readme_points_at_the_compose_example() -> None:
    assert "compose.yaml" in README.read_text(encoding="utf-8")


def test_readme_and_workflow_agree_on_the_image_name() -> None:
    assert IMAGE in DOCKER_WORKFLOW.read_text(encoding="utf-8")
    assert IMAGE in README.read_text(encoding="utf-8")
