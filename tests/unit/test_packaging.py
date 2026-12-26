"""Tests of the PyPI packaging metadata: version, tag globs, PEP 639 metadata (plan It20)."""

from __future__ import annotations

import re
import tomllib
from pathlib import Path
from typing import Any, Final

import pytest
import yaml
from packaging.version import Version

import dicom_docs_mcp

PROJECT_ROOT: Final = Path(__file__).resolve().parents[2]
PYPROJECT: Final = PROJECT_ROOT / "pyproject.toml"
LICENSE: Final = PROJECT_ROOT / "LICENSE"
RELEASE_WORKFLOW: Final = PROJECT_ROOT / ".github" / "workflows" / "release.yml"
REPOSITORY_URL: Final = "https://github.com/Sinitca-Aleksandr/dicom-docs-mcp"
UNKNOWN_VERSION: Final = "0.0.0+unknown"


def _pyproject() -> dict[str, Any]:
    """Return the parsed ``pyproject.toml``."""
    with PYPROJECT.open("rb") as handle:
        return tomllib.load(handle)


def _release_tag_globs() -> tuple[str, ...]:
    """Return the ``on.push.tags`` globs of ``.github/workflows/release.yml`` (plan D7)."""
    with RELEASE_WORKFLOW.open(encoding="utf-8") as handle:
        document = yaml.load(handle, Loader=yaml.BaseLoader)
    assert document["on"]["push"]["tags"]
    return tuple(document["on"]["push"]["tags"])


def _glob_to_regex(pattern: str) -> str:
    """Translate the workflow glob subset: literals, ``[...]`` classes, ``+`` repetition.

    A ``.`` is a literal dot, not a regex wildcard, and the result must match the whole tag.
    """
    regex = ""
    index = 0
    while index < len(pattern):
        if pattern[index] == "[":
            end = pattern.index("]", index) + 1
            regex += pattern[index:end]
            index = end
        else:
            regex += re.escape(pattern[index])
            index += 1
        if index < len(pattern) and pattern[index] == "+":
            regex += "+"
            index += 1
    return regex


def test_version_is_the_installed_metadata_version_and_normalized() -> None:
    """The runtime version comes from the dist metadata (hatch-vcs derived), never the fallback.

    Development builds carry setuptools-scm dev suffixes (`0.1.0rc2.dev1+g<sha>`); every form must
    already be PEP 440 normalized.
    """
    assert dicom_docs_mcp.__version__ != UNKNOWN_VERSION
    assert str(Version(dicom_docs_mcp.__version__)) == dicom_docs_mcp.__version__


@pytest.mark.parametrize(
    ("glob", "tag"),
    [
        ("v[0-9]+.[0-9]+.[0-9]+", "v0.1.0"),
        ("v[0-9]+.[0-9]+.[0-9]+rc[0-9]+", "v0.1.0rc1"),
        ("v[0-9]+.[0-9]+.[0-9]+[ab][0-9]+", "v0.1.0a1"),
        ("v[0-9]+.[0-9]+.[0-9]+[ab][0-9]+", "v0.1.0b2"),
    ],
)
def test_glob_translation_full_matches_its_own_release_form(glob: str, tag: str) -> None:
    assert re.fullmatch(_glob_to_regex(glob), tag)


@pytest.mark.parametrize("tag", ["v0.1.0", "v0.1.0rc1", "v0.1.0a1", "v0.1.0b2"])
def test_release_tags_fire_the_workflow(tag: str) -> None:
    """The tag globs of release.yml full-match every release form, so a pushed tag fires it."""
    assert any(re.fullmatch(_glob_to_regex(glob), tag) for glob in _release_tag_globs())


def test_project_metadata_is_pypi_ready() -> None:
    project = _pyproject()["project"]
    assert project["authors"] == [{"name": "Sinitca Aleksandr", "email": "siniza.s.94@gmail.com"}]
    assert project["license"] == "AGPL-3.0-or-later"
    assert project["license-files"] == ["LICENSE"]
    assert project["classifiers"]
    assert not any(classifier.startswith("License ::") for classifier in project["classifiers"])


def test_the_project_urls_all_point_at_the_repository() -> None:
    urls = _pyproject()["project"]["urls"]
    assert set(urls) == {"Homepage", "Repository", "Issues", "Changelog"}
    assert all(url.startswith(REPOSITORY_URL) for url in urls.values())


def test_the_license_expression_agrees_with_the_license_file() -> None:
    """PEP 639 keeps the SPDX expression and the file in sync: a relicense must touch both."""
    license_expression = _pyproject()["project"]["license"]
    first_line = LICENSE.read_text(encoding="utf-8").splitlines()[0]
    assert license_expression == "AGPL-3.0-or-later"
    assert "GNU AFFERO GENERAL PUBLIC LICENSE" in first_line


def test_the_sdist_excludes_downloaded_data() -> None:
    """The data rule of AGENTS.md holds independent of ``.gitignore`` (S2 of the release plan)."""
    excludes = _pyproject()["tool"]["hatch"]["build"]["targets"]["sdist"]["exclude"]
    assert excludes == ["/.cache", "/dicom_standart"]
