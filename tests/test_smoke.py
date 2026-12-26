"""Smoke tests of the skeleton: constants, package imports, CLI stub and SQLite FTS5."""

from __future__ import annotations

import os
import sqlite3
import subprocess
import sys
import tomllib
from contextlib import closing
from dataclasses import FrozenInstanceError
from pathlib import Path
from typing import Any, cast

import pytest
import typer
from typer.testing import CliRunner

from dicom_docs_mcp import cli, constants
from dicom_docs_mcp.constants import PartSpec

EXPECTED_PART_NUMBERS = (1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 12, 14, 15, 16, 17, 18, 19, 20, 21, 22)
PROJECT_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def runner() -> CliRunner:
    return CliRunner()


def _run_entry_point(*args: str) -> subprocess.CompletedProcess[str]:
    """Run cli.main() in a fresh interpreter so stdout and stderr are real OS pipes."""
    code = "from dicom_docs_mcp.cli import main; main()"
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    return subprocess.run(
        [sys.executable, "-c", code, *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
        timeout=60,
        check=False,
    )


def test_part_catalog_lists_twenty_numbered_parts_plus_release_notes() -> None:
    numbered = [part for part in constants.PARTS if part.number is not None]
    assert [part.number for part in numbered] == list(EXPECTED_PART_NUMBERS)
    assert [part.id for part in constants.PARTS if part.number is None] == ["RN"]
    assert len(constants.PARTS) == 21


def test_part_catalog_skips_undefined_part_numbers() -> None:
    ids = {part.id for part in constants.PARTS}
    assert "PS3.09" not in ids
    assert "PS3.13" not in ids


def test_part_catalog_has_unique_ids_and_folders() -> None:
    ids = [part.id for part in constants.PARTS]
    folders = [part.folder for part in constants.PARTS]
    assert len(set(ids)) == len(ids)
    assert len(set(folders)) == len(folders)


def test_numbered_parts_follow_the_naming_scheme() -> None:
    for part in constants.PARTS:
        assert part.title
        if part.number is None:
            continue
        assert part.id == f"PS3.{part.number:02d}"
        assert part.folder == f"part{part.number:02d}"


def test_part_lookup_by_id() -> None:
    assert constants.PART_BY_ID["PS3.06"] == PartSpec(
        id="PS3.06", folder="part06", title="Data Dictionary", number=6
    )
    release_notes = constants.PART_BY_ID["RN"]
    assert release_notes.folder == "releasenotes"
    assert release_notes.number is None
    assert set(constants.PART_BY_ID) == {part.id for part in constants.PARTS}


def test_catalog_is_read_only() -> None:
    assert isinstance(constants.PARTS, tuple)
    with pytest.raises(TypeError):
        cast("dict[str, PartSpec]", constants.PART_BY_ID)["XX"] = constants.PART_BY_ID["PS3.06"]
    with pytest.raises(FrozenInstanceError):
        cast("Any", constants.PART_BY_ID["PS3.06"]).id = "PS3.99"


def test_versions_and_default_urls() -> None:
    assert constants.EXTRACTOR_VERSION == "1"
    assert constants.SCHEMA_VERSION == 1
    assert constants.DEFAULT_SOURCE_BASE_URL == (
        "https://dicom.nema.org/medical/dicom/current/source/docbook"
    )
    assert (
        constants.DEFAULT_HTML_BASE_URL
        == "https://dicom.nema.org/medical/dicom/current/output/html"
    )


def test_package_imports() -> None:
    assert isinstance(cli.app, typer.Typer)
    assert callable(cli.main)


def test_package_version_comes_from_git_tags() -> None:
    """The version is resolved from git tags by hatch-vcs; the runtime reads dist metadata."""
    with (PROJECT_ROOT / "pyproject.toml").open("rb") as handle:
        pyproject = tomllib.load(handle)
    assert pyproject["project"]["dynamic"] == ["version"]
    assert pyproject["tool"]["hatch"]["version"]["source"] == "vcs"
    assert pyproject["tool"]["hatch"]["build"]["hooks"]["vcs"]["version-file"] == (
        "src/dicom_docs_mcp/_version.py"
    )


def test_cli_help_prints_usage_and_exits_zero(runner: CliRunner) -> None:
    result = runner.invoke(cli.app, ["--help"])
    assert result.exit_code == 0
    assert "Usage:" in result.stdout
    assert result.stderr == ""


def test_cli_without_command_prints_usage_to_stderr_and_exits_2(runner: CliRunner) -> None:
    result = runner.invoke(cli.app, [])
    assert result.exit_code == 2
    assert "Usage:" in result.stderr
    assert result.stdout == ""


def test_cli_entry_point_help_goes_to_stdout() -> None:
    proc = _run_entry_point("--help")
    assert proc.returncode == 0, proc.stderr
    assert "Usage:" in proc.stdout
    assert proc.stderr == ""


def test_cli_entry_point_without_command_goes_to_stderr() -> None:
    proc = _run_entry_point()
    assert proc.returncode == 2, proc.stdout
    assert proc.stdout == ""
    assert "Usage:" in proc.stderr


def test_sqlite_supports_fts5() -> None:
    with closing(sqlite3.connect(":memory:")) as conn:
        conn.execute("CREATE VIRTUAL TABLE t USING fts5(x)")
        conn.executemany("INSERT INTO t(x) VALUES (?)", [("Patient's Name",), ("Modality",)])
        rows = conn.execute("SELECT x FROM t WHERE t MATCH 'patient'").fetchall()
    assert rows == [("Patient's Name",)]


@pytest.mark.network
def test_source_host_answers_a_head_request() -> None:
    """Marked ``network``: skipped unless DICOM_DOCS_TEST_NETWORK=1 (gate in conftest.py)."""
    import httpx

    url = f"{constants.DEFAULT_SOURCE_BASE_URL}/part01/part01.xml"
    response = httpx.head(url, timeout=30.0)
    response.raise_for_status()
    assert response.status_code == 200
