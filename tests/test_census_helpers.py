"""Unit tests of the pure helpers of ``tools/census.py``: no network, no files from ``.cache``."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CENSUS_PATH = PROJECT_ROOT / "tools" / "census.py"


@pytest.fixture(scope="module")
def census() -> Any:
    """Load the census script as a module (it is a script, not part of the package).

    The module is registered in ``sys.modules`` before execution because its dataclasses
    resolve their string annotations through ``sys.modules``.
    """
    spec = importlib.util.spec_from_file_location("dicom_docs_mcp_census", CENSUS_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_parse_subtitle(census: Any) -> None:
    assert census.parse_subtitle("DICOM PS3.6 2026e - Data Dictionary") == (
        "6",
        "2026e",
        "Data Dictionary",
    )
    assert census.parse_subtitle(
        "  DICOM PS3.10 2024c - Media Storage and File Format for Media Interchange \n"
    ) == ("10", "2024c", "Media Storage and File Format for Media Interchange")
    assert census.parse_subtitle("Release Notes") is None
    assert census.parse_subtitle("DICOM PS3.6 2026e Data Dictionary") is None


def test_edition_key_orders_by_year_then_letter(census: Any) -> None:
    assert census.edition_key("releasenotes_2026e.xml") == (2026, "e")
    assert census.edition_key("releasenotes_2026e") == (2026, "e")
    assert census.edition_key("readme.txt") == (0, "")
    names = ["releasenotes_2025b", "releasenotes_2026a", "releasenotes_2026e", "releasenotes_1999d"]
    assert max(names, key=census.edition_key) == "releasenotes_2026e"


def test_release_notes_names_accepts_relative_and_absolute_links(census: Any) -> None:
    listing = (
        '<A HREF="/medical/dicom/current/source/docbook/releasenotes/releasenotes_2026e.xml">'
        "releasenotes_2026e.xml</A> "
        '<a href="releasenotes_2025d.xml">releasenotes_2025d.xml</a> '
        '<a href="../old/releasenotes_2024c.xml">old</a> '
        '<a href="notreleasenotes_2026e.xml">other</a> '
        '<a href="part01/part01.xml">part01</a>'
    )
    assert census.release_notes_names(listing) == [
        "releasenotes_2024c",
        "releasenotes_2025d",
        "releasenotes_2026e",
    ]


def test_clip_marks_a_cut_with_an_ellipsis(census: Any) -> None:
    assert census.clip("short", 10) == "short"
    assert census.clip("0123456789", 10) == "0123456789"
    assert census.clip("0123456789A", 10) == "0123456..."
    assert census.clip("  abcdefghijkl  ", 10) == "  abcde..."
    assert len(census.clip("a" * 500, census.CAPTION_MAX)) == census.CAPTION_MAX


def test_format_header_caps_every_cell(census: Any) -> None:
    header = [["Tag", "Name"], ["x" * 100, ""]]
    assert census.format_header(header) == "Tag | Name  ||  " + "x" * 100 + " | (empty)"
    expected = "Tag | Name  ||  " + "x" * 77 + "... | (empty)"
    assert census.format_header(header, census.CELL_MAX) == expected
    assert census.format_header([]) == "(no header row)"


def test_display_path_is_relative_to_the_project_root(census: Any) -> None:
    root = census.PROJECT_ROOT
    assert census.display_path(root / ".cache" / "models") == ".cache/models"
    assert census.display_path(".venv/Scripts/python.exe") == ".venv/Scripts/python.exe"
    assert census.display_path(root) == "."
