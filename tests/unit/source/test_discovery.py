"""Unit tests of the It10 source discovery (plan §5.1, §5.2): the pure listing parser, the
subtitle and edition helpers, and :func:`discover` against mocked and saved listings.

Every byte below is invented except the two saved directory-index fixtures, which hold file names
and sizes only (never DICOM standard text).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Final

import httpx
import pytest
import respx

from dicom_docs_mcp.constants import PARTS
from dicom_docs_mcp.source.discovery import (
    SOURCE_CATALOG,
    SOURCE_LISTING,
    discover,
    edition_key,
    parse_listing,
    parse_subtitle,
    release_notes_names,
)
from dicom_docs_mcp.source.errors import EditionError

FIXTURE_DIR: Final = Path(__file__).resolve().parents[2] / "fixtures" / "source"
BASE_URL: Final = "https://source.test/docbook"
LISTING_URL: Final = f"{BASE_URL}/"
PART01_URL: Final = f"{BASE_URL}/part01/part01.xml"
RELEASE_NOTES_URL: Final = f"{BASE_URL}/releasenotes/"
EXPECTED_PART_FOLDERS: Final = frozenset(spec.folder for spec in PARTS if spec.number is not None)
PART01_XML: Final = """<?xml version="1.0" encoding="UTF-8"?>
<book xmlns="http://docbook.org/ns/docbook" version="5.0">
  <info>
    <title>DICOM PS3.1 2026e - Introduction and Overview</title>
    <subtitle>DICOM PS3.1 2026e - Introduction and Overview</subtitle>
  </info>
  <chapter><info><title>Scope</title></info><para> invented. </para></chapter>
</book>
"""


def _listing(folders: tuple[str, ...], *, releasenotes: bool = True) -> str:
    """Return a synthetic Apache-style directory index linking the given part folders."""
    links = "".join(f'<A HREF="{BASE_URL}/{folder}/">{folder}</A><br>\n' for folder in folders)
    rn = f'<A HREF="{BASE_URL}/releasenotes/">releasenotes</A><br>\n' if releasenotes else ""
    parent = f'<A HREF="{BASE_URL}/../">[To Parent Directory]</A><br><br>\n'
    return f"<html><body><pre>{parent}{links}{rn}</pre></body></html>"


def _rn_listing(name: str = "releasenotes_2026e.xml", size: int = 22861) -> str:
    """Return a synthetic listing of the ``releasenotes/`` directory."""
    entry = f'<A HREF="{BASE_URL}/releasenotes/{name}">{name}</A>'
    return f"<html><body><pre>11/21/2026  2:56 PM        {size} {entry}<br></pre></body></html>"


def _part01_subtitle(subtitle: str) -> str:
    """Return a ``part01.xml`` whose ``<subtitle>`` is ``subtitle``."""
    return PART01_XML.replace("DICOM PS3.1 2026e - Introduction and Overview", subtitle)


def _mock_listing(respx_mock: respx.MockRouter, text: str | None) -> respx.Route:
    """Mock the directory-listing GET; ``None`` answers 404 (listing unavailable)."""
    if text is None:
        return respx_mock.get(LISTING_URL).mock(return_value=httpx.Response(404))
    return respx_mock.get(LISTING_URL).mock(return_value=httpx.Response(200, text=text))


def _mock_part01(
    respx_mock: respx.MockRouter, *, status: int = 200, text: str = PART01_XML
) -> respx.Route:
    """Mock the ``part01.xml`` GET (ranged and full alike)."""
    return respx_mock.get(PART01_URL).mock(return_value=httpx.Response(status, text=text))


def _mock_release_notes(respx_mock: respx.MockRouter, text: str | None) -> respx.Route:
    """Mock the ``releasenotes/`` listing GET; ``None`` answers 404."""
    if text is None:
        return respx_mock.get(RELEASE_NOTES_URL).mock(return_value=httpx.Response(404))
    return respx_mock.get(RELEASE_NOTES_URL).mock(return_value=httpx.Response(200, text=text))


# --------------------------------------------------------------------------- pure parsers


def test_parse_listing_real_fixture() -> None:
    """The saved 2026e directory index lists the 20 published part folders and the release notes."""
    text = (FIXTURE_DIR / "listing_2026e.html").read_text(encoding="utf-8")
    parsed = parse_listing(text)
    assert set(parsed.part_folders) == EXPECTED_PART_FOLDERS
    assert len(parsed.part_folders) == 20
    assert parsed.release_notes_dir is True


def test_parse_listing_synthetic() -> None:
    """A synthetic listing yields its part folders in order and flags the release-notes dir."""
    parsed = parse_listing(_listing(("part01", "part06", "part22")))
    assert parsed.part_folders == ("part01", "part06", "part22")
    assert parsed.release_notes_dir is True


def test_parse_listing_ignores_parent_and_unknown_links() -> None:
    """The parent-directory link and a non-part folder are not reported as parts."""
    text = (
        "<html><body><pre>"
        '<A HREF="/parent/">[To Parent Directory]</A><br><br>'
        '<A HREF="/docbook/part03/">part03</A><br>'
        '<A HREF="/docbook/images/">images</A><br>'
        "</pre></body></html>"
    )
    parsed = parse_listing(text)
    assert parsed.part_folders == ("part03",)
    assert parsed.release_notes_dir is False


def test_parse_listing_without_release_notes_dir() -> None:
    """A listing without a ``releasenotes/`` link reports ``release_notes_dir`` false."""
    parsed = parse_listing(_listing(("part01",), releasenotes=False))
    assert parsed.release_notes_dir is False


def test_release_notes_names_real_fixture() -> None:
    """The saved ``releasenotes/`` listing names exactly ``releasenotes_2026e.xml``."""
    text = (FIXTURE_DIR / "listing_releasenotes_2026e.html").read_text(encoding="utf-8")
    assert release_notes_names(text) == ("releasenotes_2026e.xml",)


def test_release_notes_names_dedup_and_sort() -> None:
    """Absolute and bare links collapse, deduplicate and sort by edition."""
    text = (
        '<a href="/a/releasenotes_2025d.xml">r</a>'
        '<a href="releasenotes_2026e.xml">r</a>'
        '<a href="/a/releasenotes_2025d.xml">r</a>'
    )
    assert release_notes_names(text) == ("releasenotes_2025d.xml", "releasenotes_2026e.xml")


@pytest.mark.parametrize(
    ("subtitle", "expected"),
    [
        ("DICOM PS3.6 2026e - Data Dictionary", ("6", "2026e", "Data Dictionary")),
        (
            "DICOM PS3.1 2025d - Introduction and Overview",
            ("1", "2025d", "Introduction and Overview"),
        ),
    ],
)
def test_parse_subtitle_valid(subtitle: str, expected: tuple[str, str, str]) -> None:
    """A well-formed subtitle parses into part number, edition and title."""
    assert parse_subtitle(subtitle) == expected


@pytest.mark.parametrize(
    "subtitle",
    ["", "not a subtitle", "DICOM 2026e - Title", "DICOM PS3. 2026e - Title"],
)
def test_parse_subtitle_invalid(subtitle: str) -> None:
    """Text that does not match the expected shape parses to ``None``."""
    assert parse_subtitle(subtitle) is None


def test_edition_key_orders_newest_last() -> None:
    """``edition_key`` sorts release-notes names so the newest edition is last."""
    names = ["releasenotes_2025d.xml", "releasenotes_2026e.xml", "releasenotes_2024e.xml"]
    assert max(names, key=edition_key) == "releasenotes_2026e.xml"
    assert edition_key("no-edition-here") == (0, "")


# --------------------------------------------------------------------------- discover


def test_discover_from_listing_and_part01(respx_mock: respx.MockRouter) -> None:
    """A reachable listing and part01 subtitle give the edition, release-notes file and files."""
    _mock_listing(respx_mock, _listing(tuple(EXPECTED_PART_FOLDERS)))
    _mock_part01(respx_mock)
    _mock_release_notes(respx_mock, _rn_listing())
    info = discover(BASE_URL, httpx.Client())
    assert info.edition == "2026e"
    assert info.source == SOURCE_LISTING
    assert info.release_notes_file == "releasenotes_2026e.xml"
    assert len(info.files) == len(PARTS)
    by_part = {remote.part: remote for remote in info.files}
    assert by_part["PS3.06"].rel_path == "part06/part06.xml"
    assert by_part["PS3.06"].url == f"{BASE_URL}/part06/part06.xml"
    assert by_part["RN"].rel_path == "releasenotes/releasenotes_2026e.xml"
    assert by_part["RN"].name == "releasenotes_2026e"


def test_discover_listing_unavailable_uses_catalog(respx_mock: respx.MockRouter) -> None:
    """When the listing is unavailable the files come from the static catalog, with an edition."""
    _mock_listing(respx_mock, None)
    _mock_part01(respx_mock)
    info = discover(BASE_URL, httpx.Client())
    assert info.source == SOURCE_CATALOG
    assert info.edition == "2026e"
    assert len(info.files) == len(PARTS)


def test_discover_range_refused_falls_back_to_full_get(respx_mock: respx.MockRouter) -> None:
    """A server that refuses the range (416) is retried with a full GET carrying the subtitle."""
    _mock_listing(respx_mock, _listing(tuple(EXPECTED_PART_FOLDERS)))

    def side(request: httpx.Request) -> httpx.Response:
        if request.headers.get("range"):
            return httpx.Response(416)
        return httpx.Response(200, text=PART01_XML)

    respx_mock.get(PART01_URL).mock(side_effect=side)
    _mock_release_notes(respx_mock, _rn_listing())
    info = discover(BASE_URL, httpx.Client())
    assert info.edition == "2026e"


def test_discover_part01_unusable_raises(respx_mock: respx.MockRouter) -> None:
    """Without a usable part01 subtitle the edition is undeterminable (``EditionError``)."""
    _mock_listing(respx_mock, _listing(tuple(EXPECTED_PART_FOLDERS)))
    _mock_part01(respx_mock, text="<book><info><title>x</title></info></book>")
    with pytest.raises(EditionError):
        discover(BASE_URL, httpx.Client())


def test_discover_listing_and_part01_unavailable_raises(respx_mock: respx.MockRouter) -> None:
    """With neither a listing nor a part01 subtitle the edition check raises ``EditionError``."""
    _mock_listing(respx_mock, None)
    _mock_part01(respx_mock, status=404, text="")
    with pytest.raises(EditionError):
        discover(BASE_URL, httpx.Client())


def test_discover_release_notes_newest_when_edition_matches_none(
    respx_mock: respx.MockRouter,
) -> None:
    """When no release-notes file matches the subtitle edition, the newest one is taken."""
    _mock_listing(respx_mock, _listing(tuple(EXPECTED_PART_FOLDERS)))
    _mock_part01(respx_mock, text=_part01_subtitle("DICOM PS3.1 2027x - Introduction and Overview"))
    two_editions = (
        "<html><body><pre>"
        f'<A HREF="{BASE_URL}/releasenotes/releasenotes_2025d.xml">releasenotes_2025d.xml</A><br>'
        f'<A HREF="{BASE_URL}/releasenotes/releasenotes_2026e.xml">releasenotes_2026e.xml</A>'
        "</pre></body></html>"
    )
    _mock_release_notes(respx_mock, two_editions)
    info = discover(BASE_URL, httpx.Client())
    assert info.edition == "2027x"
    assert info.release_notes_file == "releasenotes_2026e.xml"


def test_discover_release_notes_listing_unavailable_derives_name(
    respx_mock: respx.MockRouter,
) -> None:
    """Without the ``releasenotes/`` listing the file name is derived from the edition."""
    _mock_listing(respx_mock, _listing(tuple(EXPECTED_PART_FOLDERS)))
    _mock_part01(respx_mock)
    _mock_release_notes(respx_mock, None)
    info = discover(BASE_URL, httpx.Client())
    assert info.release_notes_file == "releasenotes_2026e.xml"


def test_discover_mixed_editions_warns(
    respx_mock: respx.MockRouter, caplog: pytest.LogCaptureFixture
) -> None:
    """A release-notes edition that differs from the part01 edition is logged as a warning."""
    _mock_listing(respx_mock, _listing(tuple(EXPECTED_PART_FOLDERS)))
    _mock_part01(respx_mock, text=_part01_subtitle("DICOM PS3.1 2026e - Introduction and Overview"))
    _mock_release_notes(respx_mock, _rn_listing("releasenotes_2025d.xml"))
    with caplog.at_level(logging.WARNING, logger="dicom_docs_mcp.source.discovery"):
        info = discover(BASE_URL, httpx.Client())
    assert info.release_notes_file == "releasenotes_2025d.xml"
    assert any("mixed editions" in record.message for record in caplog.records)


def test_discover_sends_identity_encoding(respx_mock: respx.MockRouter) -> None:
    """Source requests ask for identity encoding so the real Content-Length is visible (C5)."""
    captured: list[dict[str, str]] = []

    def side(request: httpx.Request) -> httpx.Response:
        captured.append({key.lower(): value for key, value in request.headers.items()})
        return httpx.Response(200, text=_listing(tuple(EXPECTED_PART_FOLDERS)))

    respx_mock.get(LISTING_URL).mock(side_effect=side)
    _mock_part01(respx_mock)
    _mock_release_notes(respx_mock, _rn_listing())
    discover(BASE_URL, httpx.Client())
    assert captured, "the listing was not requested"
    assert all(entry.get("accept-encoding") == "identity" for entry in captured)
    assert all(entry.get("cache-control") == "no-cache" for entry in captured)
