"""Unit tests of ``dicom_docs_mcp.docbook.extract`` and ``dicom_docs_mcp.docbook.anchors``.

The ``mini_*.xml`` fixtures under ``tests/fixtures/docbook`` are synthetic DocBook 5 files
modelled on the markup facts of plan §2.1; every document written inline follows the same
model. All text in them is invented, except the captions, section titles and part titles the
plan itself quotes as examples and the tag numbers, keywords and header labels of the standard.
"""

from __future__ import annotations

import ctypes
import dataclasses
import gc
import logging
import os
import re
import sys
import threading
import time
from collections import Counter
from collections.abc import Generator
from pathlib import Path
from typing import Final

import lxml.etree as etree
import pytest

import dicom_docs_mcp.docbook as package
import dicom_docs_mcp.docbook.extract as extract
import dicom_docs_mcp.docbook.records as records_module
from dicom_docs_mcp.docbook.anchors import (
    Anchor,
    AnchorLinkResolver,
    AnchorRegistry,
    canonical_part,
    collect_anchors,
    part_link,
)
from dicom_docs_mcp.docbook.extract import extract_part
from dicom_docs_mcp.docbook.links import LinkResolver
from dicom_docs_mcp.docbook.reader import Block, SectionContent
from dicom_docs_mcp.docbook.records import (
    TABLE_POINTER,
    AnchorRecord,
    DataElementRecord,
    PartRecord,
    PlaceholderElementRecord,
    Record,
    SectionRecord,
    TableRecord,
    WarningRecord,
)
from dicom_docs_mcp.docbook.render import render_blocks
from dicom_docs_mcp.docbook.xmlutil import make_parser

FIXTURES: Final = Path(__file__).resolve().parents[2] / "fixtures" / "docbook"
REGISTRY: Final = FIXTURES / "mini_registry.xml"
MODULE: Final = FIXTURES / "mini_module.xml"
FRONT: Final = FIXTURES / "mini_frontmatter.xml"
NOTES: Final = FIXTURES / "release_notes" / "mini_release_notes.xml"
CALS: Final = FIXTURES / "cals_table.xml"
NS: Final = "http://docbook.org/ns/docbook"
BASE: Final = "https://example.invalid/output/html"
P: Final = "para_00000000-0000-4000-8000-000000000"
POINTER: Final = "structured table, see lookup tools"
REGISTRY_HEAD: Final[tuple[str, ...]] = ("Tag", "Name", "Keyword", "VR", "VM", "")
XML_ID_PATTERN: Final = re.compile(r'xml:id="([^"]*)"')
DIRECTORY_ERROR: Final = PermissionError if sys.platform == "win32" else IsADirectoryError
LOGGER: Final = "dicom_docs_mcp.docbook.extract"


def _of[R: Record](records: list[Record], kind: type[R]) -> list[R]:
    """Return the records of exactly the type ``kind``."""
    return [record for record in records if type(record) is kind]


def _extract(path: Path, part: str, *, base: str = BASE) -> list[Record]:
    """Run pass 1 and pass 2 over ``path`` as ``part`` and return every record."""
    registry = AnchorRegistry()
    collect_anchors(path, part, registry)
    return list(extract_part(path, part, AnchorLinkResolver(registry, part, base)))


def _sections(records: list[Record]) -> list[SectionRecord]:
    return _of(records, SectionRecord)


def _tables(records: list[Record]) -> list[TableRecord]:
    return _of(records, TableRecord)


def _warnings(records: list[Record]) -> list[WarningRecord]:
    return _of(records, WarningRecord)


def _elements(records: list[Record]) -> list[DataElementRecord]:
    return _of(records, DataElementRecord)


def _anchors(records: list[Record]) -> list[AnchorRecord]:
    return _of(records, AnchorRecord)


def _section(records: list[Record], section_id: str) -> SectionRecord:
    """Return the one section record with ``section_id``."""
    matches = [record for record in _sections(records) if record.section_id == section_id]
    assert len(matches) == 1, section_id
    return matches[0]


SUBTITLE: Final = "DICOM PS3.99 2026z - Synthetic"


def _document(body: str, attributes: str = ' label="PS3.99" xml:id="PS3.99"') -> str:
    """Return a small DocBook document around ``body``.

    A body without its own ``<subtitle>`` gets a well-formed part header, so that only the tests
    about the header see a header warning.
    """
    head = '<?xml version="1.0" encoding="UTF-8"?>\n'
    subtitle = "" if "<subtitle>" in body else f"<subtitle>{SUBTITLE}</subtitle>"
    return f'{head}<book xmlns="{NS}"{attributes}>{subtitle}{body}</book>\n'


def _stream(
    tmp_path: Path,
    body: str,
    part: str = "PS3.06",
    attributes: str = ' label="PS3.99" xml:id="PS3.99"',
) -> list[Record]:
    """Write ``body`` to a temporary part and extract it."""
    return _extract(_write(tmp_path, body, attributes), part)


def _write(tmp_path: Path, body: str, attributes: str = ' label="PS3.99" xml:id="PS3.99"') -> Path:
    """Write ``body`` to a temporary part file and return its path."""
    path = tmp_path / "part.xml"
    path.write_text(_document(body, attributes), encoding="utf-8")
    return path


def _head(*cells: str) -> str:
    """Return a header row whose cells hold one paragraph each (an empty cell has none)."""
    body = "".join(f"<th><para>{cell}</para></th>" if cell else "<th/>" for cell in cells)
    return f"<thead><tr>{body}</tr></thead>"


def _row(*cells: str, span: int = 0) -> str:
    """Return a ``tr`` whose cells hold one paragraph each (an empty cell has none)."""
    first = f'<td rowspan="{span}">' if span else "<td>"
    parts = []
    for index, text in enumerate(cells):
        cell = first if index == 0 else "<td>"
        parts.append(f"{cell}<para>{text}</para></td>" if text else "<td/>")
    return "<tr>" + "".join(parts) + "</tr>"


def _registry_table(rows: str, xml_id: str = "table_6-1", head: str = "") -> str:
    """Return a registry-shaped table (chapter label 6 is added by :func:`_chapter`)."""
    return (
        f'<table xml:id="{xml_id}" label="6-1"><caption>Invented Registry</caption>'
        f"{head or _head(*REGISTRY_HEAD)}<tbody>{rows}</tbody></table>"
    )


def _chapter(
    inner: str, xml_id: str = "chapter_6", label: str = "6", title: str = "Invented"
) -> str:
    """Return a chapter with a title around ``inner``."""
    return f'<chapter xml:id="{xml_id}" label="{label}"><title>{title}</title>{inner}</chapter>'


def _got(registry: AnchorRegistry, part: str, xml_id: str) -> Anchor:
    """Return the anchor ``xml_id`` of ``part``; the test fails when the registry lacks it."""
    anchor = registry.get(part, xml_id)
    assert anchor is not None, (part, xml_id)
    return anchor


def _two_parts() -> AnchorRegistry:
    """Return a registry with anchors in three parts, ``chapter_1`` in two of them."""
    registry = AnchorRegistry()
    for part, xml_id, kind, label, title, section_id in [
        ("PS3.03", "sect_A.3", "section", "A.3", "Invented IOD", "sect_A.3"),
        ("PS3.03", "sect_front", "section", "", "Invented Foreword", "sect_front"),
        ("PS3.03", "note_1", "note", "", "", "sect_A.3"),
        ("PS3.03", "chapter_1", "chapter", "1", "Invented Chapter", "chapter_1"),
        ("PS3.03", "table_C.7-10", "table", "C.7-10", "Image Plane Module Attributes", "sect_x"),
        ("PS3.04", "sect_B", "section", "B", "Invented Service Class", "sect_B"),
        ("PS3.06", "table_6-1", "table", "6-1", "Invented Registry", "chapter_6"),
        ("PS3.06", "chapter_1", "chapter", "1", "Invented Data Dictionary", "chapter_1"),
    ]:
        registry.add(Anchor(part, xml_id, kind, label, title, section_id))
    return registry


# --- records ----------------------------------------------------------------------------------


def test_records_are_frozen_slotted_values() -> None:
    records: list[Record] = [
        PartRecord("PS3.06", "2026e", "Data Dictionary", "PS3.6"),
        AnchorRecord("PS3.06", "chapter_6", "chapter", "6", "T", "chapter_6"),
        SectionRecord(
            "PS3.06", "chapter_6", "chapter", "6", "T", "PS3.6 › 6 T", "", 0, 1, "", True
        ),
        TableRecord("PS3.06", "table_6-1", "chapter_6", "6-1", "C", "registry", ("Tag",), (), ""),
        DataElementRecord(
            1, 0, 1, "(0000,0001)", "N", "K", "US", "1", "data", False, "PS3.06", "c", "t"
        ),
        WarningRecord("PS3.06", "chapter_6", "invented problem"),
    ]
    for record in records:
        assert dataclasses.is_dataclass(record)
        assert not hasattr(record, "__dict__")
        with pytest.raises(dataclasses.FrozenInstanceError):
            record.part = "x"  # type: ignore[misc]
        assert record == record
        assert hash(record) == hash(record)
    plain = SectionRecord("PS3.06", "s", "section", "", "", "", "", 0, 1, "", True)
    assert plain.role == ""
    assert TABLE_POINTER == POINTER


def test_the_package_re_exports_the_extractor_modules() -> None:
    assert package.extract_part is extract_part
    assert package.AnchorRegistry is AnchorRegistry
    assert package.AnchorLinkResolver is AnchorLinkResolver
    assert package.Anchor is Anchor
    assert package.collect_anchors is collect_anchors
    assert package.canonical_part is canonical_part
    assert package.part_link is part_link
    for name in (
        "PartRecord",
        "AnchorRecord",
        "SectionRecord",
        "TableRecord",
        "DataElementRecord",
        "WarningRecord",
        "Record",
        "TABLE_POINTER",
    ):
        assert getattr(package, name) is getattr(records_module, name)
    for name in (
        "classify_table",
        "first_header_row",
        "parse_part_header",
        "parse_subtitle",
        "table_pointer",
        "is_front_matter",
        "embed_prose_of",
        "is_retired_row",
        "registry_name",
        "breadcrumb_of",
        "PartHeader",
        "TableRole",
        "REGISTRY_NAMES",
        "TABLE_ROLES",
        "extract_part",
        "collect_anchors",
        "Anchor",
        "AnchorRegistry",
        "AnchorLinkResolver",
        "canonical_part",
        "part_link",
    ):
        assert name in package.__all__, name
        assert hasattr(package, name), name
    assert package.__all__.count("Record") == 1


# --- the registry fixture ---------------------------------------------------------------------


def test_registry_fixture_part_record_comes_first() -> None:
    records = _extract(REGISTRY, "PS3.06")
    assert records[0] == PartRecord("PS3.06", "2026z", "Data Dictionary", "PS3.99")
    assert {record.part for record in records} == {"PS3.06"}
    assert Counter(type(record).__name__ for record in records) == {
        "PartRecord": 1,
        "AnchorRecord": 12,
        "SectionRecord": 2,
        "TableRecord": 2,
        "DataElementRecord": 8,
        "PlaceholderElementRecord": 1,
    }


def test_registry_fixture_record_sequence() -> None:
    records = _extract(REGISTRY, "PS3.06")
    assert [type(record).__name__ for record in records] == [
        "PartRecord",
        *["AnchorRecord"] * 9,
        "SectionRecord",
        "TableRecord",
        *["DataElementRecord"] * 6,
        "PlaceholderElementRecord",
        *["AnchorRecord"] * 2,
        "SectionRecord",
        "TableRecord",
        *["DataElementRecord"] * 2,
        "AnchorRecord",
    ]


def test_registry_fixture_anchors_come_with_their_section() -> None:
    records = _extract(REGISTRY, "PS3.06")
    anchors = _anchors(records)
    expected = XML_ID_PATTERN.findall(REGISTRY.read_text(encoding="utf-8"))
    # the book opens the file, but its anchor is reported after everything inside it
    assert [anchor.xml_id for anchor in anchors] == expected[1:] + expected[:1]
    assert expected[0] == "PS3.99"
    assert len(anchors) == 12
    assert anchors[0] == AnchorRecord(
        "PS3.06", "chapter_6", "chapter", "6", "Invented Data Element Registry", "chapter_6"
    )
    assert anchors[2] == AnchorRecord(
        "PS3.06", "table_6-1", "table", "6-1", "Registry of Invented Data Elements", "chapter_6"
    )
    assert anchors[3] == AnchorRecord("PS3.06", P + "101", "para", "", "", "chapter_6")
    assert anchors[-1] == AnchorRecord("PS3.06", "PS3.99", "book", "PS3.99", "PS3.99", "PS3.99")
    assert all(anchor.section_id == "chapter_6" for anchor in anchors[:9])
    assert [anchor.section_id for anchor in anchors[10:12]] == ["chapter_7", "PS3.99"]


def test_registry_fixture_sections() -> None:
    records = _extract(REGISTRY, "PS3.06")
    assert _sections(records) == [
        SectionRecord(
            "PS3.06",
            "chapter_6",
            "chapter",
            "6",
            "Invented Data Element Registry",
            "PS3.6 › 6 Invented Data Element Registry",
            "",
            0,
            1,
            "An invented paragraph before the registry table.\n\n"
            "[Table 6-1 — Registry of Invented Data Elements: structured table, see lookup tools]"
            "\n\nAn invented paragraph after the registry table.",
            True,
        ),
        SectionRecord(
            "PS3.06",
            "chapter_7",
            "chapter",
            "7",
            "Invented File Meta Information Registry",
            "PS3.6 › 7 Invented File Meta Information Registry",
            "",
            0,
            2,
            "[Table 7-1 — Registry of Invented File Meta Elements: structured table, see lookup "
            "tools]",
            True,
        ),
    ]
    assert not any(record.kind == "book" for record in _sections(records))


def test_registry_fixture_tables() -> None:
    records = _extract(REGISTRY, "PS3.06")
    tables = _tables(records)
    assert [(t.table_id, t.section_id, t.label, t.caption, t.role) for t in tables] == [
        ("table_6-1", "chapter_6", "6-1", "Registry of Invented Data Elements", "registry"),
        ("table_7-1", "chapter_7", "7-1", "Registry of Invented File Meta Elements", "registry"),
    ]
    table = tables[0]
    assert table.part == "PS3.06"
    assert table.header == REGISTRY_HEAD
    assert len(table.rows) == 8
    assert table.rows[0] == REGISTRY_HEAD
    assert table.rows[1] == (
        "(0010,0010)",
        "Invented Patient Name",
        "InventedPatientName",
        "PN",
        "1",
        "",
    )
    assert table.rows[2] == (
        "(0010,0020)",
        "Invented Retired Name",
        "InventedRetiredName",
        "LO",
        "1",
        "RET",
    )
    assert table.rows[3] == (
        "(0010,0030)",
        "Invented Italic Name",
        "InventedItalicName",
        "US",
        "1",
        "",
    )
    assert table.rows[4] == (
        "(0010,0040)",
        "Invented Dated Name",
        "InventedDatedName",
        "CS",
        "1",
        "RET (2004)",
    )
    assert table.rows[5][5] == "InventedNote"
    # a row in role-less emphasis: the cells keep the text as printed, upper-case tag included
    assert table.rows[6] == (
        "(7FE0,0010)",
        "Invented Roleless Name",
        "InventedRolelessName",
        "OB",
        "1",
        "",
    )
    assert table.rows[7] == (
        "(0010,xx10)",
        "Invented Range Name",
        "InventedRangeName",
        "LO",
        "1",
        "RET",
    )
    lines = table.markdown.split("\n")
    assert lines[0] == "| Tag | Name | Keyword | VR | VM |  |"
    assert lines[1] == "| --- | --- | --- | --- | --- | --- |"
    assert len(lines) == 9
    assert lines[2] == "| (0010,0010) | Invented Patient Name | InventedPatientName | PN | 1 |  |"
    # a retired row keeps its italics in the Markdown
    assert (
        lines[3]
        == "| (0010,0020) | *Invented Retired Name* | *InventedRetiredName* | *LO* | *1* | *RET* |"
    )
    assert (
        lines[4]
        == "| *(0010,0030)* | *Invented Italic Name* | *InventedItalicName* | *US* | *1* |  |"
    )
    dated = "| (0010,0040) | Invented Dated Name | InventedDatedName | CS | 1 | RET (2004) |"
    assert lines[5] == dated
    assert lines[6] == (
        "| (0010,0050) | Invented Anchored Name | InventedAnchoredName | IS | 1 | InventedNote |"
    )
    assert (
        lines[7]
        == "| *(7FE0,0010)* | *Invented Roleless Name* | *InventedRolelessName* | *OB* | *1* |  |"
    )
    assert lines[8] == "| (0010,xx10) | Invented Range Name | InventedRangeName | LO | 1 | RET |"
    assert _tables(records)[1].header == REGISTRY_HEAD


def test_registry_fixture_data_elements() -> None:
    records = _extract(REGISTRY, "PS3.06")
    elements = _elements(records)
    assert [(e.tag_str, e.tag_int, e.group_n, e.element_n) for e in elements] == [
        ("(0010,0010)", 1048592, 0x0010, 0x0010),
        ("(0010,0020)", 1048608, 0x0010, 0x0020),
        ("(0010,0030)", 1048624, 0x0010, 0x0030),
        ("(0010,0040)", 1048640, 0x0010, 0x0040),
        ("(0010,0050)", 1048656, 0x0010, 0x0050),
        # printed ``(7FE0,0010)`` in the registry: the record carries the canonical lower case
        ("(7fe0,0010)", 0x7FE00010, 0x7FE0, 0x0010),
        ("(0002,0000)", 131072, 0x0002, 0x0000),
        ("(0002,0001)", 131073, 0x0002, 0x0001),
    ]
    assert [(e.name, e.keyword, e.vr, e.vm) for e in elements] == [
        ("Invented Patient Name", "InventedPatientName", "PN", "1"),
        ("Invented Retired Name", "InventedRetiredName", "LO", "1"),
        ("Invented Italic Name", "InventedItalicName", "US", "1"),
        ("Invented Dated Name", "InventedDatedName", "CS", "1"),
        ("Invented Anchored Name", "InventedAnchoredName", "IS", "1"),
        ("Invented Roleless Name", "InventedRolelessName", "OB", "1"),
        ("Invented File Meta Group Length", "InventedFileMetaGroupLength", "UL", "1"),
        ("Invented Obsolete File Meta", "InventedObsoleteFileMeta", "OB", "1"),
    ]
    assert [(e.registry, e.retired, e.section_id, e.anchor_id) for e in elements] == [
        ("data", False, "chapter_6", "table_6-1"),
        ("data", True, "chapter_6", "table_6-1"),
        ("data", True, "chapter_6", "table_6-1"),
        ("data", True, "chapter_6", "table_6-1"),
        ("data", False, "chapter_6", P + "101"),
        # retired by italics alone: role-less emphasis, no flag in the sixth column
        ("data", True, "chapter_6", "table_6-1"),
        ("file_meta", False, "chapter_7", "table_7-1"),
        ("file_meta", True, "chapter_7", "table_7-1"),
    ]
    assert all(e.part == "PS3.06" for e in elements)
    assert elements[0] == DataElementRecord(
        1048592,
        0x0010,
        0x0010,
        "(0010,0010)",
        "Invented Patient Name",
        "InventedPatientName",
        "PN",
        "1",
        "data",
        False,
        "PS3.06",
        "chapter_6",
        "table_6-1",
    )
    assert elements[4] == DataElementRecord(
        1048656,
        0x0010,
        0x0050,
        "(0010,0050)",
        "Invented Anchored Name",
        "InventedAnchoredName",
        "IS",
        "1",
        "data",
        False,
        "PS3.06",
        "chapter_6",
        P + "101",
    )
    assert elements[5] == DataElementRecord(
        0x7FE00010,
        0x7FE0,
        0x0010,
        "(7fe0,0010)",
        "Invented Roleless Name",
        "InventedRolelessName",
        "OB",
        "1",
        "data",
        True,
        "PS3.06",
        "chapter_6",
        "table_6-1",
    )


def test_registry_fixture_placeholder_row_becomes_a_record_without_a_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.WARNING, logger=LOGGER)
    records = _extract(REGISTRY, "PS3.06")
    assert _warnings(records) == []
    placeholders = _of(records, PlaceholderElementRecord)
    assert len(placeholders) == 1
    assert placeholders[0] == PlaceholderElementRecord(
        "PS3.06",
        "chapter_6",
        "table_6-1",
        "(0010,xx10)",
        "Invented Range Name",
        "InventedRangeName",
        "LO",
        "1",
        "data",
    )
    logged = [record for record in caplog.records if record.name == LOGGER]
    assert logged == []


def test_registry_fixture_part_notation_is_canonicalized() -> None:
    records = list(extract_part(REGISTRY, "6"))
    assert records[0] == PartRecord("PS3.06", "2026z", "Data Dictionary", "PS3.99")
    assert len(_elements(records)) == 8
    assert _tables(records)[0].role == "registry"
    unknown = list(extract_part(REGISTRY, "PS3.99"))
    assert unknown[0] == PartRecord("PS3.99", "2026z", "Data Dictionary", "PS3.99")
    assert _elements(unknown) == []
    assert _tables(unknown)[0].role == "attribute"


def test_registry_fixture_without_a_resolver() -> None:
    records = list(extract_part(REGISTRY, "PS3.06"))
    assert len(_elements(records)) == 8
    assert len(_warnings(records)) == 0
    assert _section(records, "chapter_6").text_md.endswith("after the registry table.")


# --- the module fixture -----------------------------------------------------------------------


def test_module_fixture_section_tree() -> None:
    records = _extract(MODULE, "PS3.03")
    assert [
        (s.section_id, s.kind, s.label, s.title, s.parent_id, s.depth, s.ord)
        for s in _sections(records)
    ] == [
        ("sect_C.7.6.2.1", "section", "C.7.6.2.1", "Invented Pixel Spacing", "sect_C.7.6.2", 4, 5),
        (
            "sect_C.7.6.2.2",
            "section",
            "C.7.6.2.2",
            "Invented Slice Thickness",
            "sect_C.7.6.2",
            4,
            6,
        ),
        ("sect_C.7.6.2", "section", "C.7.6.2", "Image Plane Module", "sect_C.7.6", 3, 4),
        ("sect_C.7.6.3", "section", "C.7.6.3", "Invented Later Module", "sect_C.7.6", 3, 7),
        ("sect_C.7.6", "section", "C.7.6", "Invented Image Modules", "sect_C.7", 2, 3),
        ("sect_C.7", "section", "C.7", "Invented Functional Macros", "chapter_C", 1, 2),
        ("chapter_C", "chapter", "C", "Invented Module Definitions", "", 0, 1),
    ]
    # sections come children first; ``ord`` restores the document order
    assert [s.ord for s in _sections(records)] == [5, 6, 4, 7, 3, 2, 1]
    assert sorted(s.ord for s in _sections(records)) == list(range(1, 8))
    assert all(s.embed_prose and s.part == "PS3.03" for s in _sections(records))
    # the section that holds the "Image Plane Module Attributes" table is a module section
    assert {s.section_id: s.role for s in _sections(records)} == {
        "sect_C.7.6.2.1": "",
        "sect_C.7.6.2.2": "",
        "sect_C.7.6.2": "module",
        "sect_C.7.6.3": "",
        "sect_C.7.6": "",
        "sect_C.7": "",
        "chapter_C": "",
    }
    assert records[0] == PartRecord("PS3.03", "2026z", "Information Object Definitions", "PS3.99")
    assert len(_anchors(records)) == 20


def test_module_fixture_breadcrumbs() -> None:
    crumbs = {s.section_id: s.breadcrumb for s in _sections(_extract(MODULE, "PS3.03"))}
    assert crumbs["sect_C.7.6.2"] == "PS3.3 › C › C.7 › C.7.6 › C.7.6.2 Image Plane Module"
    assert crumbs["sect_C.7.6.2.1"] == (
        "PS3.3 › C › C.7 › C.7.6 › C.7.6.2 › C.7.6.2.1 Invented Pixel Spacing"
    )
    assert crumbs["chapter_C"] == "PS3.3 › C Invented Module Definitions"
    assert crumbs["sect_C.7"] == "PS3.3 › C › C.7 Invented Functional Macros"


def test_module_fixture_module_text_holds_pointers_and_generic_tables() -> None:
    records = _extract(MODULE, "PS3.03")
    assert _section(records, "sect_C.7.6.2").text_md == (
        "An invented introduction that cites Table C.7-10.\n\n"
        "[Table C.7-10 — Image Plane Module Attributes: structured table, see lookup tools]\n\n"
        "> **Note:** An invented note that carries a table.\n"
        ">\n"
        "> **Table C.7-11: Invented Note Table**\n"
        ">\n"
        "> | Invented Column | Invented Value |\n"
        "> | --- | --- |\n"
        "> | alpha | beta |\n"
        "\n"
        "**Table C.7-12: Invented Outer Table**\n\n"
        "| Invented Outer Column |\n"
        "| --- |\n"
        "| Outer cell text before the nested table.<br>\\| inner a \\| inner b \\|"
        "<br>\\| --- \\| --- \\| |"
    )
    text = _section(records, "sect_C.7.6.2").text_md
    assert "Invented Pixel Spacing" not in text
    assert "An invented description of the spacing." not in text


def test_module_fixture_references_are_resolved_in_both_directions() -> None:
    records = _extract(MODULE, "PS3.03")
    assert _section(records, "sect_C.7.6.2.1").text_md == (
        "An invented definition of the attribute.\n\n"
        "**Enumerated Values:**\n\n"
        "**`Y`** — An invented value of the enumeration."
    )
    assert _section(records, "sect_C.7.6.2.2").text_md == "Another invented definition."
    # a reference to a section that comes later in the document
    assert _section(records, "sect_C.7").text_md == (
        "See Section C.7.6.3 Invented Later Module for a later section and Chapter C for the "
        "chapter.\n\n"
        "**Table C.7-1: Invented Macro Usage**\n\n"
        "| IE | Module | Usage |\n"
        "| --- | --- | --- |\n"
        "| Invented Image | Invented Frame | M |"
    )
    assert _section(records, "sect_C.7.6").text_md == (
        "The Section C.7.6.2 “Image Plane Module” comes first.\n\n"
        "| Invented key | Invented value |\n"
        "| --- | --- |"
    )
    assert _section(records, "chapter_C").text_md == (
        "An invented introduction to the modules of this synthetic part."
    )
    assert not any("[ref " in s.text_md for s in _sections(records))


def test_module_fixture_tables() -> None:
    records = _extract(MODULE, "PS3.03")
    tables = _tables(records)
    assert [(t.table_id, t.section_id, t.label, t.caption, t.role) for t in tables] == [
        ("table_C.7-10", "sect_C.7.6.2", "C.7-10", "Image Plane Module Attributes", "attribute"),
        ("table_C.7-11", "sect_C.7.6.2", "C.7-11", "Invented Note Table", "generic"),
        ("table_C.7-12", "sect_C.7.6.2", "C.7-12", "Invented Outer Table", "generic"),
        ("auto_1", "sect_C.7.6.2", "", "", "generic"),
        ("auto_2", "sect_C.7.6", "", "", "generic"),
        ("table_C.7-1", "sect_C.7", "C.7-1", "Invented Macro Usage", "generic"),
    ]
    attribute = tables[0]
    assert attribute.part == "PS3.03"
    assert attribute.header == ("Attribute Name", "Tag", "Type", "Attribute Description")
    assert attribute.rows == (
        attribute.header,
        ("Invented Pixel Spacing", "(0028,0030)", "1", "An invented description of the spacing."),
    )
    assert attribute.markdown == (
        "| Attribute Name | Tag | Type | Attribute Description |\n"
        "| --- | --- | --- | --- |\n"
        "| Invented Pixel Spacing | (0028,0030) | 1 | An invented description of the spacing. |"
    )
    assert tables[2].rows == (
        ("Invented Outer Column",),
        ("Outer cell text before the nested table. inner a inner b",),
    )
    assert tables[3].header == ()
    assert tables[3].rows == (("inner a", "inner b"),)
    assert tables[3].markdown == "| inner a | inner b |\n| --- | --- |"
    assert tables[5].header == ("IE", "Module", "Usage")
    assert _elements(records) == []
    assert _warnings(records) == []


def test_module_fixture_without_a_resolver_leaves_references_unresolved() -> None:
    records = list(extract_part(MODULE, "PS3.03"))
    text = _section(records, "sect_C.7").text_md
    assert text.startswith("See [ref sect_C.7.6.3] for a later section and [ref chapter_C] for the")
    assert len(_tables(records)) == 6
    assert _section(records, "sect_C.7.6.2.1").text_md.startswith("An invented definition")


# --- the front-matter fixture -----------------------------------------------------------------


def test_frontmatter_fixture_sections() -> None:
    records = _extract(FRONT, "PS3.02")
    assert [
        (s.section_id, s.kind, s.label, s.title, s.parent_id, s.depth, s.ord, s.embed_prose)
        for s in _sections(records)
    ] == [
        ("chapter_notice", "chapter", "", "Invented Notice", "", 0, 1, False),
        # front matter is inherited: the section inside the foreword is stored only as well
        ("sect_foreword_scope", "section", "", "Invented Scope", "chapter_foreword", 1, 3, False),
        ("chapter_foreword", "chapter", "", "Invented Foreword", "", 0, 2, False),
        ("sect_X_first", "section", "X.1", "Invented Unlabelled Section", "chapter_X", 1, 5, True),
        ("auto_6", "bibliography", "", "Invented References", "chapter_X", 1, 6, False),
        (
            "sect_X_second",
            "section",
            "X.2",
            "Invented Second Unlabelled Section",
            "chapter_X",
            1,
            7,
            True,
        ),
        ("auto_8", "glossary", "", "Invented Glossary", "chapter_X", 1, 8, True),
        ("sect_X.7", "section", "X.7", "Invented Labelled Section", "chapter_X", 1, 9, True),
        ("chapter_X", "chapter", "X", "Invented Labelled Chapter", "", 0, 4, True),
        ("chapter_after", "chapter", "", "Invented Afterword", "", 0, 10, True),
    ]
    assert records[0] == PartRecord("PS3.02", "2026z", "Conformance", "PS3.99")
    # the nested section brought its own anchor and that of its paragraph
    assert len(_anchors(records)) == 17
    assert _tables(records) == []
    assert _warnings(records) == []


def test_frontmatter_fixture_nested_section_of_the_foreword() -> None:
    records = _extract(FRONT, "PS3.02")
    assert _section(records, "sect_foreword_scope") == SectionRecord(
        "PS3.02",
        "sect_foreword_scope",
        "section",
        "",
        "Invented Scope",
        "PS3.2 › Invented Scope",
        "chapter_foreword",
        1,
        3,
        "An invented paragraph of a section nested in the foreword.",
        False,
    )
    # an unlabelled section below an unlabelled chapter takes no fallback number
    assert _section(records, "sect_foreword_scope").label == ""
    # an unlabelled chapter after a labelled one is not front matter, nor is anything inside it
    assert _section(records, "chapter_after").embed_prose is True


def test_front_matter_reaches_every_section_inside_the_chapter(tmp_path: Path) -> None:
    def nested(xml_id: str, inner: str = "") -> str:
        return (
            f'<section xml:id="{xml_id}"><title>Invented Inner</title>'
            f"<para>Invented text of {xml_id}.</para>{inner}</section>"
        )

    body = (
        "<title>T</title>"
        '<chapter status="1" xml:id="chapter_foreword"><title>Invented Foreword</title>'
        '<para xml:id="p1">Invented foreword.</para>'
        # two levels below the unlabelled chapter
        + nested("sect_scope", nested("sect_scope_detail"))
        + "</chapter>"
        '<chapter label="1" status="1" xml:id="chapter_1"><title>Invented Chapter</title></chapter>'
        '<chapter status="1" xml:id="chapter_after"><title>Invented Afterword</title>'
        + nested("sect_after")
        + "</chapter>"
    )
    embed = {s.section_id: s.embed_prose for s in _sections(_stream(tmp_path, body, part="PS3.03"))}
    assert embed == {
        "sect_scope_detail": False,
        "sect_scope": False,
        "chapter_foreword": False,
        "chapter_1": True,
        "sect_after": True,
        "chapter_after": True,
    }


def test_frontmatter_fixture_breadcrumbs_and_fallback_numbers() -> None:
    crumbs = {s.section_id: s.breadcrumb for s in _sections(_extract(FRONT, "PS3.02"))}
    assert crumbs["sect_X_first"] == "PS3.2 › X › X.1 Invented Unlabelled Section"
    assert crumbs["sect_X_second"] == "PS3.2 › X › X.2 Invented Second Unlabelled Section"
    assert crumbs["sect_X.7"] == "PS3.2 › X › X.7 Invented Labelled Section"
    # the containers take no fallback number and do not count for their siblings
    assert crumbs["auto_6"] == "PS3.2 › X › Invented References"
    assert crumbs["auto_8"] == "PS3.2 › X › Invented Glossary"
    assert crumbs["chapter_notice"] == "PS3.2 › Invented Notice"
    assert crumbs["chapter_X"] == "PS3.2 › X Invented Labelled Chapter"


def test_frontmatter_fixture_container_texts() -> None:
    records = _extract(FRONT, "PS3.02")
    assert _section(records, "auto_6").text_md == (
        "An Invented Reference. Invented Publisher\n"
        "Another Invented Reference. Another Invented Publisher"
    )
    assert _section(records, "auto_8").text_md == (
        "**Invented Term** — An invented definition of the invented term."
    )
    assert _section(records, "chapter_notice").text_md == (
        "An invented notice of the synthetic part."
    )


# --- the release-notes fixture ----------------------------------------------------------------


def test_release_notes_fixture() -> None:
    registry = AnchorRegistry()
    assert collect_anchors(NOTES, "RN", registry) == 0
    records = list(extract_part(NOTES, "releasenotes", AnchorLinkResolver(registry, "RN")))
    assert records == [
        PartRecord("RN", "2026e", "Release Notes", ""),
        SectionRecord(
            "RN",
            "auto_3",
            "section",
            "",
            "Invented Detail",
            "RN › Invented Detail",
            "auto_2",
            2,
            3,
            "An invented detail of the first change.",
            True,
        ),
        SectionRecord(
            "RN",
            "auto_2",
            "section",
            "",
            "Invented Change Summary",
            "RN › Invented Change Summary",
            "auto_1",
            1,
            2,
            "An invented summary of the changes of this synthetic edition.\n\n"
            "- An invented change to an invented module.\n"
            "- Another invented change.",
            True,
        ),
        SectionRecord(
            "RN",
            "auto_4",
            "section",
            "",
            "Invented Corrections",
            "RN › Invented Corrections",
            "auto_1",
            1,
            4,
            "An invented correction that supersedes an earlier statement.",
            True,
        ),
        SectionRecord("RN", "auto_1", "chapter", "", "", "RN", "", 0, 1, "", True),
    ]
    assert _anchors(records) == []
    assert len(registry) == 0
    assert registry.parts() == ()


def test_release_notes_chapter_is_not_front_matter(tmp_path: Path) -> None:
    body = (
        "<title>DICOM PS3 2026e</title><subtitle>Release Notes</subtitle>"
        "<chapter><title>Invented Notes Chapter</title><para xml:id='p1'>Invented.</para></chapter>"
    )
    attributes = ' xml:id="notes" version="5.0"'
    records = list(extract_part(_write(tmp_path, body, attributes), "RN"))
    assert records == [
        PartRecord("RN", "2026e", "Release Notes", "notes"),
        # the chapter has no id: the anchor inside it names the chapter's synthetic id
        AnchorRecord("RN", "p1", "para", "", "", "auto_1"),
        SectionRecord(
            "RN",
            "auto_1",
            "chapter",
            "",
            "Invented Notes Chapter",
            "RN › Invented Notes Chapter",
            "",
            0,
            1,
            "Invented.",
            True,
        ),
        AnchorRecord("RN", "notes", "book", "", "DICOM PS3 2026e", "notes"),
    ]


# --- unknown markup -------------------------------------------------------------------------


def test_cals_tables_give_a_warning_and_a_generic_record_each() -> None:
    records = _extract(CALS, "PS3.99")
    cals = "CALS markup is not normalized; the table is stored as plain text"
    assert _warnings(records) == [
        WarningRecord("PS3.99", "chapter_7", "table table_7-1: " + cals),
        WarningRecord("PS3.99", "chapter_7", "table auto_1: " + cals),
        WarningRecord("PS3.99", "chapter_7", "table table_7-2: " + cals),
    ]
    assert _tables(records) == [
        TableRecord(
            "PS3.99",
            "table_7-1",
            "chapter_7",
            "7-1",
            "",
            "generic",
            (),
            (("Synthetic File Meta Elements in the CALS Model Key Value Alpha One Beta Two",),),
            "Synthetic File Meta Elements in the CALS Model Key Value Alpha One Beta Two",
        ),
        TableRecord(
            "PS3.99", "auto_1", "chapter_7", "", "", "generic", (), (("Single",),), "Single"
        ),
        TableRecord(
            "PS3.99",
            "table_7-2",
            "chapter_7",
            "7-2",
            "Mixed Model",
            "generic",
            (),
            (("Mixed Model Key Value",),),
            "Mixed Model Key Value",
        ),
    ]
    assert _elements(records) == []
    text = _section(records, "chapter_7").text_md
    assert text == (
        "Synthetic File Meta Elements in the CALS Model Key Value Alpha One Beta Two\n\n"
        "Single\n\nMixed Model Key Value"
    )


def test_unknown_markup_is_extracted_without_exceptions_or_warnings(tmp_path: Path) -> None:
    body = (
        "<title>Invented Part</title><subtitle>DICOM PS3.99 2026z - Synthetic</subtitle>"
        '<chapter xml:id="c" label="1"><title>Invented Chapter</title>'
        "<weirdcontainer><unknownblock><para xml:id='p1'>Invented text in unknown markup."
        "</para></unknownblock>"
        "<table xml:id='t1'><caption>Invented</caption><tbody><tr>"
        "<td><para><strange>x</strange> and <undefinedelement>y</undefinedelement></para></td>"
        "</tr></tbody></table></weirdcontainer>"
        "<para><xref linkend='nowhere'/><olink targetdoc='PS3.09' targetptr='x'/>"
        "<link linkend='p1'>linked</link><undefinedelement/></para>"
        "<table xml:id='t2'><tbody><tr><td colspan='2'/></tr></tbody></table>"
        "<section xml:id='s1'><title>Sub</title><procedure><step><para xml:id='p2'>step"
        "</para></step></procedure></section>"
        "</chapter>"
    )
    records = _stream(tmp_path, body)
    assert _warnings(records) == []
    assert [(t.table_id, t.role) for t in _tables(records)] == [
        ("t1", "generic"),
        ("t2", "generic"),
    ]
    assert _section(records, "c").text_md == (
        "Invented text in unknown markup.\n\n"
        "**Invented**\n\n"
        "| x and y |\n"
        "| --- |\n\n"
        "[ref nowhere][ref PS3.09#x][linked](" + BASE + "/part06.html#p1)\n\n"
        "|  |  |\n"
        "| --- | --- |"
    )
    assert _section(records, "s1").text_md == "1. step"
    assert [a.xml_id for a in _anchors(records)] == ["s1", "p2", "c", "p1", "t1", "t2", "PS3.99"]
    # the renderer drops a row without text; the record keeps the grid
    assert _tables(records)[1].rows == (("", ""),)


def test_table_directly_under_the_book_has_no_section_record(tmp_path: Path) -> None:
    table = (
        '<table xml:id="t" label="B-1"><caption>Invented</caption><tbody><tr>'
        "<td><para>a</para></td></tr></tbody></table>"
    )
    records = _stream(tmp_path, "<title>T</title>" + table + '<para xml:id="p">x</para>')
    assert _sections(records) == []
    assert [(t.table_id, t.section_id) for t in _tables(records)] == [("t", "PS3.99")]
    # without a chapter in between the reader reports the anchor of the book first
    assert [a.xml_id for a in _anchors(records)] == ["PS3.99", "t", "p"]


def test_anchors_come_with_the_section_that_encloses_them(tmp_path: Path) -> None:
    inner = (
        '<para xml:id="p_before">before</para>'
        '<section xml:id="s1" label="6.1"><title>Inner</title>'
        "<note xml:id='n1'><para xml:id='p_inner'>inner</para></note></section>"
        '<para xml:id="p_after">after</para>'
    )
    records = _stream(tmp_path, "<title>T</title>" + _chapter(inner))
    assert [type(record).__name__ for record in records] == [
        "PartRecord",
        *["AnchorRecord"] * 3,
        "SectionRecord",
        *["AnchorRecord"] * 3,
        "SectionRecord",
        "AnchorRecord",
    ]
    assert [(a.xml_id, a.section_id, a.kind) for a in _anchors(records)] == [
        ("s1", "s1", "section"),
        ("n1", "s1", "note"),
        ("p_inner", "s1", "para"),
        ("chapter_6", "chapter_6", "chapter"),
        ("p_before", "chapter_6", "para"),
        ("p_after", "chapter_6", "para"),
        ("PS3.99", "PS3.99", "book"),
    ]
    assert _anchors(records)[1].title == ""
    assert _anchors(records)[0].label == "6.1"
    assert _section(records, "chapter_6").text_md == "before\n\nafter"


def test_synthetic_ids_and_fallback_numbers(tmp_path: Path) -> None:
    informal = "<informaltable><tbody><tr><td><para>a</para></td></tr></tbody></informaltable>"
    body = (
        "<title>T</title>"
        '<chapter xml:id="cX" label="X"><title>Chapter</title>'
        "<section><title>First unlabelled</title><para>p1</para>"
        "<section><title>Nested unlabelled</title><para>p2</para></section></section>"
        f'<section xml:id="s2"><title>Labelled by id only</title>{informal}</section>'
        f"<section><title>Third unlabelled</title>{informal}</section>"
        "</chapter>"
        "<glossary><title>G</title><glossentry><glossterm>t</glossterm></glossentry></glossary>"
    )
    records = _stream(tmp_path, body, part="PS3.03")
    sections = _sections(records)
    assert [
        (s.section_id, s.label, s.parent_id, s.depth, s.ord, s.breadcrumb) for s in sections
    ] == [
        ("auto_3", "X.1.1", "auto_2", 2, 3, "PS3.3 › X › X.1 › X.1.1 Nested unlabelled"),
        ("auto_2", "X.1", "cX", 1, 2, "PS3.3 › X › X.1 First unlabelled"),
        ("s2", "X.2", "cX", 1, 4, "PS3.3 › X › X.2 Labelled by id only"),
        ("auto_5", "X.3", "cX", 1, 5, "PS3.3 › X › X.3 Third unlabelled"),
        ("cX", "X", "", 0, 1, "PS3.3 › X Chapter"),
        # the chapter ends before its following sibling starts
        ("auto_6", "", "", 0, 6, "PS3.3 › G"),
    ]
    # the id a child names for its parent is the id the parent gets itself
    ids = {s.section_id for s in sections}
    assert all(s.parent_id in ids for s in sections if s.parent_id)
    assert all(
        s.section_id == f"auto_{s.ord}" for s in sections if s.section_id.startswith("auto_")
    )
    assert [(t.table_id, t.section_id) for t in _tables(records)] == [
        ("auto_1", "s2"),
        ("auto_2", "auto_5"),
    ]


def test_deeply_nested_sections_keep_parents_and_depths(tmp_path: Path) -> None:
    depth = 40
    opening = "".join(
        f'<section xml:id="s{n}" label="{".".join(["1"] * (n + 1))}"><title>Level {n}</title>'
        for n in range(depth)
    )
    body = (
        "<title>T</title>"
        + '<chapter xml:id="c" label="1"><title>Chapter</title>'
        + opening
        + "</section>" * depth
        + "</chapter>"
    )
    sections = _sections(_stream(tmp_path, body, part="PS3.03"))
    assert [s.section_id for s in sections] == [f"s{n}" for n in range(depth - 1, -1, -1)] + ["c"]
    assert [s.depth for s in sections] == list(range(depth, 0, -1)) + [0]
    # the book is position 0 and the chapter 1, so the outermost section starts at 2
    assert [s.ord for s in sections] == list(range(depth + 1, 1, -1)) + [1]
    assert [s.parent_id for s in sections] == (
        [f"s{n}" for n in range(depth - 2, -1, -1)] + ["c", ""]
    )
    deepest = sections[0]
    assert deepest.label == ".".join(["1"] * depth)
    assert deepest.breadcrumb.endswith("› " + ".".join(["1"] * depth) + " Level 39")
    assert deepest.breadcrumb.count(" › ") == depth + 1


def test_unlabelled_sections_below_an_unlabelled_parent_stay_unlabelled(tmp_path: Path) -> None:
    body = (
        "<title>T</title>"
        '<chapter xml:id="c"><title>Unlabelled</title>'
        "<section><title>A</title><section><title>B</title></section></section></chapter>"
    )
    assert [
        (s.section_id, s.label, s.breadcrumb) for s in _sections(_stream(tmp_path, body, "PS3.03"))
    ] == [
        ("auto_3", "", "PS3.3 › B"),
        ("auto_2", "", "PS3.3 › A"),
        ("c", "", "PS3.3 › Unlabelled"),
    ]


def test_registry_rows_with_unusual_positions(tmp_path: Path) -> None:
    rows = "".join(
        [
            _row("", "(0008,0001)", "A", "K", "CS", "1", "RET"),
            "<tr>" + "<td/>" * 6 + "</tr>",
            _row("(0008,0003)", "C"),
            _row("(0008,xxxx)", "D", "K", "LO", "1", "RET"),
            _row("(0008,0010)", "E", "K", "LO", "1", "", span=2),
            "<tr>" + "<td/>" * 6 + "</tr>",
            _row("(0009,0010)", "G", "K", "LO", "1"),
        ]
    )
    records = _stream(tmp_path, "<title>T</title>" + _chapter(_registry_table(rows)))
    assert [(e.tag_str, e.name, e.keyword, e.vr, e.vm, e.retired) for e in _elements(records)] == [
        ("(0008,0001)", "A", "K", "CS", "1", True),
        ("(0008,0003)", "C", "", "", "", False),
        ("(0008,0010)", "E", "K", "LO", "1", False),
        ("(0009,0010)", "G", "K", "LO", "1", False),
    ]
    assert all(e.registry == "data" and e.section_id == "chapter_6" for e in _elements(records))
    assert _warnings(records) == []
    placeholders = _of(records, PlaceholderElementRecord)
    assert [
        (p.tag_str, p.name, p.keyword, p.vr, p.vm, p.registry, p.section_id) for p in placeholders
    ] == [("(0008,xxxx)", "D", "K", "LO", "1", "data", "chapter_6")]
    table = _tables(records)[0]
    # the row that starts with an empty cell widens the grid to seven columns
    assert table.header == (*REGISTRY_HEAD, "")
    # the row carried into the next one by a rowspan gives no second data element
    assert table.rows[5] == ("(0008,0010)", "E", "K", "LO", "1", "", "")
    assert table.rows[6] == ("(0008,0010)", "", "", "", "", "", "")


def test_tag_str_is_the_canonical_lower_case_tag_in_every_registry(tmp_path: Path) -> None:
    cells = ("Invented Name", "InventedKeyword", "LO", "1")
    body = "<title>T</title>" + "".join(
        _chapter(
            _registry_table(_row(tag, *cells), xml_id=f"table_{number}-1"),
            xml_id=f"chapter_{number}",
            label=str(number),
        )
        for number, tag in ((6, "(7FE0,0010)"), (7, "(0002,00EE)"), (8, "(0004,00FF)"))
    )
    records = _stream(tmp_path, body)
    assert [
        (e.tag_str, e.tag_int, e.group_n, e.element_n, e.registry, e.section_id)
        for e in _elements(records)
    ] == [
        ("(7fe0,0010)", 0x7FE00010, 0x7FE0, 0x0010, "data", "chapter_6"),
        ("(0002,00ee)", 0x000200EE, 0x0002, 0x00EE, "file_meta", "chapter_7"),
        ("(0004,00ff)", 0x000400FF, 0x0004, 0x00FF, "directory", "chapter_8"),
    ]
    # the table keeps the cells as the registry prints them
    assert [t.rows[1][0] for t in _tables(records)] == ["(7FE0,0010)", "(0002,00EE)", "(0004,00FF)"]
    assert _warnings(records) == []


def test_registry_table_needs_a_header_to_be_a_registry(tmp_path: Path) -> None:
    plain = (
        "<table xml:id='t'><tbody>" + _row("(0008,0001)", "A", "K", "CS", "1") + "</tbody></table>"
    )
    records = _stream(tmp_path, "<title>T</title>" + _chapter(plain))
    assert _elements(records) == []
    assert _tables(records)[0].role == "attribute"
    assert _section(records, "chapter_6").text_md == "[structured table, see lookup tools]"


def test_registry_table_inside_a_section_of_the_chapter(tmp_path: Path) -> None:
    inner = (
        '<section xml:id="s1" label="6.1"><title>Part of the registry</title>'
        + _registry_table(_row("(0008,0001)", "A", "K", "CS", "1"))
        + "</section>"
    )
    records = _stream(tmp_path, "<title>T</title>" + _chapter(inner))
    assert _elements(records) == [
        DataElementRecord(
            0x00080001,
            0x0008,
            0x0001,
            "(0008,0001)",
            "A",
            "K",
            "CS",
            "1",
            "data",
            False,
            "PS3.06",
            "chapter_6",
            "table_6-1",
        )
    ]
    assert _tables(records)[0].section_id == "s1"
    section = _section(records, "s1")
    assert section.text_md == "[Table 6-1 — Invented Registry: structured table, see lookup tools]"
    assert section.breadcrumb == "PS3.6 › 6 › 6.1 Part of the registry"
    assert _section(records, "chapter_6").text_md == ""


def test_pointer_keeps_the_text_around_a_nested_table(tmp_path: Path) -> None:
    nested = (
        "<informaltable><tbody><tr><td><para>(0010,0010)</para></td><td><para>b</para></td>"
        "</tr></tbody></informaltable>"
    )
    inner = (
        '<para xml:id="p">Before '
        '<table xml:id="t" label="T-1"><caption>Invented Caption</caption>'
        "<thead><tr><th><para>Tag</para></th><th><para>Name</para></th></tr></thead>"
        "<tbody><tr><td><para>(0010,0010)</para></td><td><para>N</para></td></tr></tbody>"
        "</table> after the table, and "
        "<note><para>note text</para>" + nested + "</note> at the end.</para>"
    )
    records = _stream(tmp_path, "<title>T</title>" + _chapter(inner))
    assert _section(records, "chapter_6").text_md == (
        "Before\n\n"
        "[Table T-1 — Invented Caption: structured table, see lookup tools]\n\n"
        "after the table, and\n\n"
        "> **Note:** note text\n"
        ">\n"
        "> [structured table, see lookup tools]\n"
        "\n"
        "at the end."
    )
    assert [(t.table_id, t.role, t.section_id) for t in _tables(records)] == [
        ("t", "attribute", "chapter_6"),
        ("auto_1", "attribute", "chapter_6"),
    ]


def test_tables_without_rows_are_stored_empty(tmp_path: Path) -> None:
    body = "<title>T</title>" + _chapter(
        '<table xml:id="t" label="6-1"><caption>Invented</caption></table>'
    )
    records = _stream(tmp_path, body)
    assert _tables(records) == [
        TableRecord("PS3.06", "t", "chapter_6", "6-1", "Invented", "generic", (), (), "")
    ]
    assert _warnings(records) == []
    assert _section(records, "chapter_6").text_md == "**Table 6-1: Invented**"


def test_part_header_problem_becomes_a_warning(tmp_path: Path) -> None:
    body = "<title>Invented</title><subtitle>Not a part header</subtitle>" + _chapter(
        "<para>x</para>"
    )
    records = _stream(tmp_path, body)
    assert records[0] == PartRecord("PS3.06", "", "", "PS3.99")
    warning = _warnings(records)[0]
    assert warning == WarningRecord(
        "PS3.06",
        "",
        "part header: neither the book title nor the book subtitle has the form of a part header: "
        "edition and title are unknown (expected 'DICOM PS3.<number> <edition> - <title>' in the "
        "subtitle, or 'DICOM PS3 <edition>' in the title and the part title in the subtitle)",
    )
    assert _section(records, "chapter_6").text_md == "x"


# --- failure paths ----------------------------------------------------------------------------


class _BrokenResolver:
    """A resolver whose ``resolve_xref`` always fails."""

    def resolve_xref(self, linkend: str, xrefstyle: str | None) -> str | None:
        raise RuntimeError("resolver exploded")

    def resolve_olink(self, targetdoc: str, targetptr: str, xrefstyle: str | None) -> str | None:
        return None

    def resolve_link(self, linkend: str) -> str | None:
        return None


def test_a_failing_resolver_costs_only_the_references(tmp_path: Path) -> None:
    body = (
        "<title>T</title>"
        '<chapter xml:id="c" label="1"><title>Chapter</title>'
        '<para xml:id="p1">See <xref linkend="c" xrefstyle="select: labelnumber"/> here.</para>'
        "</chapter>"
    )
    path = _write(tmp_path, body)
    records = list(extract_part(path, "PS3.06", _BrokenResolver()))
    assert _warnings(records) == [
        WarningRecord(
            "PS3.06",
            "c",
            "the prose could not be rendered with resolved references (RuntimeError); "
            "the references were left unresolved",
        )
    ]
    assert _section(records, "c").text_md == "See [ref c] here."
    assert [a.xml_id for a in _anchors(records)] == ["c", "p1", "PS3.99"]


def test_a_table_that_cannot_be_read_gives_a_warning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(element: object) -> None:
        raise ValueError("invented failure")

    table = (
        '<table xml:id="t" label="1-1"><caption>Invented</caption><tbody><tr>'
        "<td><para>a</para></td></tr></tbody></table>"
    )
    monkeypatch.setattr(extract, "parse_table", broken)
    records = _stream(tmp_path, "<title>T</title>" + _chapter(table, label="1"))
    assert _warnings(records) == [
        WarningRecord(
            "PS3.06",
            "chapter_6",
            "table t: unexpected error (ValueError) while reading the table; the table has no "
            "record and stays in the prose",
        )
    ]
    assert _tables(records) == []
    assert _section(records, "chapter_6").text_md == "**Table 1-1: Invented**\n\n| a |\n| --- |"


def test_prose_that_cannot_be_rendered_gives_two_warnings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(blocks: object, resolver: object = None, options: object = None) -> str:
        raise RuntimeError("renderer exploded")

    monkeypatch.setattr(extract, "render_blocks", broken)
    records = _stream(tmp_path, "<title>T</title>" + _chapter("<para>x</para>"))
    assert [w.message for w in _warnings(records)] == [
        "the prose could not be rendered with resolved references (RuntimeError); the references "
        "were left unresolved",
        "the prose could not be rendered at all (RuntimeError); the section has no text",
    ]
    assert _section(records, "chapter_6").text_md == ""
    assert [a.xml_id for a in _anchors(records)] == ["chapter_6", "PS3.99"]


def test_a_crashing_section_is_skipped_with_a_warning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    body = (
        "<title>T</title>"
        '<chapter xml:id="c1" label="1"><title>One</title>'
        "<glossary><title>G1</title><glossentry><glossterm>a</glossterm></glossentry></glossary>"
        "</chapter>"
        '<chapter xml:id="c2" label="2"><title>Two</title><para xml:id="p2">second</para></chapter>'
        '<chapter label="3"><title>Three</title>'
        "<section><title>Unlabelled</title><para>u</para></section>"
        "<glossary><title>G3</title><glossentry><glossterm>c</glossterm></glossentry></glossary>"
        "</chapter>"
    )
    original = extract._PartExtractor._render

    def broken(
        self: object, section_id: str, blocks: list[Block]
    ) -> tuple[str, list[WarningRecord]]:
        if section_id == "c2":
            raise KeyError("invented bug")
        return original(self, section_id, blocks)  # type: ignore[arg-type]

    monkeypatch.setattr(extract._PartExtractor, "_render", broken)
    records = _stream(tmp_path, body)
    assert records == [
        PartRecord("PS3.06", "2026z", "Synthetic", "PS3.99"),
        SectionRecord(
            "PS3.06", "auto_2", "glossary", "", "G1", "PS3.6 › 1 › G1", "c1", 1, 2, "**a**", True
        ),
        AnchorRecord("PS3.06", "c1", "chapter", "1", "One", "c1"),
        SectionRecord("PS3.06", "c1", "chapter", "1", "One", "PS3.6 › 1 One", "", 0, 1, "", True),
        # the anchors of the skipped chapter are kept, after the warning
        WarningRecord(
            "PS3.06",
            "c2",
            "section at position 3 (chapter): unexpected error (KeyError); the section was skipped",
        ),
        AnchorRecord("PS3.06", "c2", "chapter", "2", "Two", "c2"),
        AnchorRecord("PS3.06", "p2", "para", "", "", "c2"),
        # the skipped chapter still counts: the synthetic ids after it equal ``auto_<ord>``
        SectionRecord(
            "PS3.06",
            "auto_5",
            "section",
            "3.1",
            "Unlabelled",
            "PS3.6 › 3 › 3.1 Unlabelled",
            "auto_4",
            1,
            5,
            "u",
            True,
        ),
        SectionRecord(
            "PS3.06",
            "auto_6",
            "glossary",
            "",
            "G3",
            "PS3.6 › 3 › G3",
            "auto_4",
            1,
            6,
            "**c**",
            True,
        ),
        SectionRecord(
            "PS3.06", "auto_4", "chapter", "3", "Three", "PS3.6 › 3 Three", "", 0, 4, "", True
        ),
        AnchorRecord("PS3.06", "PS3.99", "book", "PS3.99", "T", "PS3.99"),
    ]
    sections = _sections(records)
    ids = {section.section_id for section in sections}
    assert all(section.parent_id in ids for section in sections if section.parent_id)


def test_a_failing_bookkeeping_step_is_contained_too(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    body = (
        "<title>T</title>"
        '<chapter xml:id="c1" label="1"><title>One</title><para xml:id="p1">first</para></chapter>'
        '<chapter xml:id="c2" label="2"><title>Two</title><para xml:id="p2">second</para></chapter>'
    )
    original = extract._PartExtractor.enter

    def broken(self: object, section: SectionContent) -> None:
        if section.info.kind == "book":
            raise RuntimeError("invented bug in the bookkeeping")
        original(self, section)  # type: ignore[arg-type]

    monkeypatch.setattr(extract._PartExtractor, "enter", broken)
    records = _stream(tmp_path, body)
    assert _warnings(records) == [
        WarningRecord(
            "PS3.06",
            "PS3.99",
            "section at position 0 (book): unexpected error (RuntimeError); the section was "
            "skipped",
        )
    ]
    assert [section.section_id for section in _sections(records)] == ["c1", "c2"]
    # the anchor of the book is kept as well
    assert [anchor.xml_id for anchor in _anchors(records)] == ["c1", "p1", "c2", "p2", "PS3.99"]


def test_only_os_and_xml_errors_of_the_reader_escape(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        list(extract_part(tmp_path / "missing.xml", "PS3.06"))
    with pytest.raises(DIRECTORY_ERROR):
        list(extract_part(tmp_path, "PS3.06"))
    broken = tmp_path / "broken.xml"
    broken.write_text(f'<book xmlns="{NS}"><title>broken', encoding="utf-8")
    with pytest.raises(etree.XMLSyntaxError):
        list(extract_part(broken, "PS3.06"))
    broken.unlink()


def test_extract_part_is_lazy_and_closes_the_file(tmp_path: Path) -> None:
    path = _write(tmp_path, "<title>T</title>" + _chapter("<para>x</para>"))
    records = extract_part(path, "PS3.06")
    assert not isinstance(records, list)
    assert hasattr(records, "__next__")
    path.unlink()
    with pytest.raises(FileNotFoundError):
        next(records)
    path = _write(tmp_path, "<title>T</title>" + _chapter("<para>x</para>"))
    assert len(list(extract_part(path, "PS3.06"))) == 4
    os.replace(path, path)
    path.unlink()


def test_input_file_is_closed_when_the_consumer_stops_early(tmp_path: Path) -> None:
    body = (
        "<title>T</title>"
        + _chapter('<para xml:id="p1">first</para><para>second</para>')
        + _chapter("<para>third</para>", xml_id="chapter_7", label="7")
    )
    path = _write(tmp_path, body)
    records = extract_part(path, "PS3.06")
    assert isinstance(records, Generator)
    assert next(records) == PartRecord("PS3.06", "2026z", "Synthetic", "PS3.99")
    # the first anchor comes out of the open stream: the whole part is not read yet
    assert next(records) == AnchorRecord(
        "PS3.06", "chapter_6", "chapter", "6", "Invented", "chapter_6"
    )
    records.close()
    # Windows refuses to delete a file whose handle is still open
    path.unlink()


def test_input_file_is_closed_when_the_generator_is_dropped(tmp_path: Path) -> None:
    path = _write(tmp_path, "<title>T</title>" + _chapter('<para xml:id="p1">x</para>'))
    records = extract_part(path, "PS3.06")
    next(records)
    next(records)
    del records
    gc.collect()
    os.replace(path, path)
    path.unlink()


def test_input_file_is_closed_after_a_syntax_error(tmp_path: Path) -> None:
    broken = tmp_path / "broken.xml"
    broken.write_text(f'<book xmlns="{NS}"><title>broken', encoding="utf-8")
    with pytest.raises(etree.XMLSyntaxError):
        list(extract_part(broken, "PS3.06"))
    gc.collect()
    broken.unlink()


def test_html_base_url_without_a_resolver_only_links_into_the_part(tmp_path: Path) -> None:
    inner = (
        '<para xml:id="p">See <link linkend="p">this</link> and '
        '<ulink url="https://example.invalid/x">that</ulink>.</para>'
    )
    path = _write(tmp_path, "<title>T</title>" + _chapter(inner))
    linked = list(extract_part(path, "PS3.06", html_base_url=BASE + "/"))
    assert _section(linked, "chapter_6").text_md == (
        f"See [this]({BASE}/part06.html#p) and [that](https://example.invalid/x)."
    )
    for records in (
        list(extract_part(path, "PS3.06")),
        list(extract_part(path, "PS3.99", html_base_url=BASE)),
    ):
        assert _section(records, "chapter_6").text_md == (
            "See this and [that](https://example.invalid/x)."
        )


# --- probes of It5: what the extractor must survive -------------------------------------------


class _ExplodingResolver:
    """A resolver whose three methods all fail."""

    def resolve_xref(self, linkend: str, xrefstyle: str | None) -> str | None:
        raise RuntimeError("resolver exploded")

    def resolve_olink(self, targetdoc: str, targetptr: str, xrefstyle: str | None) -> str | None:
        raise RuntimeError("resolver exploded")

    def resolve_link(self, linkend: str) -> str | None:
        raise RuntimeError("resolver exploded")


ATTRIBUTE_TABLE: Final = (
    '<table xml:id="att" label="1-1"><caption>Invented Attributes</caption>'
    "<thead><tr><th><para>Attribute Name</para></th><th><para>Tag</para></th>"
    "<th><para>Type</para></th><th><para>Attribute Description</para></th></tr></thead>"
    "<tbody><tr>"
    '<td><para><link linkend="chapter_6">Invented Name</link></para></td>'
    "<td><para>(0010,0010)</para></td><td><para>1</para></td><td><para>d</para></td>"
    "</tr></tbody></table>"
)
"""An attribute-style table whose first cell holds a ``link``."""

LINKED_REGISTRY_ROW: Final = (
    "<tr><td><para>(0008,0001)</para></td>"
    '<td><para><link linkend="chapter_6">Invented Name</link></para></td>'
    "<td><para>K</para></td><td><para>CS</para></td><td><para>1</para></td><td/></tr>"
)
"""A registry row whose name cell holds a ``link``."""

UNRESOLVED: Final = (
    "could not be rendered with resolved references ({error}); the references were left unresolved"
)


def test_a_resolver_that_raises_costs_the_references_and_the_links_only(tmp_path: Path) -> None:
    body = "<title>T</title>" + _chapter(
        '<para>See <xref linkend="chapter_6"/> and <link linkend="chapter_6">this</link>.</para>'
        + ATTRIBUTE_TABLE
        + _registry_table(LINKED_REGISTRY_ROW)
    )
    records = list(extract_part(_write(tmp_path, body), "PS3.06", _ExplodingResolver()))
    assert _section(records, "chapter_6").text_md == (
        "See [ref chapter_6] and this.\n\n"
        f"[Table 1-1 — Invented Attributes: {POINTER}]\n\n"
        f"[Table 6-1 — Invented Registry: {POINTER}]"
    )
    # the tables keep their records, their roles and their rows; only the links are gone
    assert [(t.table_id, t.role, t.markdown) for t in _tables(records)] == [
        (
            "att",
            "attribute",
            "| Attribute Name | Tag | Type | Attribute Description |\n"
            "| --- | --- | --- | --- |\n"
            "| Invented Name | (0010,0010) | 1 | d |",
        ),
        (
            "table_6-1",
            "registry",
            "| Tag | Name | Keyword | VR | VM |  |\n| --- | --- | --- | --- | --- | --- |\n"
            "| (0008,0001) | Invented Name | K | CS | 1 |  |",
        ),
    ]
    assert _elements(records) == [
        DataElementRecord(
            0x00080001,
            0x0008,
            0x0001,
            "(0008,0001)",
            "Invented Name",
            "K",
            "CS",
            "1",
            "data",
            False,
            "PS3.06",
            "chapter_6",
            "table_6-1",
        )
    ]
    assert _warnings(records) == [
        WarningRecord(
            "PS3.06", "chapter_6", f"the prose {UNRESOLVED.format(error='RuntimeError')}"
        ),
        WarningRecord(
            "PS3.06",
            "chapter_6",
            f"table att: the Markdown {UNRESOLVED.format(error='RuntimeError')}",
        ),
        WarningRecord(
            "PS3.06",
            "chapter_6",
            f"table table_6-1: the Markdown {UNRESOLVED.format(error='RuntimeError')}",
        ),
    ]


def test_table_markdown_that_cannot_be_rendered_keeps_the_record_without_markdown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(table: object, **options: object) -> str:
        raise ValueError("renderer exploded")

    monkeypatch.setattr(extract, "render_table_markdown", broken)
    body = "<title>T</title>" + _chapter(
        ATTRIBUTE_TABLE + _registry_table(_row("(0008,0001)", "A", "K", "CS", "1"))
    )
    records = _stream(tmp_path, body)
    assert [(t.table_id, t.role, t.markdown) for t in _tables(records)] == [
        ("att", "attribute", ""),
        ("table_6-1", "registry", ""),
    ]
    assert [e.tag_str for e in _elements(records)] == ["(0008,0001)"]
    assert _warnings(records) == [
        WarningRecord(
            "PS3.06",
            "chapter_6",
            f"table att: the Markdown {UNRESOLVED.format(error='ValueError')}",
        ),
        WarningRecord(
            "PS3.06",
            "chapter_6",
            "table att: the Markdown could not be rendered at all (ValueError); "
            "the table is stored without its Markdown",
        ),
        WarningRecord(
            "PS3.06",
            "chapter_6",
            f"table table_6-1: the Markdown {UNRESOLVED.format(error='ValueError')}",
        ),
        WarningRecord(
            "PS3.06",
            "chapter_6",
            "table table_6-1: the Markdown could not be rendered at all (ValueError); "
            "the table is stored without its Markdown",
        ),
    ]
    # the prose is not affected: both tables leave their pointer line
    assert _section(records, "chapter_6").text_md == (
        f"[Table 1-1 — Invented Attributes: {POINTER}]\n\n"
        f"[Table 6-1 — Invented Registry: {POINTER}]"
    )


def test_anchors_inside_a_section_without_id_name_its_synthetic_id(tmp_path: Path) -> None:
    body = (
        "<title>T</title>"
        '<chapter label="X"><title>Chapter without id</title><para xml:id="p1">x</para>'
        "<glossary><title>G</title><glossentry xml:id='ge1'><glossterm>t</glossterm>"
        "</glossentry></glossary>"
        '<section xml:id="s1"><title>Sub</title><bibliography>'
        '<biblioentry xml:id="be1"><title>R</title></biblioentry>'
        "</bibliography></section></chapter>"
    )
    records = _stream(tmp_path, body, part="PS3.03")
    assert records == [
        PartRecord("PS3.03", "2026z", "Synthetic", "PS3.99"),
        # the glossary has no id: its entry names the synthetic id of the container
        AnchorRecord("PS3.03", "ge1", "glossentry", "", "", "auto_2"),
        SectionRecord(
            "PS3.03", "auto_2", "glossary", "", "G", "PS3.3 › X › G", "auto_1", 1, 2, "**t**", True
        ),
        # the bibliography has no id either; the title of the entry is its anchor title
        AnchorRecord("PS3.03", "be1", "biblioentry", "", "R", "auto_4"),
        SectionRecord(
            "PS3.03", "auto_4", "bibliography", "", "", "PS3.3 › X › X.1", "s1", 2, 4, "R", False
        ),
        AnchorRecord("PS3.03", "s1", "section", "", "Sub", "s1"),
        SectionRecord(
            "PS3.03", "s1", "section", "X.1", "Sub", "PS3.3 › X › X.1 Sub", "auto_1", 1, 3, "", True
        ),
        # the chapter has no id: its paragraph names the chapter's synthetic id
        AnchorRecord("PS3.03", "p1", "para", "", "", "auto_1"),
        SectionRecord(
            "PS3.03",
            "auto_1",
            "chapter",
            "X",
            "Chapter without id",
            "PS3.3 › X Chapter without id",
            "",
            0,
            1,
            "x",
            True,
        ),
        AnchorRecord("PS3.03", "PS3.99", "book", "PS3.99", "T", "PS3.99"),
    ]
    ids = {section.section_id for section in _sections(records)}
    assert all(anchor.section_id in ids for anchor in _anchors(records) if anchor.kind != "book")


def test_containers_without_ids_at_several_depths_get_distinct_ids(tmp_path: Path) -> None:
    entry = "<glossentry><glossterm>{}</glossterm></glossentry>"
    body = (
        "<title>T</title>"
        '<chapter xml:id="c" label="1"><title>C</title>'
        f"<glossary><title>G1</title>{entry.format('a')}</glossary>"
        '<section xml:id="s2"><title>Second</title>'
        f"<glossary><title>G2</title>{entry.format('b')}</glossary>"
        "<section><title>Third unlabelled</title>"
        "<bibliography><title>B3</title><biblioentry><title>R</title></biblioentry></bibliography>"
        f"<glossary><title>G4</title>{entry.format('d')}</glossary>"
        "</section></section></chapter>"
    )
    sections = _sections(_stream(tmp_path, body, part="PS3.03"))
    assert [(s.section_id, s.kind, s.label, s.parent_id, s.depth, s.ord) for s in sections] == [
        ("auto_2", "glossary", "", "c", 1, 2),
        ("auto_4", "glossary", "", "s2", 2, 4),
        ("auto_6", "bibliography", "", "auto_5", 3, 6),
        ("auto_7", "glossary", "", "auto_5", 3, 7),
        ("auto_5", "section", "1.1.1", "s2", 2, 5),
        ("s2", "section", "1.1", "c", 1, 3),
        ("c", "chapter", "1", "", 0, 1),
    ]
    ids = [s.section_id for s in sections]
    assert len(set(ids)) == len(ids)
    assert all(
        s.section_id == f"auto_{s.ord}" for s in sections if s.section_id.startswith("auto_")
    )
    assert all(s.parent_id in ids for s in sections if s.parent_id)


TWO_HEADER_ROWS: Final = (
    "<thead><tr><th><para>Tag</para></th><th><para>Name</para></th><th><para>Keyword</para></th>"
    "<th><para>VR</para></th><th><para>VM</para></th><th/></tr>"
    "<tr><th><para>(gggg,eeee)</para></th><th><para/></th><th><para/></th><th><para/></th>"
    "<th><para/></th><th/></tr></thead>"
)


def test_header_is_the_first_header_row_and_no_header_row_is_a_body_row(tmp_path: Path) -> None:
    rows = _row("(0008,0001)", "A", "K", "CS", "1", "RET") + _row(
        "(0008,0002)", "B", "K2", "CS", "1"
    )
    records = _stream(
        tmp_path, "<title>T</title>" + _chapter(_registry_table(rows, head=TWO_HEADER_ROWS))
    )
    table = _tables(records)[0]
    assert (table.table_id, table.role, table.header) == ("table_6-1", "registry", REGISTRY_HEAD)
    assert table.rows == (
        REGISTRY_HEAD,
        ("(gggg,eeee)", "", "", "", "", ""),
        ("(0008,0001)", "A", "K", "CS", "1", "RET"),
        ("(0008,0002)", "B", "K2", "CS", "1", ""),
    )
    assert [(e.tag_str, e.retired) for e in _elements(records)] == [
        ("(0008,0001)", True),
        ("(0008,0002)", False),
    ]
    assert _warnings(records) == []
    assert _section(records, "chapter_6").text_md == f"[Table 6-1 — Invented Registry: {POINTER}]"


def test_first_row_of_th_cells_without_thead_is_the_header(tmp_path: Path) -> None:
    th_row = "<tr>" + "".join(
        f"<th><para>{cell}</para></th>" if cell else "<th/>" for cell in REGISTRY_HEAD
    )
    rows = _row("(0008,0001)", "A", "K", "CS", "1") + _row("(0008,0002)", "B", "K2", "CS", "1")
    records = _stream(
        tmp_path,
        "<title>T</title>"
        + _chapter(f"<table xml:id='t'><tbody>{th_row}</tr>{rows}</tbody></table>"),
    )
    table = _tables(records)[0]
    assert (table.table_id, table.label, table.caption, table.role) == ("t", "", "", "registry")
    assert (table.header, table.rows[0]) == (REGISTRY_HEAD, REGISTRY_HEAD)
    assert [(e.tag_str, e.anchor_id) for e in _elements(records)] == [
        ("(0008,0001)", "t"),
        ("(0008,0002)", "t"),
    ]
    assert _section(records, "chapter_6").text_md == f"[{POINTER}]"


def test_a_section_whose_only_content_is_a_structured_table_keeps_the_pointer_line(
    tmp_path: Path,
) -> None:
    records = _stream(tmp_path, "<title>T</title>" + _chapter(ATTRIBUTE_TABLE, label="1"))
    section = _section(records, "chapter_6")
    assert section.text_md == f"[Table 1-1 — Invented Attributes: {POINTER}]"
    assert section.embed_prose is True
    assert [(t.table_id, t.role) for t in _tables(records)] == [("att", "attribute")]
    assert _warnings(records) == []


def test_a_table_in_a_cell_of_a_table_in_a_note_is_found_and_replaced(tmp_path: Path) -> None:
    deep = (
        "<note xml:id='n1'><para>note</para>"
        '<table xml:id="outer" label="1-1"><caption>Invented Outer</caption>'
        "<thead><tr><th><para>Attribute Name</para></th><th><para>Tag</para></th></tr></thead>"
        "<tbody><tr><td><para>Outer cell."
        "<informaltable><tbody><tr><td><para>deep a</para></td><td><para>deep b</para></td>"
        "</tr></tbody></informaltable> after.</para></td>"
        "<td><para>(0010,0010)</para></td></tr></tbody></table></note>"
    )
    records = _stream(tmp_path, "<title>T</title>" + _chapter(deep, label="1"))
    assert _section(records, "chapter_6").text_md == (
        f"> **Note:** note\n>\n> [Table 1-1 — Invented Outer: {POINTER}]"
    )
    outer, inner = _tables(records)
    assert (outer.table_id, outer.role, outer.section_id) == ("outer", "attribute", "chapter_6")
    assert outer.header == ("Attribute Name", "Tag")
    assert outer.rows == (
        ("Attribute Name", "Tag"),
        ("Outer cell. deep a deep b after.", "(0010,0010)"),
    )
    assert outer.markdown.startswith("| Attribute Name | Tag |\n| --- | --- |\n")
    assert "deep a" in outer.markdown
    assert (inner.table_id, inner.role, inner.section_id) == ("auto_1", "generic", "chapter_6")
    assert (inner.header, inner.rows) == ((), (("deep a", "deep b"),))
    assert inner.markdown == "| deep a | deep b |\n| --- | --- |"
    # the chapter's own anchor comes first, then its content in document order
    assert [(a.xml_id, a.kind, a.title) for a in _anchors(records)] == [
        ("chapter_6", "chapter", "Invented"),
        ("n1", "note", ""),
        ("outer", "table", "Invented Outer"),
        ("PS3.99", "book", "T"),
    ]


@pytest.mark.parametrize("label", ["6\u200b", " 6 ", "6\u200b ", "\u200b6"])
def test_chapter_labels_with_zero_width_spaces_and_blanks_still_name_the_registry(
    tmp_path: Path, label: str
) -> None:
    body = "<title>T</title>" + _chapter(
        _registry_table(_row("(0008,0001)", "A", "K", "CS", "1")), label=label
    )
    records = _stream(tmp_path, body)
    section = _section(records, "chapter_6")
    assert (section.label, section.breadcrumb) == ("6", "PS3.6 › 6 Invented")
    assert _anchors(records)[0] == AnchorRecord(
        "PS3.06", "chapter_6", "chapter", "6", "Invented", "chapter_6"
    )
    assert _tables(records)[0].role == "registry"
    assert [e.registry for e in _elements(records)] == ["data"]


def test_registry_row_with_a_linked_keyword_and_an_anchored_name_cell(tmp_path: Path) -> None:
    row = (
        "<tr><td><para>(0010,0010)</para></td>"
        '<td><para xml:id="para_name">Invented Name</para></td>'
        '<td><para><link linkend="chapter_6">InventedKeyword</link></para></td>'
        "<td><para>LO</para></td><td><para>1</para></td><td/></tr>"
    )
    records = _stream(tmp_path, "<title>T</title>" + _chapter(_registry_table(row)))
    table = _tables(records)[0]
    assert table.rows[1] == ("(0010,0010)", "Invented Name", "InventedKeyword", "LO", "1", "")
    assert table.markdown.split("\n")[2] == (
        "| (0010,0010) | Invented Name | [InventedKeyword](" + BASE + "/part06.html#chapter_6) "
        "| LO | 1 |  |"
    )
    assert _elements(records) == [
        DataElementRecord(
            0x00100010,
            0x0010,
            0x0010,
            "(0010,0010)",
            "Invented Name",
            "InventedKeyword",
            "LO",
            "1",
            "data",
            False,
            "PS3.06",
            "chapter_6",
            "para_name",
        )
    ]
    assert AnchorRecord("PS3.06", "para_name", "para", "", "", "chapter_6") in _anchors(records)
    assert _warnings(records) == []


# --- anchors ----------------------------------------------------------------------------------


def test_anchor_is_a_frozen_slotted_value_with_shared_strings() -> None:
    anchor = Anchor("PS3.06", "chapter_6", "chapter", "6", "T", "chapter_6")
    same = Anchor("PS3.06", "chapter_6", "chapter", "6", "T", "chapter_6")
    other = Anchor("PS3.06", "table_6-1", "chapter", " 6 ".strip(), "U", "chapter_6")
    assert not hasattr(anchor, "__dict__")
    # 64 bytes for the object with its six slots, plus the 16-byte header of the garbage collector
    assert sys.getsizeof(anchor) == 80
    assert anchor == same
    assert hash(anchor) == hash(same)
    assert anchor != other
    assert anchor.kind is other.kind
    assert anchor.label is other.label
    assert anchor.section_id == other.section_id == "chapter_6"
    assert Anchor("PS3.06", "x", "para", "", "", "c").label == ""
    with pytest.raises(dataclasses.FrozenInstanceError):
        anchor.title = "x"  # type: ignore[misc]
    assert len({anchor, same, other}) == 2


@pytest.mark.parametrize(
    ("given", "expected"),
    [
        ("6", "PS3.06"),
        ("06", "PS3.06"),
        ("ps3.06", "PS3.06"),
        ("PS3.06", "PS3.06"),
        (" part06 ", "PS3.06"),
        ("RN", "RN"),
        ("releasenotes", "RN"),
        # an unknown id, a number that is no part and no id at all stay as given
        ("PS3.99", "PS3.99"),
        ("ps3.09", "ps3.09"),
        ("", ""),
    ],
)
def test_anchor_stores_its_part_in_canonical_form(given: str, expected: str) -> None:
    assert Anchor(given, "x", "para", "", "", "c").part == expected


def test_canonical_anchor_parts_are_the_keys_of_the_registry() -> None:
    registry = AnchorRegistry()
    anchor = Anchor("6", "x", "para", "", "first", "c")
    registry.add(anchor)
    assert registry.parts() == ("PS3.06",)
    assert registry.get("PS3.06", "x") is anchor
    # the notation no longer matters to equality, hashing or the lookup of an ambiguous id
    assert anchor == Anchor("ps3.06", "x", "para", "", "first", "c")
    assert hash(anchor) == hash(Anchor("PS3.06", "x", "para", "", "first", "c"))
    assert registry.find_unique("x") is anchor
    # an anchor built from a canonical id keeps the very string it was given, so the parts
    # of the real data stay shared
    canonical = canonical_part("6")
    assert Anchor(canonical, "y", "para", "", "", "c").part is canonical


def test_registry_add_get_len_and_parts() -> None:
    registry = AnchorRegistry()
    assert len(registry) == 0
    assert registry.get("PS3.06", "x") is None
    assert registry.parts() == ()
    assert repr(registry) == "AnchorRegistry(0 anchors in 0 parts)"
    a = Anchor("PS3.06", "chapter_6", "chapter", "6", "T", "chapter_6")
    b = Anchor("PS3.06", "table_6-1", "table", "6-1", "C", "chapter_6")
    c = Anchor("PS3.03", "sect_C.7", "section", "C.7", "S", "sect_C.7")
    for anchor in (a, b, c):
        registry.add(anchor)
    assert len(registry) == 3
    assert registry.parts() == ("PS3.06", "PS3.03")
    assert registry.get("PS3.06", "chapter_6") is a
    assert registry.get("PS3.06", "table_6-1") is b
    assert registry.get("PS3.03", "sect_C.7") is c
    assert registry.get("ps3.6", "chapter_6") is None
    assert registry.get("PS3.06", "missing") is None
    assert registry.get("", "") is None
    assert repr(registry) == "AnchorRegistry(3 anchors in 2 parts)"


def test_registry_replaces_an_anchor_of_the_same_part_and_id() -> None:
    registry = AnchorRegistry()
    first = Anchor("PS3.06", "x", "para", "", "first", "c")
    second = Anchor("PS3.06", "x", "para", "", "second", "c")
    registry.add(first)
    registry.add(second)
    assert len(registry) == 1
    assert registry.get("PS3.06", "x") is second


def test_registry_find_unique() -> None:
    registry = AnchorRegistry()
    assert registry.find_unique("x") is None
    registry.add(Anchor("PS3.03", "chapter_1", "chapter", "1", "A", "chapter_1"))
    assert registry.find_unique("chapter_1") == Anchor(
        "PS3.03", "chapter_1", "chapter", "1", "A", "chapter_1"
    )
    registry.add(Anchor("PS3.06", "chapter_1", "chapter", "1", "B", "chapter_1"))
    registry.add(Anchor("PS3.16", "sect_CID_29", "section", "CID 29", "C", "sect_CID_29"))
    unique = registry.find_unique("sect_CID_29")
    assert unique is not None and unique.part == "PS3.16"
    assert registry.find_unique("chapter_1") is None
    assert registry.find_unique("missing") is None


def test_canonical_part() -> None:
    assert canonical_part("6") == "PS3.06"
    assert canonical_part("ps3.06") == "PS3.06"
    assert canonical_part("PS3.06") == "PS3.06"
    assert canonical_part("RN") == "RN"
    assert canonical_part("releasenotes") == "RN"
    assert canonical_part("PS3.99") == "PS3.99"
    assert canonical_part("") == ""


def test_part_link() -> None:
    assert part_link("PS3.03", "sect_1", BASE) == f"{BASE}/part03.html#sect_1"
    assert part_link("PS3.06", "x", BASE + "/") == f"{BASE}/part06.html#x"
    assert part_link("PS3.16", "x", " " + BASE + " ") == f"{BASE}/part16.html#x"
    assert part_link("RN", "x", BASE) == f"{BASE}/releasenotes.html#x"
    assert part_link("PS3.99", "x", BASE) is None
    assert part_link("PS3.09", "x", BASE) is None
    for part in ("PS3.03", "PS3.16", "RN", "PS3.99"):
        assert part_link(part, "x", "") is None
        assert part_link(part, "x", "   ") is None


def test_collect_anchors_from_a_fixture() -> None:
    registry = AnchorRegistry()
    count = collect_anchors(MODULE, "ps3.3", registry)
    expected = XML_ID_PATTERN.findall(MODULE.read_text(encoding="utf-8"))
    assert count == len(expected) == 20
    assert len(registry) == 20
    assert registry.parts() == ("PS3.03",)
    assert registry.get("PS3.03", "chapter_C") == Anchor(
        "PS3.03", "chapter_C", "chapter", "C", "Invented Module Definitions", "chapter_C"
    )
    assert _got(registry, "PS3.03", P + "004").section_id == "sect_C.7.6.2"
    assert _got(registry, "PS3.03", "table_C.7-11").title == "Invented Note Table"
    assert _got(registry, "PS3.03", "note_C.7.6.2-1").kind == "note"
    assert _got(registry, "PS3.03", "PS3.99").kind == "book"


def test_collect_anchors_again_replaces_the_old_anchors() -> None:
    registry = AnchorRegistry()
    assert collect_anchors(MODULE, "PS3.03", registry) == 20
    assert collect_anchors(MODULE, "3", registry) == 20
    assert len(registry) == 20
    assert registry.parts() == ("PS3.03",)
    assert collect_anchors(REGISTRY, "PS3.06", registry) == 12
    assert len(registry) == 32
    assert registry.parts() == ("PS3.03", "PS3.06")


def test_collect_anchors_errors(tmp_path: Path) -> None:
    registry = AnchorRegistry()
    with pytest.raises(FileNotFoundError):
        collect_anchors(tmp_path / "missing.xml", "PS3.06", registry)
    broken = tmp_path / "broken.xml"
    broken.write_text(f'<book xmlns="{NS}"><title>broken', encoding="utf-8")
    with pytest.raises(etree.XMLSyntaxError):
        collect_anchors(broken, "PS3.06", registry)
    assert len(registry) == 0
    assert registry.parts() == ()
    gc.collect()
    os.replace(broken, broken)
    broken.unlink()


def test_input_file_is_closed_when_the_registry_rejects_an_anchor(tmp_path: Path) -> None:
    """``collect_anchors`` has no generator to close: a failing registry is how its consumer
    stops it early."""

    class Refusing(AnchorRegistry):
        def add(self, anchor: Anchor) -> None:
            raise RuntimeError("consumer failed")

    path = _write(tmp_path, "<title>T</title>" + _chapter('<para xml:id="p1">x</para>'))
    with pytest.raises(RuntimeError, match="^consumer failed$"):
        collect_anchors(path, "PS3.06", Refusing())
    os.replace(path, path)
    path.unlink()


def test_resolver_is_a_link_resolver_and_canonicalizes_its_part() -> None:
    resolver = AnchorLinkResolver(AnchorRegistry(), "3")
    assert isinstance(resolver, LinkResolver)
    assert resolver.current_part == "PS3.03"
    assert not hasattr(resolver, "__dict__")
    assert AnchorLinkResolver(AnchorRegistry(), "releasenotes").current_part == "RN"
    with pytest.raises(dataclasses.FrozenInstanceError):
        resolver.current_part = "x"  # type: ignore[misc]


def test_resolver_xref() -> None:
    resolver = AnchorLinkResolver(_two_parts(), "PS3.03")
    assert resolver.resolve_xref("sect_A.3", "select: labelnumber") == "Section A.3"
    assert resolver.resolve_xref("table_C.7-10", "select: label quotedtitle") == (
        "Table C.7-10 “Image Plane Module Attributes”"
    )
    assert resolver.resolve_xref("sect_A.3", "select: title") == "Invented IOD"
    assert resolver.resolve_xref("sect_front", None) == "Invented Foreword"
    assert resolver.resolve_xref("sect_front", "select: labelnumber") == "Invented Foreword"
    assert resolver.resolve_xref("sect_front", "select: labelnumber quotedtitle") == (
        "“Invented Foreword”"
    )
    assert resolver.resolve_xref("note_1", None) == "note"
    # an id of exactly one other part resolves; an ambiguous or unknown one does not
    assert resolver.resolve_xref("sect_B", "select: labelnumber") == "Section B"
    assert resolver.resolve_xref("table_6-1", "select: label") == "Table 6-1"
    assert resolver.resolve_xref("chapter_1", "select: labelnumber") == "Chapter 1"
    # the same id is ambiguous for a part that does not have it itself
    assert AnchorLinkResolver(_two_parts(), "PS3.16").resolve_xref("chapter_1", None) is None
    assert resolver.resolve_xref("missing", None) is None
    assert resolver.resolve_xref("", None) is None


def test_resolver_xref_prefers_the_current_part() -> None:
    registry = AnchorRegistry()
    registry.add(Anchor("PS3.03", "shared", "section", "1", "Invented First", "shared"))
    registry.add(Anchor("PS3.06", "shared", "section", "2", "Invented Second", "shared"))
    resolver = AnchorLinkResolver(registry, "PS3.03")
    assert resolver.resolve_xref("shared", "select: title") == "Invented First"
    assert resolver.resolve_xref("shared", "select: labelnumber") == "Section 1"
    assert AnchorLinkResolver(registry, "PS3.06").resolve_xref("shared", "select: title") == (
        "Invented Second"
    )


def test_resolver_olink() -> None:
    resolver = AnchorLinkResolver(_two_parts(), "PS3.03")
    assert resolver.resolve_olink("PS3.3", "sect_A.3", "select: labelnumber") == "PS3.3 Section A.3"
    assert resolver.resolve_olink("ps3.3", "sect_A.3", "select: title") == "ps3.3 A.3 Invented IOD"
    assert resolver.resolve_olink("PS3.6", "table_6-1", "select: label") == "PS3.6 Table 6-1"
    assert resolver.resolve_olink("3", "sect_A.3", "select: labelnumber") == "3 Section A.3"
    assert resolver.resolve_olink("PS3.09", "x", None) is None
    assert resolver.resolve_olink("", "x", None) is None
    assert resolver.resolve_olink("PS3.6", "missing", None) is None
    # the current part does not help: an olink names the document of its target
    assert resolver.resolve_olink("PS3.6", "sect_A.3", None) is None


def test_resolver_link() -> None:
    registry = _two_parts()
    url = AnchorLinkResolver(registry, "PS3.03", BASE)
    assert url.resolve_link("sect_A.3") == f"{BASE}/part03.html#sect_A.3"
    assert url.resolve_link("sect_B") == f"{BASE}/part04.html#sect_B"
    assert url.resolve_link("table_6-1") == f"{BASE}/part06.html#table_6-1"
    assert url.resolve_link("chapter_1") == f"{BASE}/part03.html#chapter_1"
    assert AnchorLinkResolver(registry, "PS3.16", BASE).resolve_link("chapter_1") is None
    assert url.resolve_link("missing") is None
    assert AnchorLinkResolver(registry, "PS3.03").resolve_link("sect_A.3") is None
    assert AnchorLinkResolver(registry, "PS3.03", "  ").resolve_link("sect_A.3") is None
    unknown = AnchorRegistry()
    unknown.add(Anchor("PS3.99", "x", "para", "", "", "c"))
    assert AnchorLinkResolver(unknown, "PS3.99", BASE).resolve_link("x") is None
    notes = AnchorRegistry()
    notes.add(Anchor("RN", "sect_1", "section", "", "Invented", "sect_1"))
    assert AnchorLinkResolver(notes, "RN", BASE + "/").resolve_link("sect_1") == (
        f"{BASE}/releasenotes.html#sect_1"
    )


def test_resolver_in_render_blocks() -> None:
    root = etree.fromstring(
        f'<root xmlns="{NS}"><para>See <xref linkend="sect_A.3" xrefstyle="select: labelnumber"/>, '
        '<olink targetdoc="PS3.4" targetptr="sect_B" xrefstyle="select: title"/> and '
        '<link linkend="sect_A.3">the section</link>.</para></root>'.encode(),
        make_parser(),
    )
    text, _ = render_blocks(
        [Block("para", root[0])], AnchorLinkResolver(_two_parts(), "PS3.03", BASE)
    )
    assert text == (
        "See Section A.3, PS3.4 B Invented Service Class and "
        f"[the section]({BASE}/part03.html#sect_A.3)."
    )


def test_registry_is_safe_for_threads() -> None:
    registry = AnchorRegistry()
    barrier = threading.Barrier(8)
    errors: list[BaseException] = []
    parts = tuple(f"PS3.{number:02d}" for number in range(1, 9))

    def worker(number: int) -> None:
        try:
            barrier.wait()
            part = parts[number]
            for index in range(500):
                registry.add(Anchor(part, f"p{index}", "para", "", "", "c"))
                if registry.get(part, f"p{index}") is None:
                    raise AssertionError("anchor missing right after add")
                registry.find_unique(f"p{index}")
                registry.parts()
        except BaseException as exc:  # noqa: BLE001 - reported through ``errors``
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(number,)) for number in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert errors == []
    assert len(registry) == 4000
    assert set(registry.parts()) == set(parts)
    assert len(registry.parts()) == 8
    assert registry.find_unique("p1") is None  # every part has ``p1``


# --- performance ------------------------------------------------------------------------------


SLOW_REGISTRY_ROWS: Final = 3000
SLOW_CHAPTERS: Final = 120
SLOW_SECTIONS: Final = 20
SLOW_TIME_LIMIT: Final = 120.0


def _generate_part(path: Path) -> dict[str, int]:
    """Write a synthetic part shaped like the real ones into ``path``; return what to expect.

    The part has a registry chapter (a registry table directly under the chapter), then
    ``SLOW_CHAPTERS`` chapters of ``SLOW_SECTIONS`` sections each. A section has paragraphs with
    inline markup and a reference to an earlier section, an attribute-style table, a note, a
    variable list, a generic table and two subsections with a small table each. Paragraphs,
    tables and sections carry ``xml:id`` attributes as in the real source.
    """
    counts = {"anchors": 0, "sections": 0, "tables": 0}
    filler = "with several plain words and an invented statement " * 6
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        write = handle.write

        def start(tag: str, xml_id: str, label: str, title: str) -> None:
            """Write the opening tag of a chapter or section and count it."""
            counts["sections"] += 1
            counts["anchors"] += 1
            marking = f' label="{label}"' if label else ""
            write(f'<{tag}{marking} xml:id="{xml_id}"><title>{title}</title>\n')

        def table(
            label: str,
            xml_id: str,
            caption: str,
            names: tuple[str, ...],
            rows: int,
            ids: bool,
            tags: bool,
        ) -> None:
            """Write a table: ``tags`` puts a tag into the first column, ``ids`` ids into cells."""
            counts["tables"] += 1
            counts["anchors"] += 1
            head = "".join(f"<th><para>{name}</para></th>" for name in names)
            cap = f"<caption>{caption}</caption>" if caption else ""
            write(f'<table frame="all" label="{label}" xml:id="{xml_id}">{cap}')
            write(f"<thead><tr>{head}</tr></thead><tbody>")
            for row in range(rows):
                write("<tr>")
                for col in range(len(names)):
                    value = f"Invented {label} {row} {col}: a value of a moderate length."
                    text = f"({0x1000 + row:04X},{col:04X})" if tags and col == 0 else value
                    if ids:
                        counts["anchors"] += 1
                        write('<td align="left"><para xml:id="')
                        write(f'para_{xml_id}_{row}_{col}">{text}</para></td>')
                    else:
                        write(f"<td><para>{text}</para></td>")
                write("</tr>")
            write("</tbody></table>\n")

        write(
            '<?xml version="1.0" encoding="UTF-8"?>\n'
            f'<book xmlns="{NS}" label="PS3.6" version="5.0" xml:id="PS3.6">\n'
            "<title>PS3.6</title>\n"
            "<subtitle>DICOM PS3.6 2026e - Generated Performance Fixture</subtitle>\n"
        )
        counts["anchors"] += 1
        start("chapter", "chapter_registry", "6", "Invented Registry")
        head = "".join(
            f"<th><para>{name}</para></th>" if name else "<th/>" for name in REGISTRY_HEAD
        )
        write(
            '<table frame="all" label="6-1" xml:id="table_6-1"><caption>Invented Registry</caption>'
        )
        write(f"<thead><tr>{head}</tr></thead><tbody>")
        counts["tables"] += 1
        counts["anchors"] += 1
        for row in range(SLOW_REGISTRY_ROWS):
            write("<tr>")
            for col, text in enumerate(
                (
                    f"({0x5000:04X},{row:04X})",
                    f"Invented Element {row}",
                    f"InventedElement{row}",
                    "LO",
                    "1",
                    "RET" if row % 50 == 0 else "",
                )
            ):
                counts["anchors"] += 1
                write(f'<td align="left"><para xml:id="para_reg_{row}_{col}">{text}</para></td>')
            write("</tr>")
        write("</tbody></table>")
        write('<para xml:id="para_after">An invented paragraph after the registry.</para>')
        write("</chapter>")
        counts["anchors"] += 1
        for chapter in range(1, SLOW_CHAPTERS + 1):
            start("chapter", f"chapter_{chapter}", str(chapter), f"Generated Chapter {chapter}")
            previous = f"chapter_{chapter}"
            for number in range(1, SLOW_SECTIONS + 1):
                label = f"{chapter}.{number}"
                xml_id = f"sect_{label}"
                start("section", xml_id, label, f"Generated Section {label}")
                for n in range(6):
                    counts["anchors"] += 1
                    write(f'<para xml:id="para_{label}_{n}">Generated paragraph {n} of {label} ')
                    write(f"{filler}<emphasis role='bold'>bold</emphasis> and ")
                    write(f"<literal>value-{n}</literal>; see ")
                    write(f'<xref linkend="{previous}" xrefstyle="select: labelnumber"/></para>\n')
                previous = xml_id
                table(
                    f"{label}-1",
                    f"table_{label}-1",
                    f"Invented Attributes {label}",
                    ("Attribute Name", "Tag", "Type", "Attribute Description"),
                    6,
                    True,
                    True,
                )
                counts["anchors"] += 1
                write(f"<note xml:id='note_{label}'><para>Invented note {label}.</para></note>")
                write(
                    "<variablelist><title>Enumerated Values:</title><varlistentry><term><literal>Y"
                    "</literal></term><listitem><para>An invented value.</para></listitem>"
                    "</varlistentry></variablelist>"
                )
                table(
                    f"{label}-2",
                    f"table_{label}-2",
                    f"Invented Rows {label}",
                    ("IE", "Module", "Reference", "Usage"),
                    8,
                    True,
                    False,
                )
                for sub in range(2):
                    sub_label = f"{label}.{sub + 1}"
                    start(
                        "section",
                        f"sect_{sub_label}",
                        sub_label,
                        f"Generated Subsection {sub_label}",
                    )
                    counts["anchors"] += 1
                    write(
                        f'<para xml:id="para_{sub_label}">Invented subsection {sub_label}.</para>'
                    )
                    table(
                        f"{sub_label}-1",
                        f"table_{sub_label}-1",
                        "",
                        ("Key", "Value", "Note"),
                        3,
                        False,
                        False,
                    )
                    write("</section>")
                write("</section>")
            write("</chapter>")
        write("</book>\n")
    return counts


def _peak_rss_bytes() -> int | None:
    """Return the peak resident set size of this process in bytes, if the platform tells."""
    if sys.platform == "win32":
        from ctypes import wintypes

        class _Counters(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = _Counters()
        counters.cb = ctypes.sizeof(_Counters)
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(_Counters),
            wintypes.DWORD,
        ]
        psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
        ok = psapi.GetProcessMemoryInfo(
            kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb
        )
        return int(counters.PeakWorkingSetSize) if ok else None
    try:
        import resource
    except ImportError:
        return None
    max_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(max_rss) if sys.platform == "darwin" else int(max_rss) * 1024


@pytest.mark.slow
def test_full_stream_of_a_generated_25_mb_part(tmp_path: Path) -> None:
    path = tmp_path / "generated_part.xml"
    expected = _generate_part(path)
    size_mb = path.stat().st_size / 1e6
    assert size_mb >= 25.0, f"the fixture is only {size_mb:.1f} MB"
    part = "PS3.06"
    started = time.perf_counter()
    registry = AnchorRegistry()
    anchors = collect_anchors(path, part, registry)
    pass1 = time.perf_counter() - started
    counted: Counter[str] = Counter()
    roles: Counter[str] = Counter()
    unresolved = 0
    started = time.perf_counter()
    for record in extract_part(path, part, AnchorLinkResolver(registry, part)):
        counted[type(record).__name__] += 1
        if isinstance(record, SectionRecord):
            unresolved += record.text_md.count("[ref ")
        elif isinstance(record, TableRecord):
            roles[record.role] += 1
        elif isinstance(record, DataElementRecord):
            assert record.retired == (record.element_n % 50 == 0)
    seconds = time.perf_counter() - started
    peak = _peak_rss_bytes()
    print(
        f"\nslow test: fixture {size_mb:.1f} MB; pass 1 (collect_anchors) {pass1:.1f} s for "
        f"{anchors} anchors; pass 2 (extract_part) {seconds:.1f} s; peak RSS "
        f"{(peak or 0) / 2**20:.0f} MiB; {dict(counted)}; tables by role {dict(roles)}",
        end="",
    )
    assert anchors == expected["anchors"]
    assert len(registry) == expected["anchors"]
    assert counted["PartRecord"] == 1
    assert counted["SectionRecord"] == expected["sections"]
    assert counted["TableRecord"] == expected["tables"]
    assert counted["DataElementRecord"] == SLOW_REGISTRY_ROWS
    assert counted["AnchorRecord"] == expected["anchors"]
    assert counted["WarningRecord"] == 0
    assert unresolved == 0
    assert roles["registry"] == 1
    assert roles["attribute"] == SLOW_CHAPTERS * SLOW_SECTIONS
    assert roles["generic"] == expected["tables"] - 1 - SLOW_CHAPTERS * SLOW_SECTIONS
    assert sum(roles.values()) == expected["tables"]
    assert seconds + pass1 < SLOW_TIME_LIMIT, f"the full stream took {seconds + pass1:.1f} s"
