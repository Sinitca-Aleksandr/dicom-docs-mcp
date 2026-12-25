"""Unit tests of the It6 semantics of ``dicom_docs_mcp.docbook``: usages, includes, IODs,
SOP classes, UIDs, context groups and codes, and the roles that decide them.

The ``mini_*.xml`` fixtures under ``tests/fixtures/docbook`` are synthetic DocBook 5 files
modelled on the markup facts of plan §2.1 and on the shapes the census found in the 2026e
source; every document written inline follows the same model. All text in them is invented,
except the captions, section titles and part titles the plan itself quotes as examples, the
tag numbers, keywords, header labels and UIDs of the standard.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence
from pathlib import Path
from typing import Final

import lxml.etree as etree
import pytest

import dicom_docs_mcp.docbook as package
import dicom_docs_mcp.docbook.records as records_module
from dicom_docs_mcp.docbook.anchors import AnchorLinkResolver, AnchorRegistry, collect_anchors
from dicom_docs_mcp.docbook.extract import extract_part
from dicom_docs_mcp.docbook.records import (
    CodeRecord,
    ContextGroupRecord,
    IncludeRecord,
    IodModuleRecord,
    IodRecord,
    PlaceholderElementRecord,
    Record,
    SectionRecord,
    SopClassRecord,
    TableRecord,
    UidRecord,
    UsageRecord,
    WarningRecord,
)
from dicom_docs_mcp.docbook.render import render_cell
from dicom_docs_mcp.docbook.roles import (
    cid_of,
    classify_table,
    is_placeholder_tag,
    section_role_of,
    table_owner,
)
from dicom_docs_mcp.docbook.tables import Table, parse_table
from dicom_docs_mcp.docbook.xmlutil import make_parser

FIXTURES: Final = Path(__file__).resolve().parents[2] / "fixtures" / "docbook"
USAGES: Final = FIXTURES / "mini_usages.xml"
IODS: Final = FIXTURES / "mini_iods.xml"
SOP_CLASSES: Final = FIXTURES / "mini_sop_classes.xml"
UIDS: Final = FIXTURES / "mini_uids.xml"
CID: Final = FIXTURES / "mini_cid.xml"
NS: Final = "http://docbook.org/ns/docbook"
BASE: Final = "https://example.invalid/output/html"
REGISTRY_HEAD: Final[tuple[str, ...]] = ("Tag", "Name", "Keyword", "VR", "VM", "")
ROW: Final[tuple[str, ...]] = ("(0099,0002)", "Invented Name", "InventedName", "LO", "1", "")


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


def _warnings(records: list[Record]) -> list[WarningRecord]:
    return _of(records, WarningRecord)


def _roles(records: list[Record]) -> dict[str, str]:
    """Return ``{section_id: role}`` of every section record."""
    return {section.section_id: section.role for section in _sections(records)}


SUBTITLE: Final = "DICOM PS3.99 2026z - Synthetic"


def _document(body: str, attributes: str = ' label="PS3.99" xml:id="PS3.99"') -> str:
    """Return a small DocBook document around ``body``."""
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
    path = tmp_path / "part.xml"
    path.write_text(_document(body, attributes), encoding="utf-8")
    registry = AnchorRegistry()
    collect_anchors(path, part, registry)
    return list(extract_part(path, part, AnchorLinkResolver(registry, part, BASE)))


def _chapter(
    inner: str, xml_id: str = "chapter_6", label: str = "6", title: str = "Invented"
) -> str:
    """Return a chapter with a title around ``inner``."""
    return f'<chapter xml:id="{xml_id}" label="{label}"><title>{title}</title>{inner}</chapter>'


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


def _table(inner: str, attributes: str = "") -> Table:
    """Return the parsed table of ``<table attributes>inner</table>``."""
    source = f'<root xmlns="{NS}"><table {attributes}>{inner}</table></root>'
    return parse_table(etree.fromstring(source.encode(), make_parser())[0])


def _generic_table(header: Sequence[str], rows: Sequence[str]) -> Table:
    """Return a table with the header ``header`` and the body rows ``rows``."""
    return _table(_head(*header) + "<tbody>" + "".join(rows) + "</tbody>")


def _iod_table(caption: str, header: Sequence[str], rows: Sequence[str]) -> Table:
    """Return a captioned table with the header ``header`` and the body rows ``rows``."""
    return _table(
        f"<caption>{caption}</caption>" + _head(*header) + "<tbody>" + "".join(rows) + "</tbody>"
    )


def _registry_table(rows: str, xml_id: str = "table_6-1", head: str = "") -> str:
    """Return a registry-shaped table (chapter label 6 is added by :func:`_chapter`)."""
    head_row = head or _head(*REGISTRY_HEAD)
    return (
        f'<table xml:id="{xml_id}" label="6-1"><caption>Invented Registry</caption>'
        f"{head_row}<tbody>{rows}</tbody></table>"
    )


# --- the usages fixture ---------------------------------------------------------------------------


def test_usages_fixture_macro_and_module_tables_give_usages_and_an_include() -> None:
    records = _extract(USAGES, "PS3.03")
    usages = _of(records, UsageRecord)
    assert [
        (
            u.section_id,
            u.table_id,
            u.row_ord,
            u.owner_kind,
            u.owner_name,
            u.tag_int,
            u.name,
            u.type_code,
            u.description_md,
        )
        for u in usages
    ] == [
        (
            "sect_10.1",
            "table_10-1",
            0,
            "macro",
            "Person Identification Macro",
            0x00100010,
            "Invented Patient Name",
            "1",
            "An invented description of the name.",
        ),
        (
            "sect_10.1",
            "table_10-1",
            1,
            "macro",
            "Person Identification Macro",
            0x00100020,
            "Invented Patient ID",
            "2",
            "",
        ),
        (
            "sect_C.7.6.2",
            "table_C.7-10",
            0,
            "module",
            "Image Plane Module",
            0x00280030,
            "Invented Pixel Spacing",
            "1",
            "An invented description of the spacing.",
        ),
    ]
    assert all(u.part == "PS3.03" and u.anchor_id == u.table_id for u in usages)
    includes = _of(records, IncludeRecord)
    assert [(i.part, i.parent_kind, i.parent_section_id, i.target_id) for i in includes] == [
        ("PS3.03", "macro", "sect_10.1", "table_C.7-10")
    ]
    assert _roles(records) == {
        "chapter_10": "",
        "sect_10.1": "macro",
        "chapter_C": "",
        "sect_C.7.6.2": "module",
    }
    assert _warnings(records) == []


def test_attribute_table_outside_a_module_section_is_owned_by_other(tmp_path: Path) -> None:
    table = (
        '<table xml:id="t" label="1-1"><caption>Invented Attributes</caption>'
        "<thead><tr><th><para>Attribute Name</para></th><th><para>Tag</para></th>"
        "<th><para>Type</para></th><th><para>Attribute Description</para></th></tr></thead>"
        "<tbody><tr><td><para>Invented Name</para></td><td><para>(0010,0010)</para></td>"
        "<td><para>1</para></td><td><para>d</para></td></tr></tbody></table>"
    )
    records = _stream(tmp_path, "<title>T</title>" + _chapter(table, label="1"))
    usages = _of(records, UsageRecord)
    assert [(u.owner_kind, u.owner_name, u.tag_int) for u in usages] == [("other", "", 0x00100010)]
    assert _roles(records) == {"chapter_6": ""}
    assert _warnings(records) == []


def test_include_row_without_a_reference_gives_no_include(tmp_path: Path) -> None:
    table = (
        '<table xml:id="t" label="10-1"><caption>Invented Macro Attributes</caption>'
        "<thead><tr><th><para>Attribute Name</para></th><th><para>Tag</para></th></tr></thead>"
        "<tbody>"
        "<tr><td><para>N</para></td><td><para>(0010,0010)</para></td></tr>"
        '<tr><td colspan="2"><para>&gt;Include no reference here</para></td></tr>'
        "</tbody></table>"
    )
    records = _stream(tmp_path, "<title>T</title>" + _chapter(table, label="1"))
    assert _of(records, IncludeRecord) == []
    assert len(_of(records, UsageRecord)) == 1
    assert _roles(records) == {"chapter_6": "macro"}


def test_usage_row_ord_counts_rows_without_a_parsable_tag(tmp_path: Path) -> None:
    rows = _row("N", "(0010,0010)") + _row("No tag here", "not a tag") + _row("N2", "(0010,0020)")
    table = (
        '<table xml:id="t" label="1-1"><caption>Invented Attributes</caption>'
        f"{_head('Attribute Name', 'Tag')}<tbody>{rows}</tbody></table>"
    )
    records = _stream(tmp_path, "<title>T</title>" + _chapter(table, label="1"))
    usages = _of(records, UsageRecord)
    assert [u.row_ord for u in usages] == [0, 2]
    assert _warnings(records) == []


def test_tag_cell_with_a_tag_plus_words_gives_one_usage_of_the_right_owner(
    tmp_path: Path,
) -> None:
    table = (
        '<table xml:id="t" label="C.7-1"><caption>Invented Module Attributes</caption>'
        f"{_head('Attribute Name', 'Tag', 'Type', 'Attribute Description')}"
        "<tbody>"
        + _row("Invented Attribute", "(0008,1140) Referenced SOP Class", "1", "An invented note")
        + "</tbody></table>"
    )
    records = _stream(tmp_path, "<title>T</title>" + _chapter(table, label="C.7"), part="PS3.03")
    usages = _of(records, UsageRecord)
    assert [(u.owner_kind, u.owner_name, u.tag_int, u.row_ord) for u in usages] == [
        ("module", "Invented Module", 0x00081140, 0)
    ]
    assert _warnings(records) == []


def test_range_tag_cell_gives_one_usage_for_the_start_of_the_range(tmp_path: Path) -> None:
    table = (
        '<table xml:id="t" label="1-1"><caption>Invented Attributes</caption>'
        f"{_head('Attribute Name', 'Tag')}"
        "<tbody>" + _row("Invented Attribute", "(6000,3000)-(6000,3002)") + "</tbody></table>"
    )
    records = _stream(tmp_path, "<title>T</title>" + _chapter(table, label="1"))
    usages = _of(records, UsageRecord)
    assert [(u.tag_int, u.row_ord) for u in usages] == [(0x60003000, 0)]
    assert _warnings(records) == []


def test_tag_cell_with_two_tags_gives_two_usages_sharing_the_row(tmp_path: Path) -> None:
    table = (
        '<table xml:id="t" label="1-1"><caption>Invented Attributes</caption>'
        f"{_head('Attribute Name', 'Tag')}"
        "<tbody>" + _row("Invented Attribute", "(0028,0010), (0028,0008)") + "</tbody></table>"
    )
    records = _stream(tmp_path, "<title>T</title>" + _chapter(table, label="1"))
    usages = _of(records, UsageRecord)
    assert [(u.tag_int, u.row_ord) for u in usages] == [(0x00280010, 0), (0x00280008, 0)]
    assert _warnings(records) == []


def test_tag_cell_with_a_tag_plus_a_note_gives_one_usage(tmp_path: Path) -> None:
    table = (
        '<table xml:id="t" label="1-1"><caption>Invented Attributes</caption>'
        f"{_head('Attribute Name', 'Tag')}"
        "<tbody>"
        + _row("Invented Attribute", "(0010,0010) The patient's full name")
        + "</tbody></table>"
    )
    records = _stream(tmp_path, "<title>T</title>" + _chapter(table, label="1"))
    usages = _of(records, UsageRecord)
    assert [(u.tag_int, u.row_ord) for u in usages] == [(0x00100010, 0)]
    assert _warnings(records) == []


def test_attribute_description_falls_back_to_the_remaining_cells(tmp_path: Path) -> None:
    table = (
        '<table xml:id="t" label="1-1"><caption>Invented Attributes</caption>'
        f"{_head('Tag', 'VR', 'Value Length', 'Value')}"
        "<tbody><tr><td><para>(0010,0010)</para></td><td><para>LO</para></td>"
        "<td><para>6</para></td><td><para>ABCDEF</para></td></tr></tbody></table>"
    )
    records = _stream(tmp_path, "<title>T</title>" + _chapter(table, label="1"))
    usages = _of(records, UsageRecord)
    assert [(u.name, u.type_code, u.description_md) for u in usages] == [
        ("", "", "LO · 6 · ABCDEF")
    ]


# --- the IODs fixture ----------------------------------------------------------------------------


def test_iods_fixture_gives_iods_and_modules() -> None:
    records = _extract(IODS, "PS3.03")
    iods = _of(records, IodRecord)
    assert [(i.part, i.name, i.title, i.section_id) for i in iods] == [
        ("PS3.03", "CT Image", "CT Image IOD Modules", "sect_A.3.3"),
        (
            "PS3.03",
            "Transformation of Invented SR",
            "Transformation of Invented SR IOD Modules",
            "sect_A.9.1",
        ),
    ]
    modules = _of(records, IodModuleRecord)
    assert [
        (m.iod_name, m.ie, m.module_name, m.usage, m.reference_id, m.reference_targetdoc)
        for m in modules
    ] == [
        ("CT Image", "Invented Patient", "Invented Patient Module", "M", "sect_C.1.1", ""),
        (
            "CT Image",
            "Invented Patient",
            "Invented General Equipment Module",
            "M",
            "sect_C.1.2",
            "",
        ),
        ("CT Image", "Invented Patient", "Invented Image Pixel Module", "U", "sect_C.1.3", ""),
        (
            "Transformation of Invented SR",
            "Invented Source",
            "Invented Text Module",
            "M",
            "sect_C.2.1",
            "",
        ),
        (
            "Transformation of Invented SR",
            "Invented Source",
            "Invented Wrapped Text Module",
            "U",
            "",
            "PS3.3",
        ),
    ]
    assert all(m.part == "PS3.03" for m in modules)
    roles = _roles(records)
    assert roles["sect_A.3.3"] == "iod" and roles["sect_A.9.1"] == "iod"
    assert roles["sect_A.3"] == "" and roles["sect_A.9"] == "" and roles["chapter_A"] == ""
    assert _warnings(records) == []


def test_iod_row_without_a_module_gives_a_warning(tmp_path: Path) -> None:
    table = (
        '<table xml:id="t" label="A.3-1"><caption>Invented IOD Modules</caption>'
        f"{_head('IE', 'Module', 'Reference', 'Usage')}"
        "<tbody><tr><td><para>Invented IE</para></td><td/>"
        "<td><para><xref linkend='sect_C'/></para></td><td><para>M</para></td></tr></tbody></table>"
    )
    records = _stream(tmp_path, "<title>T</title>" + _chapter(table, label="A"))
    assert _of(records, IodModuleRecord) == []
    assert [w.message for w in _warnings(records)] == [
        "iod_modules table t: grid row 2 has no information element or no module; "
        "the row was skipped"
    ]
    iods = _of(records, IodRecord)
    assert [(i.name, i.title) for i in iods] == [("Invented", "Invented")]


def test_iod_row_with_an_olink_reference_gives_the_targetdoc(tmp_path: Path) -> None:
    table = (
        '<table xml:id="t" label="A.3-1"><caption>Invented IOD Modules</caption>'
        f"{_head('IE', 'Module', 'Reference', 'Usage')}"
        "<tbody><tr><td><para>IE1</para></td><td><para>M1</para></td>"
        "<td><para><olink targetdoc='PS3.3' targetptr='sect_C.2.2'/></para></td>"
        "<td><para>U</para></td></tr></tbody></table>"
    )
    records = _stream(tmp_path, "<title>T</title>" + _chapter(table, label="A"), part="PS3.21")
    modules = _of(records, IodModuleRecord)
    assert [(m.reference_id, m.reference_targetdoc) for m in modules] == [("", "PS3.3")]
    assert _warnings(records) == []


def test_iod_row_with_a_text_only_reference_cell_warns(tmp_path: Path) -> None:
    table = (
        '<table xml:id="t" label="A.3-1"><caption>Invented IOD Modules</caption>'
        f"{_head('IE', 'Module', 'Reference', 'Usage')}"
        "<tbody><tr><td><para>IE1</para></td><td><para>M1</para></td>"
        "<td><para>An invented prose reference</para></td>"
        "<td><para>M</para></td></tr></tbody></table>"
    )
    records = _stream(tmp_path, "<title>T</title>" + _chapter(table, label="A"))
    modules = _of(records, IodModuleRecord)
    assert [(m.reference_id, m.reference_targetdoc) for m in modules] == [("", "")]
    assert [w.message for w in _warnings(records)] == [
        "iod_modules table t: grid row 2 has a Reference cell that holds neither an xref nor "
        "an olink; the reference is empty"
    ]


def test_iod_row_with_a_direct_olink_child_gives_the_targetdoc(tmp_path: Path) -> None:
    table = (
        '<table xml:id="t" label="A.3-1"><caption>Invented IOD Modules</caption>'
        f"{_head('IE', 'Module', 'Reference', 'Usage')}"
        "<tbody><tr><td><para>IE1</para></td><td><para>M1</para></td>"
        "<td><olink targetdoc='PS3.3' targetptr='sect_A.3'/></td>"
        "<td><para>M</para></td></tr></tbody></table>"
    )
    records = _stream(tmp_path, "<title>T</title>" + _chapter(table, label="A"), part="PS3.21")
    modules = _of(records, IodModuleRecord)
    assert [(m.reference_id, m.reference_targetdoc) for m in modules] == [("", "PS3.3")]
    assert _warnings(records) == []


def test_iod_row_with_a_direct_xref_child_gives_the_reference_id(tmp_path: Path) -> None:
    table = (
        '<table xml:id="t" label="A.3-1"><caption>Invented IOD Modules</caption>'
        f"{_head('IE', 'Module', 'Reference', 'Usage')}"
        "<tbody><tr><td><para>IE1</para></td><td><para>M1</para></td>"
        "<td><xref linkend='sect_C.1'/></td>"
        "<td><para>M</para></td></tr></tbody></table>"
    )
    records = _stream(tmp_path, "<title>T</title>" + _chapter(table, label="A"), part="PS3.03")
    modules = _of(records, IodModuleRecord)
    assert [(m.reference_id, m.reference_targetdoc) for m in modules] == [("sect_C.1", "")]
    assert _warnings(records) == []


def test_direct_olink_child_renders_with_the_resolver() -> None:
    inner = (
        f"{_head('IE', 'Module', 'Reference', 'Usage')}"
        "<tbody><tr><td><para>IE1</para></td><td><para>M1</para></td>"
        "<td><olink targetdoc='PS3.3' targetptr='sect_A.3'/></td>"
        "<td><para>M</para></td></tr></tbody>"
    )
    cell = _table(inner).rows[1][2]
    resolver = AnchorLinkResolver(AnchorRegistry(), "PS3.21", BASE)
    assert "PS3.3" in render_cell(cell, resolver)


def test_olink_without_a_targetptr_renders_as_its_targetdoc() -> None:
    inner = (
        f"{_head('IE', 'Module', 'Reference', 'Usage')}"
        "<tbody><tr><td><para>IE1</para></td><td><para>M1</para></td>"
        "<td><olink targetdoc='PS3.3'/></td>"
        "<td><para>M</para></td></tr></tbody>"
    )
    cell = _table(inner).rows[1][2]
    resolver = AnchorLinkResolver(AnchorRegistry(), "PS3.21", BASE)
    assert render_cell(cell, resolver).strip() == "PS3.3"


# --- the SOP classes fixture ---------------------------------------------------------------------


def test_sop_classes_fixture_gives_sop_classes_with_their_iod() -> None:
    records = _extract(SOP_CLASSES, "PS3.04")
    classes = _of(records, SopClassRecord)
    assert [(c.part, c.section_id, c.uid, c.name, c.iod_section_id) for c in classes] == [
        ("PS3.04", "sect_B.5", "1.2.840.10008.1.1", "Invented Verification SOP Class", "sect_A.3"),
        (
            "PS3.04",
            "sect_B.5",
            "1.2.840.10008.5.1.4.1.1.1",
            "Invented CT Image Storage",
            "sect_A.3",
        ),
        (
            "PS3.04",
            "sect_B.5",
            "1.2.840.10008.5.1.4.1.1.2",
            "Invented Ultrasound Image Storage",
            "",
        ),
    ]
    assert _roles(records) == {"chapter_B": "", "sect_B.5": "sop_class_group"}
    assert _warnings(records) == []


# --- the UIDs fixture ----------------------------------------------------------------------------


def test_uids_fixture_gives_uid_records_and_warnings_for_malformed_values() -> None:
    records = _extract(UIDS, "PS3.06")
    uids = _of(records, UidRecord)
    assert [
        (u.part, u.section_id, u.table_id, u.anchor_id, u.uid, u.name, u.uid_type) for u in uids
    ] == [
        (
            "PS3.06",
            "sect_A.1",
            "table_A.1-1",
            "table_A.1-1",
            "1.2.840.10008.1.1",
            "Invented Verification",
            "SOP Class UID",
        ),
        (
            "PS3.06",
            "sect_A.1",
            "table_A.1-1",
            "para_uid_ct",
            "1.2.840.10008.5.1.4.1.1.1",
            "Invented CT Image Storage",
            "SOP Class UID",
        ),
        (
            "PS3.06",
            "sect_A.1",
            "table_A.1-2",
            "table_A.1-2",
            "1.2.840.10008.1.2.1",
            "Invented Alpha",
            "",
        ),
        (
            "PS3.06",
            "sect_A.1",
            "table_A.1-2",
            "table_A.1-2",
            "1.2.840.10008.1.2.2",
            "Invented Beta",
            "",
        ),
    ]
    warnings = _warnings(records)
    assert len(warnings) == 2
    assert all("no valid UID" in w.message for w in warnings)
    joined = " ".join(w.message for w in warnings)
    assert "not-a-uid" not in joined
    assert "1.2.840.10008..1" not in joined
    assert _roles(records) == {"chapter_A": "", "sect_A.1": ""}


# --- the CID fixture ------------------------------------------------------------------------------


def test_cid_fixture_gives_a_context_group_and_codes() -> None:
    records = _extract(CID, "PS3.16")
    groups = _of(records, ContextGroupRecord)
    assert len(groups) == 1
    section = next(s for s in _sections(records) if s.section_id == "sect_CID_29")
    assert groups[0] == ContextGroupRecord(
        "PS3.16",
        "CID 29",
        "Acquisition Modality",
        "1.2.840.10008.6.29",
        "InventedAcquisitionModality",
        "sect_CID_29",
        section.text_md,
    )
    codes = _of(records, CodeRecord)
    assert [(c.part, c.cid, c.code_value, c.scheme, c.meaning, c.retired) for c in codes] == [
        ("PS3.16", "CID 29", "110123", "DCM", "An invented meaning one", False),
        ("PS3.16", "CID 29", "110124", "DCM", "An invented meaning two (retired)", True),
        ("PS3.16", "CID 29", "110125", "SCT", "An invented meaning three", False),
    ]
    includes = _of(records, IncludeRecord)
    assert [(i.part, i.parent_kind, i.parent_section_id, i.target_id) for i in includes] == [
        ("PS3.16", "other", "sect_CID_29", "sect_CID_4030")
    ]
    assert _roles(records) == {"chapter_6": "", "sect_CID_29": "context_group"}
    assert _warnings(records) == []


def test_cid_section_without_a_codes_table_still_gives_a_context_group(tmp_path: Path) -> None:
    body = (
        '<section label="CID 99" status="3" xml:id="sect_CID_99">'
        "<title>Invented Retired Group</title>"
        "<variablelist>"
        "<varlistentry><term><para>UID:</para></term>"
        "<listitem><para>1.2.840.10008.6.9.99</para></listitem></varlistentry>"
        "<varlistentry><term><para>Keyword:</para></term>"
        "<listitem><para>InventedRetiredGroup</para></listitem></varlistentry>"
        "</variablelist>"
        "<para>A retired group with no code table.</para>"
        "</section>"
    )
    records = _stream(tmp_path, "<title>T</title>" + _chapter(body, label="6"))
    groups = _of(records, ContextGroupRecord)
    assert [(g.part, g.cid, g.title, g.uid, g.keyword, g.section_id) for g in groups] == [
        (
            "PS3.06",
            "CID 99",
            "Invented Retired Group",
            "1.2.840.10008.6.9.99",
            "InventedRetiredGroup",
            "sect_CID_99",
        )
    ]
    assert _of(records, CodeRecord) == []
    assert _roles(records)["sect_CID_99"] == "context_group"
    assert _warnings(records) == []


# --- classify_table: the new roles ----------------------------------------------------------------


def test_classify_table_registry_still_wins_in_a_cid_section() -> None:
    table = _generic_table(REGISTRY_HEAD[:5], [_row(*ROW[:5])])
    assert classify_table(table, "6", "PS3.06", "sect_CID_1") == "registry"


def test_classify_table_iod_modules() -> None:
    rows = [_row("a", "b", "c", "d")]
    table = _iod_table("Invented IOD Modules", ("IE", "Module", "Reference", "Usage"), rows)
    assert classify_table(table, "A", "PS3.03") == "iod_modules"
    wide = _iod_table(
        "Invented IOD Modules",
        ("IE", "Module", "Reference", "Usage", "Transformation"),
        rows + [_row("e", "f", "g", "h", "i")],
    )
    assert classify_table(wide, "A", "PS3.21") == "iod_modules"
    partial = _iod_table("Invented IOD Modules", ("IE", "Module", "Reference"), rows)
    assert classify_table(partial, "A", "PS3.03") == "generic"
    plain = _iod_table("Invented Modules", ("IE", "Module", "Reference", "Usage"), rows)
    assert classify_table(plain, "A", "PS3.03") == "generic"


def test_classify_table_sop_class() -> None:
    rows = [_row("a", "b", "c", "d")]
    table = _generic_table(
        ("SOP Class Name", "SOP Class UID", "IOD Specification", "Specialization"), rows
    )
    assert classify_table(table, "B.5", "PS3.04") == "sop_class"
    partial = _generic_table(("SOP Class Name", "Other"), rows)
    assert classify_table(partial, "B.5", "PS3.04") == "generic"


def test_classify_table_uid() -> None:
    headed = _generic_table(("UID Value", "UID Name", "UID Type"), [_row("1.2.3", "N", "T")])
    assert classify_table(headed, "A", "PS3.06") == "uid"
    fallback = _generic_table(("A", "B"), [_row("x", "1.2.840.10008.1.1")] * 3)
    assert classify_table(fallback, "A", "PS3.06") == "uid"
    weak = _generic_table(("A", "B"), [_row("x", "1.2.3")] + [_row("x", "y")] * 3)
    assert classify_table(weak, "A", "PS3.06") == "generic"
    mixed = _generic_table(
        ("A", "B", "C"), [_row("a", "(0010,0010)", "1.2.3")] * 5 + [_row("a", "b", "c")] * 5
    )
    assert classify_table(mixed, "A", "PS3.06") == "attribute"


def test_node_header_column_stays_generic() -> None:
    rows = [_row("1.2.3", "Meaning one"), _row("1.2.4", "Meaning two")]
    table = _generic_table(("Node", "Code Meaning of Concept Name", "TID"), rows)
    assert classify_table(table, "A.5", "PS3.17") == "generic"


def test_header_containing_the_word_node_stays_generic() -> None:
    rows = [_row("1.2.3", "x"), _row("1.2.4", "y")]
    table = _generic_table(("Node Number", "Value"), rows)
    assert classify_table(table, "A", "PS3.17") == "generic"


def test_neutral_header_uid_column_still_matches() -> None:
    rows = [_row("1.2.840.10008.1.1", "N"), _row("1.2.840.10008.1.2", "M")]
    table = _generic_table(("Value", "Note"), rows)
    assert classify_table(table, "A", "PS3.06") == "uid"


def test_classify_table_codes() -> None:
    rows = [_row("DCM", "110123", "Meaning")]
    table = _generic_table(("Coding Scheme Designator", "Code Value", "Code Meaning"), rows)
    assert classify_table(table, "CID 29", "PS3.16", "sect_CID_29") == "codes"
    assert classify_table(table, "CID 29", "PS3.16", "sect_29") == "generic"
    plain = _generic_table(("Scheme", "Meaning"), [_row("a", "b")])
    assert classify_table(plain, "CID 29", "PS3.16", "sect_CID_29") == "generic"


def test_classify_table_attribute_still_wins_in_a_cid_section() -> None:
    table = _generic_table(("Tag", "Name"), [_row("(0010,0010)", "N")])
    assert classify_table(table, "CID 29", "PS3.16", "sect_CID_29") == "attribute"


# --- the pure helpers -----------------------------------------------------------------------------


def test_table_owner_reads_module_and_macro_from_the_caption() -> None:
    assert table_owner("Image Plane Module Attributes") == ("module", "Image Plane Module")
    assert table_owner("Person Identification Macro Attributes") == (
        "macro",
        "Person Identification Macro",
    )
    assert table_owner("Sample Frame Content Macro Attributes") == (
        "macro",
        "Sample Frame Content Macro",
    )
    assert table_owner("  Image Plane Module Attributes  ") == ("module", "Image Plane Module")
    assert table_owner("Invented Attributes") == ("other", "")
    assert table_owner("") == ("other", "")


def test_section_role_of_takes_the_first_role_giving_table() -> None:
    assert section_role_of("sect_x", [("attribute", "Image Plane Module Attributes")]) == "module"
    assert section_role_of("sect_x", [("attribute", "Person Identification Macro Attributes")]) == (
        "macro"
    )
    assert (
        section_role_of(
            "sect_x",
            [("attribute", "Invented Attributes"), ("iod_modules", "CT Image IOD Modules")],
        )
        == "iod"
    )
    assert section_role_of("sect_x", [("sop_class", "Standard SOP Classes")]) == "sop_class_group"
    assert section_role_of("sect_CID_29", [("codes", "Acquisition Modality")]) == "context_group"
    assert section_role_of("sect_x", [("generic", "Whatever"), ("registry", "Registry")]) == ""
    assert section_role_of("sect_x", [("attribute", "Invented Attributes")]) == ""
    assert section_role_of("sect_x", []) == ""


def test_cid_of() -> None:
    assert cid_of("sect_CID_29") == "CID 29"
    assert cid_of("sect_CID_4030") == "CID 4030"
    assert cid_of("sect_29") == ""
    assert cid_of("auto_3") == ""
    assert cid_of("") == ""


def test_is_placeholder_tag() -> None:
    assert is_placeholder_tag("(50xx,xxxx)") is True
    assert is_placeholder_tag("(0010,xx10)") is True
    assert is_placeholder_tag("(50XX,XXXX)") is True
    assert is_placeholder_tag("(0010,0010)") is False
    assert is_placeholder_tag("(0010,zz10)") is False
    assert is_placeholder_tag("not a tag") is False
    assert is_placeholder_tag("") is False


def test_registry_placeholder_and_unparsable_rows(tmp_path: Path) -> None:
    rows = _row("(50xx,xxxx)", "A", "K", "LO", "1") + _row("(0010,zz10)", "B", "K2", "CS", "1")
    records = _stream(tmp_path, "<title>T</title>" + _chapter(_registry_table(rows)))
    placeholders = _of(records, PlaceholderElementRecord)
    assert [
        (p.part, p.section_id, p.anchor_id, p.tag_str, p.name, p.keyword, p.vr, p.vm, p.registry)
        for p in placeholders
    ] == [("PS3.06", "chapter_6", "table_6-1", "(50xx,xxxx)", "A", "K", "LO", "1", "data")]
    assert [w.message for w in _warnings(records)] == [
        "registry table table_6-1: grid row 3 holds no parsable tag in its first non-empty "
        "cell; the row was skipped"
    ]


# --- records and re-exports -----------------------------------------------------------------------


def test_it6_records_are_frozen_slotted_values() -> None:
    records: list[Record] = [
        PlaceholderElementRecord("PS3.06", "c", "t", "(50xx,xxxx)", "N", "K", "LO", "1", "data"),
        UsageRecord("PS3.03", "s", "t", "tb", 0, "module", "M Module", 1, "N", "1", "d"),
        IncludeRecord("PS3.03", "macro", "s", "tb"),
        IodRecord("PS3.03", "CT Image", "T", "s"),
        IodModuleRecord("PS3.03", "CT Image", "IE", "Module", "M", "sect_C", ""),
        SopClassRecord("PS3.04", "s", "1.2.3", "N", "sect_A"),
        UidRecord("PS3.06", "s", "t", "a", "1.2.3", "N", "T"),
        ContextGroupRecord("PS3.16", "CID 29", "T", "1.2.3", "K", "s", "d"),
        CodeRecord("PS3.16", "CID 29", "110123", "DCM", "M", False),
    ]
    for record in records:
        assert dataclasses.is_dataclass(record)
        assert not hasattr(record, "__dict__")
        with pytest.raises(dataclasses.FrozenInstanceError):
            record.part = "x"  # type: ignore[misc]
        assert record == record
        assert hash(record) == hash(record)


def test_package_re_exports_the_it6_records_and_roles() -> None:
    for name in (
        "PlaceholderElementRecord",
        "UsageRecord",
        "IncludeRecord",
        "IodRecord",
        "IodModuleRecord",
        "SopClassRecord",
        "UidRecord",
        "ContextGroupRecord",
        "CodeRecord",
    ):
        assert getattr(package, name) is getattr(records_module, name), name
    for name in (
        "cid_of",
        "is_placeholder_tag",
        "section_role_of",
        "table_owner",
        "tag_column",
        "uid_column",
    ):
        assert name in package.__all__, name
        assert hasattr(package, name), name


# --- shapes of the real source --------------------------------------------------------------


def test_tag_column_last_reads_the_name_from_the_column_before_it(tmp_path: Path) -> None:
    table = (
        '<table xml:id="t" label="1-1"><caption>Invented Attributes</caption>'
        f"{_head('Attribute Name', 'Type', 'Tag')}"
        f"<tbody>{_row('Invented Name', '1', '(0010,0010)')}</tbody></table>"
    )
    records = _stream(tmp_path, "<title>T</title>" + _chapter(table, label="1"), part="PS3.03")
    usages = _of(records, UsageRecord)
    assert [(u.name, u.type_code, u.tag_int) for u in usages] == [("1", "1", 0x00100010)]
    assert _warnings(records) == []


def test_rowspan_attribute_cell_repeats_into_the_covered_row(tmp_path: Path) -> None:
    table = (
        '<table xml:id="t" label="1-1"><caption>Invented Module Attributes</caption>'
        f"{_head('Attribute Name', 'Tag', 'Type', 'Attribute Description')}"
        "<tbody>"
        "<tr><td><para>N1</para></td><td><para>(0010,0010)</para></td>"
        '<td rowspan="2"><para>1</para></td><td><para>D1</para></td></tr>'
        "<tr><td><para>N2</para></td><td><para>(0010,0020)</para></td>"
        "<td><para>D2</para></td></tr>"
        "</tbody></table>"
    )
    records = _stream(tmp_path, "<title>T</title>" + _chapter(table, label="1"), part="PS3.03")
    usages = _of(records, UsageRecord)
    assert [(u.name, u.type_code, u.description_md) for u in usages] == [
        ("N1", "1", "D1"),
        ("N2", "1", "D2"),
    ]


def test_iod_table_tfoot_row_gives_a_module_record(tmp_path: Path) -> None:
    table = (
        '<table xml:id="t" label="A.1-1"><caption>Invented IOD Modules</caption>'
        f"{_head('IE', 'Module', 'Reference', 'Usage')}"
        "<tbody>"
        "<tr><td><para>IE1</para></td><td><para>M1</para></td>"
        "<td><para><xref linkend='sect_C.1'/></para></td><td><para>M</para></td></tr>"
        "</tbody>"
        "<tfoot>"
        "<tr><td><para>IE2</para></td><td><para>M2</para></td>"
        "<td><para><xref linkend='sect_C.2'/></para></td><td><para>U</para></td></tr>"
        "</tfoot></table>"
    )
    records = _stream(tmp_path, "<title>T</title>" + _chapter(table, label="A"), part="PS3.03")
    modules = _of(records, IodModuleRecord)
    assert [(m.ie, m.module_name, m.reference_id) for m in modules] == [
        ("IE1", "M1", "sect_C.1"),
        ("IE2", "M2", "sect_C.2"),
    ]


def test_cid_term_wrapped_in_a_link_still_names_the_uid(tmp_path: Path) -> None:
    body = (
        '<section label="CID 7" xml:id="sect_CID_7"><title>Invented Group</title>'
        "<variablelist>"
        "<varlistentry><term><para><link linkend='x'>UID</link>:</para></term>"
        "<listitem><para>1.2.840.10008.7</para></listitem></varlistentry>"
        "<varlistentry><term><para>Keyword:</para></term>"
        "<listitem><para>InventedGroup</para></listitem></varlistentry>"
        "</variablelist></section>"
    )
    records = _stream(tmp_path, "<title>T</title>" + _chapter(body, label="6"), part="PS3.16")
    groups = _of(records, ContextGroupRecord)
    assert [(g.cid, g.uid, g.keyword) for g in groups] == [
        ("CID 7", "1.2.840.10008.7", "InventedGroup")
    ]


def test_code_row_without_a_code_value_is_skipped(tmp_path: Path) -> None:
    table = (
        '<table xml:id="t" label="CID 8-1"><caption>Invented Codes</caption>'
        f"{_head('Coding Scheme Designator', 'Code Value', 'Code Meaning')}"
        "<tbody>"
        + _row("DCM", "110123", "Meaning one")
        + _row("DCM", "", "Meaning two")
        + "</tbody></table>"
    )
    body = (
        '<section label="CID 8" xml:id="sect_CID_8"><title>Invented</title>' + table + "</section>"
    )
    records = _stream(tmp_path, "<title>T</title>" + _chapter(body, label="6"), part="PS3.16")
    codes = _of(records, CodeRecord)
    assert [(c.code_value, c.meaning) for c in codes] == [("110123", "Meaning one")]


def test_uid_header_column_keeps_every_dotted_shape(tmp_path: Path) -> None:
    table = (
        '<table xml:id="t" label="A-1"><caption>Invented UID Values</caption>'
        f"{_head('UID Value', 'UID Name')}"
        "<tbody>"
        + _row("1.2.3.4.5", "Five parts")
        + _row("1.2.3", "Two dots")
        + _row("0001.2", "One dot")
        + "</tbody></table>"
    )
    records = _stream(tmp_path, "<title>T</title>" + _chapter(table, label="A"))
    assert [u.uid for u in _of(records, UidRecord)] == ["1.2.3.4.5", "1.2.3", "0001.2"]
    assert _warnings(records) == []


def test_uid_row_with_an_empty_uid_cell_is_dropped_with_a_warning(tmp_path: Path) -> None:
    table = (
        '<table xml:id="t" label="A-1"><caption>Invented UID Values</caption>'
        f"{_head('UID Value', 'UID Name')}"
        "<tbody>" + _row("", "Invented Named") + "</tbody></table>"
    )
    records = _stream(tmp_path, "<title>T</title>" + _chapter(table, label="A"))
    assert _of(records, UidRecord) == []
    assert [w.message for w in _warnings(records)] == [
        "uid table t: grid row 2 holds no valid UID in its UID column; the row was skipped"
    ]


def test_one_dot_column_does_not_make_a_uid_table(tmp_path: Path) -> None:
    table = (
        '<table xml:id="t" label="A-1"><caption>Invented List</caption>'
        f"{_head('Name', 'Value')}"
        "<tbody>"
        + _row("A", "0001.2")
        + _row("B", "0001.2")
        + _row("C", "0001.2")
        + "</tbody></table>"
    )
    records = _stream(tmp_path, "<title>T</title>" + _chapter(table, label="A"))
    assert [t.role for t in _of(records, TableRecord)] == ["generic"]
    assert _of(records, UidRecord) == []


def test_two_dot_column_makes_a_uid_table(tmp_path: Path) -> None:
    table = (
        '<table xml:id="t" label="A-1"><caption>Invented List</caption>'
        f"{_head('Name', 'Value')}"
        "<tbody>"
        + _row("A", "1.2.3")
        + _row("B", "1.2.3")
        + _row("C", "1.2.3")
        + "</tbody></table>"
    )
    records = _stream(tmp_path, "<title>T</title>" + _chapter(table, label="A"))
    assert [t.role for t in _of(records, TableRecord)] == ["uid"]
    assert [u.uid for u in _of(records, UidRecord)] == ["1.2.3", "1.2.3", "1.2.3"]
    assert _warnings(records) == []


def test_empty_cells_do_not_break_a_complete_uid_column() -> None:
    table = _generic_table(
        ("Name", "Value"),
        [
            _row("A", "1.2.840.10008.1.1"),
            _row("B", ""),
            _row("C", "1.2.840.10008.1.2"),
        ],
    )
    assert classify_table(table, "A", "PS3.06") == "uid"


def test_tag_cell_with_non_hex_letters_warns_instead_of_recording(tmp_path: Path) -> None:
    rows = _row("(hhxx,hhhh)", "A", "K", "LO", "1")
    records = _stream(tmp_path, "<title>T</title>" + _chapter(_registry_table(rows)))
    assert _of(records, PlaceholderElementRecord) == []
    assert [w.message for w in _warnings(records)] == [
        "registry table table_6-1: grid row 2 holds no parsable tag in its first non-empty "
        "cell; the row was skipped"
    ]


def test_tables_without_an_xml_id_get_distinct_auto_ids(tmp_path: Path) -> None:
    shape = _head("Attribute Name", "Tag")
    first = (
        f'<informaltable label="x">{shape}<tbody>{_row("N", "(0010,0010)")}</tbody></informaltable>'
    )
    second = (
        f'<informaltable label="y">{shape}<tbody>{_row("N", "(0010,0020)")}</tbody></informaltable>'
    )
    records = _stream(tmp_path, "<title>T</title>" + _chapter(first + second, label="1"))
    assert [t.table_id for t in _of(records, TableRecord)] == ["auto_1", "auto_2"]
    assert [u.table_id for u in _of(records, UsageRecord)] == ["auto_1", "auto_2"]


def test_include_row_of_an_iod_table_gives_an_include_and_no_module(tmp_path: Path) -> None:
    table = (
        '<table xml:id="t" label="A.1-1"><caption>Invented IOD Modules</caption>'
        f"{_head('IE', 'Module', 'Reference', 'Usage')}"
        "<tbody>"
        "<tr><td><para>IE1</para></td><td><para>M1</para></td>"
        "<td><para><xref linkend='sect_C.1'/></para></td><td><para>M</para></td></tr>"
        '<tr><td colspan="4"><para>&gt;Include <xref linkend="table_8.8-1"/></para></td></tr>'
        "</tbody></table>"
    )
    records = _stream(tmp_path, "<title>T</title>" + _chapter(table, label="A"), part="PS3.03")
    assert [(i.parent_kind, i.target_id) for i in _of(records, IncludeRecord)] == [
        ("other", "table_8.8-1")
    ]
    assert [(m.ie, m.module_name) for m in _of(records, IodModuleRecord)] == [("IE1", "M1")]
