"""Unit tests of ``dicom_docs_mcp.docbook.roles``: part header, table roles, front matter.

Every table and section value is built inline and modelled on the markup facts of plan §2.1;
identifiers, tags and captions are invented, except the part titles the plan quotes as examples.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence
from typing import Final

import lxml.etree as etree
import pytest

from dicom_docs_mcp.docbook.reader import NodeInfo, SectionContent
from dicom_docs_mcp.docbook.records import TABLE_POINTER
from dicom_docs_mcp.docbook.roles import (
    REGISTRY_NAMES,
    TABLE_ROLES,
    PartHeader,
    classify_table,
    embed_prose_of,
    is_front_matter,
    is_retired_row,
    parse_part_header,
    parse_subtitle,
    registry_name,
    table_pointer,
)
from dicom_docs_mcp.docbook.tables import Cell, Table, parse_table
from dicom_docs_mcp.docbook.xmlutil import make_parser

NS: Final = "http://docbook.org/ns/docbook"
Z: Final = "\u200b"
POINTER: Final = "structured table, see lookup tools"
SUBTITLE: Final = "DICOM PS3.6 2026e - Data Dictionary"
REGISTRY_HEAD: Final[tuple[str, ...]] = ("Tag", "Name", "Keyword", "VR", "VM", "")
TAG_HEADERS: Final = ("Tag", "DICOM Tag", "Attribute Tag", "Data Element Tag")
RET_FLAGS: Final = ("RET", "ret", "RET (2004)", "RET (2020c)")
ROW: Final[tuple[str, ...]] = ("(0099,0002)", "Invented Name", "InventedName", "LO", "1", "")


def _table(inner: str, attributes: str = "") -> Table:
    """Return the parsed table of ``<table attributes>inner</table>``."""
    source = f'<root xmlns="{NS}"><table {attributes}>{inner}</table></root>'
    return parse_table(etree.fromstring(source.encode(), make_parser())[0])


def _head(*cells: str) -> str:
    """Return a header row of ``th`` cells around one paragraph each."""
    body = "".join(f"<th><para>{cell}</para></th>" if cell else "<th/>" for cell in cells)
    return f"<thead><tr>{body}</tr></thead>"


def _row(*cells: str, italic: bool = False) -> str:
    """Return a ``tr`` whose cells hold one paragraph each; ``italic`` wraps every text."""
    parts = []
    for text in cells:
        if not text:
            parts.append("<td/>")
        elif italic:
            parts.append(f'<td><para><emphasis role="italic">{text}</emphasis></para></td>')
        else:
            parts.append(f"<td><para>{text}</para></td>")
    return "<tr>" + "".join(parts) + "</tr>"


def _registry(cells: Sequence[str], italic: bool = False, head: Sequence[str] = REGISTRY_HEAD):
    """Return a registry-shaped table whose single body row is ``cells``, and that row."""
    table = _table(_head(*head) + "<tbody>" + _row(*cells, italic=italic) + "</tbody>")
    return table, table.rows[1]


def _section(kind: str, label: str = "", title: str = "T", depth: int = 0) -> SectionContent:
    """Return a section-like value with ``depth`` ancestors."""
    parents = [NodeInfo("chapter", "7", "Chapter", "chapter_7")] * depth
    return SectionContent(NodeInfo(kind, label, title, "x"), parents, [], 1)


def _generic_table(header: Sequence[str], rows: Sequence[str]) -> Table:
    return _table(_head(*header) + "<tbody>" + "".join(rows) + "</tbody>")


# --- constants ---------------------------------------------------------------------------------


def test_constants() -> None:
    assert REGISTRY_NAMES == {6: "data", 7: "file_meta", 8: "directory", 9: "rtp_payload"}
    assert TABLE_ROLES == ("registry", "attribute", "generic")
    assert TABLE_POINTER == POINTER
    with pytest.raises(TypeError):
        REGISTRY_NAMES[10] = "x"  # type: ignore[index]


@pytest.mark.parametrize(
    ("label", "expected"),
    [
        ("6", "data"),
        ("7", "file_meta"),
        ("8", "directory"),
        ("9", "rtp_payload"),
        (" 9 ", "rtp_payload"),
        (f"6{Z}", "data"),
    ],
)
def test_registry_name_of_a_registry_chapter(label: str, expected: str) -> None:
    assert registry_name(label) == expected


@pytest.mark.parametrize("label", ["A", "5", "10", "", "66", "6.1", "data"])
def test_registry_name_of_any_other_label_is_empty(label: str) -> None:
    assert registry_name(label) == ""


# --- parse_subtitle ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "subtitle",
    [
        SUBTITLE,
        " DICOM PS3.6  2026e   -   Data Dictionary ",
        "DICOM PS3.6 2026e-Data Dictionary",
        "DICOM PS3.6 2026e \u2014 Data Dictionary",
        "DICOM PS3.6 2026e \u2013 Data Dictionary",
        "DICOM PS3.6 2026e \u2010 Data Dictionary",
        "dicom ps3.6 2026E - Data Dictionary",
        f"DICOM PS3.6 2026e - Data{Z} Dictionary",
        "DICOM PS3.16 2026e - Data Dictionary",
        "DICOM PS3.06 2026e - Data Dictionary",
        "DICOM PS3 2026e - Data Dictionary",
    ],
)
def test_parse_subtitle_reads_edition_and_title(subtitle: str) -> None:
    assert parse_subtitle(subtitle) == ("2026e", "Data Dictionary")


def test_parse_subtitle_keeps_the_title_and_normalizes_its_whitespace() -> None:
    assert parse_subtitle("DICOM PS3.3 2026e - A - B: C  (D)") == ("2026e", "A - B: C (D)")
    assert parse_subtitle("DICOM PS3.3 2025c - Three Words") == ("2025c", "Three Words")
    assert parse_subtitle("DICOM PS3.3 2026ab - Three Words") == ("2026ab", "Three Words")
    assert parse_subtitle("DICOM PS3.3 2026 - Three Words") == ("2026", "Three Words")


@pytest.mark.parametrize(
    "subtitle",
    [
        "",
        "   ",
        "Data Dictionary",
        "DICOM PS3.6 - Data Dictionary",
        "DICOM PS3.6 2026e",
        "DICOM PS3.6 2026e -",
        "DICOM PS3.6 2026e - ",
        "DICOM 2026e - Data Dictionary",
        "PS3.6 2026e - Data Dictionary",
        "DICOM PS3.6 edition 2026e - Data Dictionary",
        "DICOM PS3.100 2026e - Data Dictionary",
        "DICOM PS3.6 20e - Data Dictionary",
    ],
)
def test_parse_subtitle_of_an_unknown_shape_gives_empty_strings(subtitle: str) -> None:
    assert parse_subtitle(subtitle) == ("", "")


# --- parse_part_header ------------------------------------------------------------------------


def test_parse_part_header_of_a_numbered_part() -> None:
    assert parse_part_header("PS3.6", SUBTITLE, "PS3.06") == PartHeader(
        "2026e", "Data Dictionary", "06", ""
    )


@pytest.mark.parametrize("part", ["PS3.16", "16", "ps3.16", "part16"])
def test_parse_part_header_writes_the_two_digit_number(part: str) -> None:
    header = parse_part_header("PS3.16", "DICOM PS3.16 2026e - Invented Title", part)
    assert header == PartHeader("2026e", "Invented Title", "16", "")


@pytest.mark.parametrize("part", ["RN", "rn", "releasenotes", "Release-Notes"])
def test_release_notes_take_the_edition_from_the_title_and_the_title_from_the_subtitle(
    part: str,
) -> None:
    header = parse_part_header("DICOM PS3 2026e", "Release Notes", part)
    assert header == PartHeader("2026e", "Release Notes", "", "")


def test_notes_like_header_is_accepted_for_any_part() -> None:
    header = parse_part_header("DICOM PS3 2026e", "Invented Notes", "PS3.06")
    assert header == PartHeader("2026e", "Invented Notes", "06", "")


def test_part_header_problem_names_the_forms_and_never_quotes_the_header() -> None:
    secret = "INVENTED-HEADER-VALUE"
    headers = [
        ("PS3.6", "", "PS3.06"),
        ("", "Odd", "PS3.06"),
        ("PS3.6", secret, "PS3.06"),
        (secret, "DICOM PS3 2026e", "PS3.06"),
        ("DICOM PS3 2026e", "", "RN"),
        ("DICOM PS3 2026e", " ", ""),
        (SUBTITLE, secret, "PS3.99"),
    ]
    for title, subtitle, part in headers:
        header = parse_part_header(title, subtitle, part)
        assert (header.edition, header.title) == ("", ""), (title, subtitle, part)
        assert "'DICOM PS3.<number> <edition> - <title>'" in header.problem
        assert "'DICOM PS3 <edition>'" in header.problem
        assert secret not in header.problem


@pytest.mark.parametrize(
    ("title", "subtitle", "problem", "number"),
    [
        ("PS3.6", "", "the book has no subtitle", "06"),
        ("PS3.6", "   ", "the book has no subtitle", "06"),
        ("", "Odd", "the book has no title", "06"),
        (
            "PS3.6",
            "Odd",
            "neither the book title nor the book subtitle has the form of a part header",
            "06",
        ),
        ("DICOM PS3 2026e", "", "the book has no subtitle", ""),
    ],
)
def test_part_header_problem_says_what_is_missing(
    title: str, subtitle: str, problem: str, number: str
) -> None:
    header = parse_part_header(title, subtitle, "PS3.06" if number else "RN")
    assert header.number == number
    assert header.problem.startswith(f"{problem}: edition and title are unknown (expected ")


def test_part_header_number_is_empty_for_unknown_parts() -> None:
    assert parse_part_header("PS3.6", SUBTITLE, "PS3.99").number == ""
    assert parse_part_header("PS3.6", SUBTITLE, "").number == ""
    assert parse_part_header("PS3.6", SUBTITLE, "PS3.09").number == ""
    assert parse_part_header("PS3.6", SUBTITLE, "RN").number == ""


def test_part_header_is_a_frozen_value() -> None:
    assert dataclasses.is_dataclass(PartHeader)
    header = parse_part_header("PS3.6", SUBTITLE, "PS3.06")
    with pytest.raises(dataclasses.FrozenInstanceError):
        header.edition = "x"  # type: ignore[misc]
    assert not hasattr(header, "__dict__")


# --- classify_table: registry -----------------------------------------------------------------


@pytest.mark.parametrize("label", ["6", "7", "8", "9"])
def test_classify_table_registry(label: str) -> None:
    table, _ = _registry(ROW)
    assert classify_table(table, label, "PS3.06") == "registry"


def test_classify_table_registry_header_is_case_insensitive_and_trimmed() -> None:
    head = (" TAG ", "name", "Keyword", "vr", "Vm", "Retired")
    table, _ = _registry((*ROW[:5], "RET"), head=head)
    assert classify_table(table, "6", "PS3.06") == "registry"


def test_classify_table_registry_ignores_the_sixth_header() -> None:
    table, _ = _registry(ROW[:5], head=REGISTRY_HEAD[:5])
    assert classify_table(table, "6", "PS3.06") == "registry"
    table, _ = _registry((*ROW[:5], "RET"), head=(*REGISTRY_HEAD[:5], "Flag", "More"))
    assert classify_table(table, "6", "PS3.06") == "registry"


def test_classify_table_registry_needs_the_part_and_the_chapter() -> None:
    table, _ = _registry(ROW)
    assert classify_table(table, "6", "PS3.03") == "attribute"
    assert classify_table(table, "A", "PS3.06") == "attribute"
    assert classify_table(table, "6.1", "PS3.06") == "attribute"
    assert classify_table(table, "6", "PS3.99") == "attribute"


def test_classify_table_registry_needs_the_five_header_cells() -> None:
    table, _ = _registry(ROW, head=("Key", "Value", "VR", "VM", "Note", ""))
    assert classify_table(table, "6", "PS3.06") == "attribute"
    plain = _generic_table(("Key", "Value", "VR", "VM", "Note", ""), [_row("a", "b", "c", "d")])
    assert classify_table(plain, "6", "PS3.06") == "generic"
    assert classify_table(_table("<tbody/>"), "6", "PS3.06") == "generic"
    assert classify_table(_table(""), "6", "PS3.06") == "generic"


# --- classify_table: attribute ----------------------------------------------------------------


@pytest.mark.parametrize("header", TAG_HEADERS)
def test_classify_table_attribute_by_tag_header_cell(header: str) -> None:
    cells = ("(0099,0001)",) + ("x",) * 2
    table = _generic_table(("Invented Column", header, "Type"), [_row(*cells)])
    assert classify_table(table, "C.7", "PS3.03") == "attribute"


@pytest.mark.parametrize(
    "header",
    [
        ("Tag", "VR", "Value Length", "Value"),
        ("Attribute Name", "Tag", "Type", "Attribute Description"),
        ("DICOM Attribute", "DICOM Tag", "Comment"),
        ("Key", " tag ", "Type"),
        ("Message Field", "TAG", "VR", "VM", "Description of Field"),
    ],
)
def test_classify_table_attribute_by_header(header: tuple[str, ...]) -> None:
    cells = ("x",) * len(header)
    table = _generic_table(header, [_row(*cells)])
    assert classify_table(table, "C.7", "PS3.03") == "attribute"


def test_classify_table_header_of_th_cells_without_thead() -> None:
    row = "<tr><th><para>Attribute Name</para></th><th><para>Tag</para></th></tr>"
    table = _table(row + _row("A", "(0099,0001)"))
    assert classify_table(table, "C.7", "PS3.03") == "attribute"


TAG_SHARE_CASES: Final = [
    ([_row("a", "(0010,0010)", "c")] * 3 + [_row("a", "b", "c")] * 7, "attribute"),
    ([_row("a", "(7FE0,0010) or (0010,0010)", "c")] * 4 + [_row("a", "b", "c")] * 6, "attribute"),
    ([_row("a", "b", "(0x0010,0x0010)")] + [_row("a", "b", "c")] * 2, "attribute"),
    ([_row("a", "b", "(0010 ,0010)")] + [_row("a", "b", "c")] * 2, "attribute"),
    (
        [_row("a", "(0010,0010)", "c")] * 2
        + [_row("a", "(0010,0020)", "c")] * 2
        + [_row("a", "b", "c")] * 4,
        "attribute",
    ),
    ([_row("a", "(0010,0010)", "c")] * 2 + [_row("a", "b", "c")] * 8, "generic"),
    ([_row("a", "b", "(0010,0010)")] + [_row("a", "b", "c")] * 3, "generic"),
    ([_row("a", "(00g0,0010)", "c")] * 4, "generic"),
    ([_row("a", "0010,0010", "c")] * 10, "generic"),
    ([_row("a", "(zzzz,zzzz)", "c")] * 10, "generic"),
    (
        [_row("a", "(0010,0010)", "c")] * 2
        + [_row("a", "b", "(0010,0020)")] * 2
        + [_row("a", "b", "c")] * 6,
        "generic",
    ),
]


@pytest.mark.parametrize(("rows", "expected"), TAG_SHARE_CASES)
def test_classify_table_attribute_by_tag_share(rows: list[str], expected: str) -> None:
    table = _generic_table(("A", "B", "C"), rows)
    assert classify_table(table, "C.7", "PS3.03") == expected


def test_classify_table_tag_share_counts_body_rows_only() -> None:
    rows = [_row("a", "(0010,0010)", "c")] + [_row("a", "b", "c")] * 4
    tagged_header = _generic_table(("(0008,0005)", "B", "C"), rows)
    assert classify_table(tagged_header, "C.7", "PS3.03") == "generic"
    headerless = _table("".join(rows))
    assert classify_table(headerless, "C.7", "PS3.03") == "generic"
    two = [_row("a", "(0010,0010)", "c")] * 2 + [_row("a", "b", "c")] * 4
    assert classify_table(_table("".join(two)), "C.7", "PS3.03") == "attribute"


def test_classify_table_tag_share_needs_a_column_not_the_row() -> None:
    rows = [_row("(0010,0010)", "b", "c")] + [_row("a", "(0010,0020)", "c")]
    rows += [_row("a", "b", "(0010,0030)")] + [_row("a", "b", "c")]
    assert classify_table(_generic_table(("A", "B", "C"), rows), "C.7", "PS3.03") == "generic"


# --- classify_table: generic ------------------------------------------------------------------


def test_classify_table_generic_tables() -> None:
    header = ("IE", "Module", "Reference", "Usage")
    table = _generic_table(header, [_row("a", "b", "c", "d")])
    assert classify_table(table, "A", "PS3.03") == "generic"
    assert (
        classify_table(_table("<tbody>" + _row("a", "b") + "</tbody>"), "", "PS3.03") == "generic"
    )
    assert classify_table(_table(""), "", "PS3.03") == "generic"


def test_classify_table_cals_fallback_is_generic_even_in_a_registry_chapter() -> None:
    cals = (
        "<caption>Invented</caption><tgroup cols='2'><thead><row><entry>Tag</entry>"
        "<entry>Name</entry></row></thead><tbody><row><entry>(0099,0001)</entry>"
        "<entry>N</entry></row></tbody></tgroup>"
    )
    table = _table(cals, 'xml:id="t" label="6-1"')
    assert table.has_cals
    assert classify_table(table, "6", "PS3.06") == "generic"


# --- is_retired_row ---------------------------------------------------------------------------


@pytest.mark.parametrize("flag", RET_FLAGS)
def test_is_retired_row_by_ret_flag(flag: str) -> None:
    _, row = _registry((*ROW[:5], flag))
    assert is_retired_row(row) is True


@pytest.mark.parametrize("flag", ["", "DICOS", "DICONDE", "RETIRED", "NOT RET", "R"])
def test_is_retired_row_without_ret_flag_and_without_italic(flag: str) -> None:
    _, row = _registry((*ROW[:5], flag))
    assert is_retired_row(row) is False


def test_is_retired_row_by_italic_cells() -> None:
    _, row = _registry((*ROW[:5], "RET (2004)"), italic=True)
    assert is_retired_row(row) is True
    _, row = _registry(ROW, italic=True)
    assert is_retired_row(row) is True
    _, row = _registry(ROW[:5], italic=True)
    assert is_retired_row(row) is True


def _mixed_row(tag_italic: bool, flag: str, flag_italic: bool) -> tuple[Cell, ...]:
    tag = "<emphasis role='italic'>(0099,0002)</emphasis>" if tag_italic else "(0099,0002)"
    marker = f"<emphasis role='italic'>{flag}</emphasis>" if flag_italic else flag
    cells = [f"<td><para>{tag}</para></td>"]
    cells += [
        f"<td><para><emphasis role='italic'>{text}</emphasis></para></td>" for text in ROW[1:5]
    ]
    cells.append(f"<td><para>{marker}</para></td>" if flag else "<td/>")
    return _table(_head(*REGISTRY_HEAD) + "<tbody><tr>" + "".join(cells) + "</tr></tbody>").rows[1]


@pytest.mark.parametrize(
    ("tag_italic", "flag", "flag_italic", "expected"),
    [
        (False, "", False, False),
        (False, "DICOS", False, False),
        (False, "DICOS", True, False),
        (True, "DICOS", False, False),
        (True, "DICOS", True, True),
        (False, "RET", False, True),
        (False, "RET (2004)", True, True),
        (True, "", False, True),
        (True, "", True, True),
    ],
)
def test_is_retired_row_when_part_of_the_row_is_italic(
    tag_italic: bool, flag: str, flag_italic: bool, expected: bool
) -> None:
    assert is_retired_row(_mixed_row(tag_italic, flag, flag_italic)) is expected


def test_is_retired_row_ignores_covered_cells_and_empty_rows() -> None:
    _, row = _registry(ROW, italic=True)
    covered = tuple(dataclasses.replace(cell, is_covered=True) for cell in row)
    assert is_retired_row(covered) is False
    assert is_retired_row(row + covered) is True
    _, plain = _registry(ROW)
    assert is_retired_row(plain + covered[:1]) is False
    assert is_retired_row(()) is False
    _, empty = _registry(("",) * 6)
    assert is_retired_row(empty) is False
    _, empty = _registry(("",) * 6, italic=True)
    assert is_retired_row(empty) is False


def test_is_retired_row_text_directly_in_a_cell_is_not_italic() -> None:
    bare = "<tbody><tr>" + "".join(f"<td>{text}</td>" for text in ROW[:5]) + "<td/></tr></tbody>"
    assert is_retired_row(_table(_head(*REGISTRY_HEAD) + bare).rows[1]) is False
    loose = "<tbody><tr>" + "".join(
        f"<td><emphasis role='italic'>{text}</emphasis></td>" for text in ROW[:5]
    )
    assert (
        is_retired_row(_table(_head(*REGISTRY_HEAD) + loose + "<td/></tr></tbody>").rows[1]) is True
    )


@pytest.mark.parametrize("role", ["italic", "Italic ITALIC", "underline italic"])
def test_is_retired_row_reads_the_italic_role_token(role: str) -> None:
    body = "<tbody><tr>"
    for text in ROW[:5]:
        body += f"<td><para><emphasis role='{role}'>{text}</emphasis></para></td>"
    table = _table(_head(*REGISTRY_HEAD) + body + "<td/></tr></tbody>")
    assert is_retired_row(table.rows[1]) is True


@pytest.mark.parametrize("role", ["", "bold", "bolditalic", "roman"])
def test_is_retired_row_needs_the_italic_role_token(role: str) -> None:
    body = "<tbody><tr>"
    for text in ROW[:5]:
        emphasis = (
            f"<emphasis role='{role}'>{text}</emphasis>" if role else f"<emphasis>{text}</emphasis>"
        )
        body += f"<td><para>{emphasis}</para></td>"
    table = _table(_head(*REGISTRY_HEAD) + body + "<td/></tr></tbody>")
    assert is_retired_row(table.rows[1]) is False


def test_is_retired_row_tag_index_moves_the_flag_column() -> None:
    row = _row("", *ROW[:5], "RET")
    table = _table(_head("", *REGISTRY_HEAD) + "<tbody>" + row + "</tbody>")
    assert is_retired_row(table.rows[1], tag_index=1) is True
    assert is_retired_row(table.rows[1]) is False
    _, short = _registry((*ROW[:1], "RET"))
    assert short[1].text == "RET"
    assert is_retired_row(short) is False


# --- table_pointer -----------------------------------------------------------------------------


def test_table_pointer_with_label_and_caption() -> None:
    assert table_pointer("C.7-10", "Image Plane Module Attributes") == (
        f"[Table C.7-10 — Image Plane Module Attributes: {POINTER}]"
    )


@pytest.mark.parametrize(
    ("label", "caption", "expected"),
    [
        ("", "Invented Caption", f"[Invented Caption: {POINTER}]"),
        ("T-1", "", f"[Table T-1: {POINTER}]"),
        ("", "", f"[{POINTER}]"),
        (" C.7-10 ", "  A   B ", f"[Table C.7-10 — A B: {POINTER}]"),
        ("C.7-10", "A_B *C*", f"[Table C.7-10 — A_B *C*: {POINTER}]"),
        (f"C.7-1{Z}0", f"A{Z} B", f"[Table C.7-10 — A B: {POINTER}]"),
    ],
)
def test_table_pointer_with_missing_parts(label: str, caption: str, expected: str) -> None:
    assert table_pointer(label, caption) == expected


# --- front matter and embedding ---------------------------------------------------------------


def test_front_matter_is_an_unlabelled_chapter_before_the_first_labelled_one() -> None:
    notice = _section("chapter", "", "Notice")
    assert is_front_matter(notice) is True
    assert is_front_matter(notice, False) is True
    assert is_front_matter(notice, True) is False
    assert is_front_matter(_section("chapter", "", ""), True) is False


def test_nothing_else_is_front_matter() -> None:
    assert is_front_matter(_section("chapter", "1")) is False
    assert is_front_matter(_section("chapter", "1"), True) is False
    assert is_front_matter(_section("section", "", depth=1)) is False
    assert is_front_matter(_section("glossary", "")) is False
    assert is_front_matter(_section("bibliography", "")) is False
    assert is_front_matter(_section("chapter", "", depth=1)) is False
    assert is_front_matter(_section("book", "")) is False


def test_release_notes_are_never_front_matter() -> None:
    notes = _section("chapter", "", "")
    assert is_front_matter(notes, release_notes=True) is False
    assert is_front_matter(notes) is True


def test_embed_prose_of_sections() -> None:
    assert embed_prose_of(_section("chapter", "", "Notice")) is False
    assert embed_prose_of(_section("chapter", "", "Notice"), True) is True
    assert embed_prose_of(_section("bibliography", "", "Refs", depth=1)) is False
    assert embed_prose_of(_section("bibliography", "", "Refs"), True) is False
    assert embed_prose_of(_section("chapter", "", ""), release_notes=True) is True
    for section in (
        _section("chapter", "1"),
        _section("section", "1.1", depth=1),
        _section("section", "", depth=1),
        _section("glossary", "", depth=1),
        _section("book", ""),
    ):
        assert embed_prose_of(section) is True
