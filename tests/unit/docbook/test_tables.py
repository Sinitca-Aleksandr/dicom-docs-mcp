"""Unit tests of ``dicom_docs_mcp.docbook.tables``: the span-expanded grid normalizer.

The fixtures under ``tests/fixtures/docbook`` are synthetic DocBook 5 files modelled on the
markup facts of plan §2.1; all text in them is invented.
"""

from __future__ import annotations

import dataclasses
import gc
import time
from pathlib import Path
from typing import Final

import lxml.etree as etree
import pytest

from dicom_docs_mcp.docbook.tables import (
    CALS_ELEMENTS,
    CELL_ELEMENTS,
    MAX_COL_SPAN,
    ROW_GROUP_ELEMENTS,
    TABLE_ELEMENTS,
    Cell,
    Table,
    header_texts,
    parse_table,
    row_texts,
)
from dicom_docs_mcp.docbook.xmlutil import (
    XML_ID_ATTR,
    element_text,
    local_name,
    make_parser,
)

FIXTURES: Final = Path(__file__).resolve().parents[2] / "fixtures" / "docbook"
NS: Final = "http://docbook.org/ns/docbook"
Z: Final = "\u200b"

REGISTRY_GRID: Final = [
    ["Tag", "Name", "Keyword", "VR", "VM", ""],
    ["(0099,0001)", "Synthetic Element Name", "SyntheticElementName", "LO", "1", ""],
    ["(0099,0002)", "Retired Synthetic Name", "RetiredSyntheticName", "LO", "1", "RET"],
    ["(0099,0003)", "Another Synthetic Name", "AnotherSyntheticName", "US", "1-n", "RET"],
]
IE_TEXT: Final = "Sample Image"
INCLUDE_TEXT: Final = ">Include"
MULTI_PARA_TEXT: Final = (
    "First paragraph of a cell with two paragraphs. Second paragraph of the cell."
)


def _root(name: str) -> etree._Element:
    """Parse a fixture with the hardened parser and return its root."""
    return etree.fromstring((FIXTURES / name).read_bytes(), make_parser())


def _table_elements(root: etree._Element) -> list[etree._Element]:
    """Return the ``table`` and ``informaltable`` elements of ``root`` in document order."""
    return [
        element
        for element in root.iter()
        if isinstance(element.tag, str) and local_name(element.tag) in TABLE_ELEMENTS
    ]


def _fixture_table(name: str, xml_id: str | None) -> Table:
    """Parse the one table of a fixture that has the given ``xml:id`` (``None``: no id)."""
    matches = [
        element for element in _table_elements(_root(name)) if element.get(XML_ID_ATTR) == xml_id
    ]
    assert len(matches) == 1
    return parse_table(matches[0])


def _parse(xml: str) -> etree._Element:
    """Parse ``xml`` in the DocBook namespace and return the root of the fragment."""
    return etree.fromstring(f'<root xmlns="{NS}">{xml}</root>'.encode(), make_parser())


def _table(inner: str, attributes: str = "") -> etree._Element:
    """Return the ``<table attributes>inner</table>`` element of a parsed fragment."""
    return _parse(f"<table {attributes}>{inner}</table>")[0]


def _grid(table: Table) -> list[list[str]]:
    """Return the texts of every grid row."""
    return [row_texts(row) for row in table.rows]


def _covered(table: Table) -> list[list[bool]]:
    """Return the ``is_covered`` flags of every grid position."""
    return [[cell.is_covered for cell in row] for row in table.rows]


def test_parse_table_reads_the_registry_metadata() -> None:
    table = _fixture_table("registry_like.xml", "table_6-1")
    assert table.xml_id == "table_6-1"
    assert table.label == "6-1"
    assert table.caption == "Registry of Synthetic Elements"
    assert table.has_cals is False
    assert (table.n_rows, table.n_cols) == (4, 6)
    assert (len(table.rows), len(table.rows[0])) == (table.n_rows, table.n_cols)


def test_thead_rows_form_the_header() -> None:
    table = _fixture_table("registry_like.xml", "table_6-1")
    assert table.header is not None
    assert table.header == table.rows[:1]
    assert table.header[0] is table.rows[0]
    assert header_texts(table) == ["Tag", "Name", "Keyword", "VR", "VM", ""]
    assert [cell.is_header for cell in table.header[0]] == [True] * 6
    assert not any(cell.is_header for row in table.rows[1:] for cell in row)


def test_rows_are_the_grid_in_document_order_with_the_header_included() -> None:
    table = _fixture_table("registry_like.xml", "table_6-1")
    assert _grid(table) == REGISTRY_GRID
    assert _covered(table) == [[False] * 6 for _ in range(4)]
    assert [(cell.col_span, cell.row_span) for cell in table.rows[1]] == [(1, 1)] * 6


def test_italic_markup_is_not_part_of_the_cell_text() -> None:
    table = _fixture_table("registry_like.xml", "table_6-1")
    retired = table.rows[2]
    assert [block.local_name for block in retired[1].blocks] == ["para"]
    assert element_text(retired[1].blocks[0].element) == "Retired Synthetic Name"


def test_rowspan_cell_is_carried_into_every_covered_row() -> None:
    table = _fixture_table("iod_modules_like.xml", "table_A.1-1")
    assert (table.n_rows, table.n_cols) == (28, 4)
    assert [row[0].text for row in table.rows[1:27]] == [IE_TEXT] * 26
    assert [row[0].is_covered for row in table.rows[1:27]] == [False] + [True] * 25
    assert all(row[0].row_span == 26 for row in table.rows[1:27])
    origin = table.rows[1][0]
    assert all(row[0] is not origin for row in table.rows[2:27])
    assert all(row[0].blocks == origin.blocks for row in table.rows[1:27])
    assert table.rows[27][0].is_covered is False


def test_rowspan_leaves_the_other_columns_untouched() -> None:
    table = _fixture_table("iod_modules_like.xml", "table_A.1-1")
    assert row_texts(table.rows[1]) == [IE_TEXT, "Invented Module 01", "", "M"]
    assert row_texts(table.rows[13]) == [IE_TEXT, "Invented Module 13", "", "M"]
    assert row_texts(table.rows[15]) == [IE_TEXT, "Invented Module 15", "", "U"]
    assert row_texts(table.rows[26]) == [IE_TEXT, "Invented Module 26", "", "M"]
    assert row_texts(table.rows[0]) == ["IE", "Module", "Reference", "Usage"]
    assert header_texts(table) == ["IE", "Module", "Reference", "Usage"]


def test_colspan_cells_fill_the_rest_of_the_row() -> None:
    table = _fixture_table("iod_modules_like.xml", "table_A.1-1")
    include = table.rows[27]
    assert row_texts(include) == [INCLUDE_TEXT, INCLUDE_TEXT, INCLUDE_TEXT, "M"]
    assert [cell.col_span for cell in include] == [3, 3, 3, 1]
    assert [cell.is_covered for cell in include] == [False, True, True, False]
    assert include[1] is not include[0]
    assert _covered(table)[27] == [False, True, True, False]


def test_every_row_has_the_grid_width() -> None:
    table = _fixture_table("iod_modules_like.xml", "table_A.1-1")
    assert {len(row) for row in table.rows} == {4}
    assert _covered(table)[1:27] == [[False] * 4] + [[True, False, False, False]] * 25


def test_multi_paragraph_cell() -> None:
    table = _fixture_table("iod_modules_like.xml", "table_A.1-2")
    cell = table.rows[1][3]
    assert cell.text == MULTI_PARA_TEXT
    assert [block.local_name for block in cell.blocks] == ["para", "para"]
    assert [element_text(block.element) for block in cell.blocks] == [
        "First paragraph of a cell with two paragraphs.",
        "Second paragraph of the cell.",
    ]


def test_link_wrapped_text_is_part_of_the_cell_text() -> None:
    table = _fixture_table("iod_modules_like.xml", "table_A.1-2")
    cell = table.rows[2][1]
    assert cell.text == "12345"
    assert [block.local_name for block in cell.blocks] == ["para"]


def test_empty_cells_have_no_text_and_no_blocks() -> None:
    table = _fixture_table("iod_modules_like.xml", "table_A.1-2")
    for row, col in ((2, 3), (3, 1), (3, 3)):
        cell = table.rows[row][col]
        assert cell.text == ""
        assert cell.blocks == ()
        assert cell.is_covered is False
        assert (cell.col_span, cell.row_span, cell.is_header) == (1, 1, False)


def test_cells_without_para_wrapper() -> None:
    table = _fixture_table("iod_modules_like.xml", "table_A.1-2")
    assert row_texts(table.rows[0]) == ["Name", "Tag", "Type", "Description"]
    assert [len(cell.blocks) for cell in table.rows[0]] == [0, 0, 0, 0]
    assert [cell.is_header for cell in table.rows[0]] == [True] * 4


def test_cell_blocks_are_detached_deep_copies() -> None:
    root = _root("iod_modules_like.xml")
    source = next(t for t in _table_elements(root) if t.get(XML_ID_ATTR) == "table_A.1-2")
    source_paras = [
        node
        for node in root.iter()
        if isinstance(node.tag, str) and node.text == "Second paragraph of the cell."
    ]
    assert len(source_paras) == 1
    blocks = parse_table(source).rows[1][3].blocks
    assert [block.element.getparent() for block in blocks] == [None, None]
    assert all(block.element is not source_paras[0] for block in blocks)
    assert element_text(blocks[1].element) == "Second paragraph of the cell."
    assert etree.tostring(blocks[1].element) == (
        b'<para xmlns="http://docbook.org/ns/docbook">Second paragraph of the cell.</para>'
    )


def test_cells_stay_valid_after_the_source_tree_is_released() -> None:
    table = _fixture_table("iod_modules_like.xml", "table_A.1-2")
    carried = _fixture_table("iod_modules_like.xml", "table_A.1-1")
    gc.collect()
    assert _grid(table)[1] == ["Content Sequence", "(0099,A730)", "1", MULTI_PARA_TEXT]
    assert element_text(carried.rows[26][0].blocks[0].element) == IE_TEXT
    assert carried.rows[26][0].blocks[0].element.getparent() is None


def test_cell_blocks_of_a_table_share_one_detached_document() -> None:
    root = _root("iod_modules_like.xml")
    source = next(t for t in _table_elements(root) if t.get(XML_ID_ATTR) == "table_A.1-2")
    for number, para in enumerate(node for node in source.iter() if local_name(node.tag) == "para"):
        para.set(XML_ID_ATTR, f"para_x{number}")
    blocks = [block for row in parse_table(source).rows for cell in row for block in cell.blocks]
    assert len(blocks) == 10
    assert all(block.element.getparent() is None for block in blocks)
    assert all(block.element.get(XML_ID_ATTR) is not None for block in blocks)
    tree_roots = [block.element.getroottree().getroot() for block in blocks]
    assert all(tree_root is tree_roots[0] for tree_root in tree_roots)
    assert tree_roots[0] is not source
    assert tree_roots[0].getparent() is None
    assert len(tree_roots[0]) == 0


def test_informaltable_has_no_id_and_no_caption() -> None:
    table = _fixture_table("informaltable.xml", None)
    assert table.xml_id == ""
    assert table.label == ""
    assert table.caption == ""
    assert table.has_cals is False
    assert header_texts(table) == ["Key", "Meaning"]
    assert _grid(table) == [
        ["Key", "Meaning"],
        ["first", "Meaning of the first invented key."],
        ["second", "Meaning of the second invented key."],
    ]
    assert (table.n_rows, table.n_cols) == (3, 2)


@pytest.mark.parametrize(
    ("xml_id", "expected"),
    [
        (
            "table_7-1",
            "Synthetic File Meta Elements in the CALS Model Key Value Alpha One Beta Two",
        ),
        (None, "Single"),
        ("table_7-2", "Mixed Model Key Value"),
    ],
)
def test_cals_tables_fall_back_to_plain_text(xml_id: str | None, expected: str) -> None:
    table = _fixture_table("cals_table.xml", xml_id)
    assert table.has_cals is True
    assert table.header is None
    assert header_texts(table) is None
    assert (table.n_rows, table.n_cols) == (1, 1)
    assert table.rows == ((Cell(expected, (), 1, 1, False),),)
    assert _grid(table) == [[expected]]


def test_cals_tables_keep_their_metadata() -> None:
    table = _fixture_table("cals_table.xml", "table_7-2")
    assert (table.xml_id, table.label, table.caption) == ("table_7-2", "7-2", "Mixed Model")


def test_cals_element_sets() -> None:
    assert {"tgroup", "colspec", "spanspec", "row", "entry"} <= CALS_ELEMENTS
    assert not CALS_ELEMENTS & set(TABLE_ELEMENTS + ROW_GROUP_ELEMENTS + CELL_ELEMENTS)


@pytest.mark.parametrize("depth", [1, 2, 3, 4])
def test_cals_below_any_depth_of_tggroup_wrappers_is_detected(depth: int) -> None:
    """``table/tggroup/…/tgroup`` takes the plain-text fallback however deep it is nested."""
    tgroup = "<tgroup cols='1'><tbody><row><entry>only</entry></row></tbody></tgroup>"
    table = parse_table(
        _table("<caption>Cap</caption>" + "<tggroup>" * depth + tgroup + "</tggroup>" * depth)
    )
    assert table.has_cals is True
    assert table.header is None
    assert (table.n_rows, table.n_cols) == (1, 1)
    assert _grid(table) == [["Cap only"]]


@pytest.mark.parametrize("cals", ["<colspec colname='c'/>", "<spanspec namest='c' nameend='c'/>"])
def test_cals_specifications_below_wrappers_are_detected(cals: str) -> None:
    table = parse_table(_table("<tggroup><tggroup>" + cals + "</tggroup></tggroup>"))
    assert table.has_cals is True


def test_a_cals_table_inside_a_cell_does_not_flag_the_outer_html_table() -> None:
    cals = "<table><tgroup cols='1'><tbody><row><entry>b</entry></row></tbody></tgroup></table>"
    outer = parse_table(_table(f"<tbody><tr><td><para>a</para></td><td>{cals}</td></tr></tbody>"))
    assert outer.has_cals is False
    assert _grid(outer) == [["a", "b"]]
    nested = parse_table(outer.rows[0][1].blocks[0].element)
    assert nested.has_cals is True
    assert _grid(nested) == [["b"]]


def test_first_row_of_th_cells_is_the_header_fallback() -> None:
    table = parse_table(
        _table("<tbody><tr><th>A</th><th>B</th></tr><tr><td>1</td><td>2</td></tr></tbody>")
    )
    assert table.header == (table.rows[0],)
    assert header_texts(table) == ["A", "B"]
    assert _grid(table) == [["A", "B"], ["1", "2"]]


@pytest.mark.parametrize(
    "first_row",
    ["<tr><td>a</td><td>b</td></tr>", "<tr><th>a</th><td>b</td></tr>", "<tr/>"],
    ids=["td", "mixed", "empty"],
)
def test_table_without_a_usable_first_row_has_no_header(first_row: str) -> None:
    table = parse_table(_table(f"<tbody>{first_row}<tr><td>x</td><td>y</td></tr></tbody>"))
    assert table.header is None
    assert header_texts(table) is None


def test_th_cells_outside_the_header_keep_is_header() -> None:
    table = parse_table(_table("<tbody><tr><td>a</td><th>b</th></tr></tbody>"))
    assert table.header is None
    assert [cell.is_header for cell in table.rows[0]] == [False, True]


def test_multi_row_header_spans_covered_positions() -> None:
    table = parse_table(
        _table(
            "<thead><tr><th colspan='2'>Group</th></tr><tr><th>A</th><th>B</th></tr></thead>"
            "<tbody><tr><td>1</td><td>2</td></tr></tbody>"
        )
    )
    assert table.header is not None
    assert len(table.header) == 2
    assert header_texts(table) == ["Group", "Group", "A", "B"]
    assert [cell.is_covered for cell in table.rows[0]] == [False, True]


def test_rows_are_taken_in_document_order_across_all_groups() -> None:
    table = parse_table(
        _table(
            "<tfoot><tr><td>foot</td></tr></tfoot>"
            "<tr><td>direct</td></tr><tbody><tr><td>body</td></tr></tbody>"
        )
    )
    assert _grid(table) == [["foot"], ["direct"], ["body"]]
    assert table.header is None


def test_thead_rows_form_the_header_wherever_they_stand() -> None:
    table = parse_table(
        _table("<tbody><tr><td>body</td></tr></tbody><thead><tr><th>head</th></tr></thead>")
    )
    assert table.header == (table.rows[1],)
    assert header_texts(table) == ["head"]
    assert _grid(table) == [["body"], ["head"]]


def test_unequal_rows_are_padded_with_empty_cells() -> None:
    table = parse_table(
        _table("<tbody><tr><td>a</td><td>b</td><td>c</td></tr><tr><td>d</td></tr><tr/></tbody>")
    )
    assert _grid(table) == [["a", "b", "c"], ["d", "", ""], ["", "", ""]]
    assert _covered(table)[1:] == [[False] * 3, [False] * 3]
    assert (table.n_rows, table.n_cols) == (3, 3)
    assert all(cell.blocks == () for cell in table.rows[2])


@pytest.mark.parametrize(
    ("value", "expected"),
    [(None, 1), ("0", 1), ("-3", 1), ("abc", 1), ("1.5", 1), ("", 1), ("2", 2), (" 3 ", 3)],
)
def test_invalid_spans_are_treated_as_one(value: str | None, expected: int) -> None:
    attributes = "" if value is None else f' colspan="{value}" rowspan="{value}"'
    table = parse_table(_table(f"<tbody><tr><td{attributes}>x</td></tr></tbody>"))
    cell = table.rows[0][0]
    assert (cell.col_span, cell.row_span) == (expected, expected)
    assert (table.n_rows, table.n_cols) == (1, expected)


def test_overlapping_spans_are_won_by_the_earlier_cell() -> None:
    table = parse_table(
        _table(
            "<tbody><tr><td rowspan='2'>a</td><td>b</td></tr>"
            "<tr><td colspan='3'>c</td></tr></tbody>"
        )
    )
    assert _grid(table) == [["a", "b", "", ""], ["a", "c", "c", "c"]]
    assert _covered(table) == [[False] * 4, [True, False, True, True]]


def test_absurd_spans_do_not_blow_up_time_or_memory() -> None:
    body = "".join(
        f"<tr><td rowspan='1000000' colspan='1000000'>{n}</td><td>x</td></tr>" for n in range(5)
    )
    started = time.perf_counter()
    table = parse_table(_table(f"<tbody>{body}</tbody>"))
    assert time.perf_counter() - started < 5.0
    assert table.n_rows == 5
    assert table.n_cols == 5 * MAX_COL_SPAN + 1
    assert sum(cell.text == "x" for row in table.rows for cell in row) == 5


def test_a_span_reaching_past_the_last_row_is_cut_there() -> None:
    table = parse_table(_table("<tbody><tr><td rowspan='88'>a</td></tr></tbody>"))
    assert _grid(table) == [["a"]]
    assert table.rows[0][0].row_span == 88


def test_zero_width_table() -> None:
    table = _parse('<table xml:id="table_x"><caption>Only a caption</caption></table>')[0]
    parsed = parse_table(table)
    assert parsed.rows == ()
    assert parsed.header is None
    assert (parsed.n_rows, parsed.n_cols) == (0, 0)
    assert (parsed.xml_id, parsed.caption) == ("table_x", "Only a caption")
    assert header_texts(parsed) is None


def test_label_and_id_are_normalized() -> None:
    labelled = parse_table(_table("<tbody/>", f'xml:id="table_1" label="C.1-1{Z} "'))
    assert (labelled.xml_id, labelled.label) == ("table_1", "C.1-1")
    plain = parse_table(_table("<tbody/>"))
    assert (plain.xml_id, plain.label) == ("", "")


def test_zero_width_characters_are_stripped_from_cell_text() -> None:
    table = parse_table(
        _table(
            f"<tbody><tr><td><para>Specific{Z}Character{Z}Set</para></td>"
            "<td><para>a\u00a0  b</para></td></tr></tbody>"
        )
    )
    assert _grid(table) == [["SpecificCharacterSet", "a b"]]


def test_element_only_children_carry_content() -> None:
    table = parse_table(
        _table(
            "<tbody><tr><td><para><imagedata fileref='x.png'/></para></td>"
            "<td><para> </para></td><td><!-- note --></td></tr></tbody>"
        )
    )
    cells = table.rows[0]
    assert [cell.text for cell in cells] == ["", "", ""]
    assert [block.local_name for block in cells[0].blocks] == ["para"]
    assert cells[1].blocks == ()
    assert cells[2].blocks == ()


def test_table_and_cell_are_frozen_values() -> None:
    table = _fixture_table("informaltable.xml", None)
    cell = table.rows[0][0]
    with pytest.raises(dataclasses.FrozenInstanceError):
        table.n_rows = 5  # type: ignore[misc]
    with pytest.raises(dataclasses.FrozenInstanceError):
        cell.text = "x"  # type: ignore[misc]
    assert Cell("a", (), 1, 1, True).is_covered is False
    assert len({cell, cell}) == 1
    assert hash(cell) == hash(Cell("Key", cell.blocks, 1, 1, True))


@pytest.mark.parametrize("node", ["<para/>", "<itemizedlist/>", "<tr><td>x</td></tr>"])
def test_parse_table_rejects_other_elements(node: str) -> None:
    with pytest.raises(ValueError, match="parse_table expects"):
        parse_table(_parse(node)[0])


def test_parse_table_rejects_comments() -> None:
    with pytest.raises(ValueError, match="parse_table expects"):
        parse_table(etree.Comment("table"))


def test_row_texts_accepts_any_cell_sequence() -> None:
    cells = (Cell("a", (), 1, 1, False), Cell("b", (), 1, 1, False, True))
    assert row_texts(cells) == ["a", "b"]
    assert row_texts([]) == []
