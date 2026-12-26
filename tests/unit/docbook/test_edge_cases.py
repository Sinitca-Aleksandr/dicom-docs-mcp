"""Edge-case probes of the DocBook reader and table normalizer added by QA in It3.

Every document is written inline; all text is invented.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import lxml.etree as etree
import pytest

from dicom_docs_mcp.docbook.reader import NodeInfo, SectionContent, iter_sections, read_book_info
from dicom_docs_mcp.docbook.tables import parse_table, row_texts
from dicom_docs_mcp.docbook.xmlutil import MATHML_NS, XML_ID_ATTR, element_text, make_parser

NS: Final = "http://docbook.org/ns/docbook"
Z: Final = "\u200b"
FOREIGN: Final = "urn:example:not-docbook"
HEAD: Final = '<?xml version="1.0" encoding="UTF-8"?>\n'
BOOK_OPEN: Final = f'<book xmlns="{NS}" label="PS3.99" xml:id="PS3.99">'
XML_ID_PATTERN: Final = re.compile(r'xml:id="([^"]*)"')
SECRET: Final = "FILE-CONTENT-MUST-NOT-APPEAR"


@dataclass(frozen=True)
class _Anchor:
    """One ``on_anchor`` call."""

    part: str
    xml_id: str
    kind: str
    label: str
    title: str
    section_id: str


def _document(body: str, root: str = "book") -> str:
    """Return a DocBook document without subtitle around ``body``."""
    return f'{HEAD}<{root} xmlns="{NS}" label="PS3.99" xml:id="PS3.99">{body}</{root}>\n'


def _fragment(inner: str) -> etree._Element:
    """Parse ``inner`` with the hardened parser in the DocBook namespace; return its first child."""
    root = etree.fromstring(f'<root xmlns="{NS}">{inner}</root>'.encode(), make_parser())
    return root[0]


def _stream(tmp_path: Path, text: str) -> tuple[list[SectionContent], list[_Anchor]]:
    """Write ``text`` to a temporary file and stream it."""
    path = tmp_path / "part.xml"
    path.write_text(text, encoding="utf-8")
    anchors: list[_Anchor] = []

    def on_anchor(*args: str) -> None:
        anchors.append(_Anchor(*args))

    sections = list(iter_sections(path, on_anchor, part="PS3.99"))
    return sections, anchors


def _by_id(sections: list[SectionContent], xml_id: str) -> SectionContent:
    """Return the one yielded section whose ``xml_id`` is ``xml_id``."""
    matches = [section for section in sections if section.info.xml_id == xml_id]
    assert len(matches) == 1
    return matches[0]


def _assert_every_id_once(text: str, anchors: list[_Anchor]) -> None:
    """Check that the anchors are exactly the ``xml:id`` values of ``text``, each once."""
    expected = XML_ID_PATTERN.findall(text)
    ids = [anchor.xml_id for anchor in anchors]
    assert len(ids) == len(expected)
    assert len(ids) == len(set(ids))
    assert sorted(ids) == sorted(expected)


# --- section titles -------------------------------------------------------------------------


def test_title_with_inline_markup_is_joined_without_losing_text(tmp_path: Path) -> None:
    body = (
        f'<chapter xml:id="c" label="7 "><title>Alpha{Z} <emphasis role="bold">beta</emphasis>'
        '<link linkend="sect_x"> gamma</link>  (<literal>0099</literal>,<literal>0001</literal>) '
        f'<inlineequation><math xmlns="{MATHML_NS}"><mi>n</mi><mo>=</mo><mn>2</mn></math>'
        "</inlineequation> delta</title><para>x</para></chapter>"
    )
    sections, _ = _stream(tmp_path, _document(body))
    assert _by_id(sections, "c").info == NodeInfo(
        "chapter", "7", "Alpha beta gamma (0099,0001) n=2 delta", "c"
    )


def test_ids_inside_a_title_or_subtitle_are_reported_once(tmp_path: Path) -> None:
    body = (
        "<title>PS3.99</title>"
        '<chapter xml:id="c"><title>Intro <anchor xml:id="a1"/> and '
        '<link linkend="x" xml:id="l1">linked</link></title>'
        '<subtitle>Sub <anchor xml:id="a2"/></subtitle><para xml:id="p">x</para></chapter>'
    )
    text = _document(body)
    _, anchors = _stream(tmp_path, text)
    _assert_every_id_once(text, anchors)
    by_id = {anchor.xml_id: anchor for anchor in anchors}
    assert [(by_id[key].kind, by_id[key].section_id) for key in ("a1", "l1", "a2")] == [
        ("other", "c"),
        ("other", "c"),
        ("other", "c"),
    ]
    assert [anchor.xml_id for anchor in anchors] == [
        "c",
        "a1",
        "l1",
        "a2",
        "p",
        "PS3.99",
    ]


def test_empty_section_and_chapter_without_label(tmp_path: Path) -> None:
    body = (
        '<chapter xml:id="c"><title>Untitled Numbering</title><section xml:id="s"/>'
        '<para xml:id="p">x</para></chapter>'
    )
    sections, anchors = _stream(tmp_path, _document(body))
    empty = _by_id(sections, "s")
    assert empty.info == NodeInfo("section", "", "", "s")
    assert empty.blocks == []
    assert empty.parents == [NodeInfo("chapter", "", "Untitled Numbering", "c")]
    chapter = _by_id(sections, "c")
    assert chapter.info.label == ""
    assert chapter.parents == []
    assert [anchor.xml_id for anchor in anchors] == ["s", "c", "p", "PS3.99"]


def test_subtitle_is_captured_for_the_book_and_any_section_like_node(tmp_path: Path) -> None:
    body = (
        "<title>PS3.99</title>"
        f"<subtitle> DICOM PS3.9  2031b -\n   Synthetic{Z} Widget  Registry </subtitle>"
        '<chapter xml:id="c" label="1"><title>Widgets</title>'
        "<subtitle>A  synthetic chapter   subtitle</subtitle>"
        '<section xml:id="s" label="1.1"><title>Sub</title><subtitle>S</subtitle>'
        '<subtitle xml:id="second">Second is ignored</subtitle><para>p</para></section>'
        '<para xml:id="p">x</para></chapter>'
        '<glossary xml:id="g"><title>G</title><subtitle>Glossary sub</subtitle></glossary>'
        '<subtitle xml:id="late">A second book subtitle is ignored</subtitle>'
    )
    text = _document(body)
    sections, anchors = _stream(tmp_path, text)
    _assert_every_id_once(text, anchors)
    book = _by_id(sections, "PS3.99")
    assert book.info == NodeInfo(
        "book", "PS3.99", "PS3.99", "PS3.99", "DICOM PS3.9 2031b - Synthetic Widget Registry"
    )
    chapter = _by_id(sections, "c")
    assert chapter.info == NodeInfo("chapter", "1", "Widgets", "c", "A synthetic chapter subtitle")
    assert chapter.parents == []
    inner = _by_id(sections, "s")
    assert inner.info == NodeInfo("section", "1.1", "Sub", "s", "S")
    assert inner.parents == [chapter.info]
    assert [block.local_name for block in inner.blocks] == ["para"]
    assert [block.local_name for block in chapter.blocks] == ["para"]
    assert [block.local_name for block in book.blocks] == []
    assert _by_id(sections, "g").info == NodeInfo("glossary", "", "G", "g", "Glossary sub")
    assert [
        (a.xml_id, a.kind, a.section_id) for a in anchors if a.xml_id in {"second", "late"}
    ] == [
        ("second", "other", "s"),
        ("late", "other", "PS3.99"),
    ]
    assert read_book_info(tmp_path / "part.xml") == book.info


def test_subtitle_in_a_block_is_not_a_node_subtitle(tmp_path: Path) -> None:
    body = (
        '<chapter xml:id="c"><title>T</title><biblioentry xml:id="b"><title>Ref</title>'
        "<subtitle>Entry sub</subtitle></biblioentry></chapter>"
    )
    sections, _ = _stream(tmp_path, _document(body))
    chapter = _by_id(sections, "c")
    assert chapter.info == NodeInfo("chapter", "", "T", "c")
    assert element_text(chapter.blocks[0].element[1]) == "Entry sub"


def test_subtitle_with_inline_markup_is_normalized(tmp_path: Path) -> None:
    body = (
        "<title>T</title><subtitle>DICOM PS3.9 2031b - <emphasis>Odd</emphasis>   Name</subtitle>"
    )
    path = tmp_path / "part.xml"
    path.write_text(_document(body), encoding="utf-8")
    assert read_book_info(path).subtitle == "DICOM PS3.9 2031b - Odd Name"


def test_read_book_info_when_the_subtitle_precedes_the_title(tmp_path: Path) -> None:
    body = "<subtitle>DICOM PS3.9 2031b - Synthetic</subtitle><title>PS3.9</title>"
    path = tmp_path / "part.xml"
    path.write_text(_document(body), encoding="utf-8")
    assert read_book_info(path) == NodeInfo(
        "book", "PS3.99", "PS3.9", "PS3.99", "DICOM PS3.9 2031b - Synthetic"
    )


def test_read_book_info_stops_after_the_headings(tmp_path: Path) -> None:
    body = (
        "<title>PS3.9</title><subtitle>DICOM PS3.9 2031b - Synthetic</subtitle>"
        '<chapter xml:id="c"><para>unterminated'
    )
    path = tmp_path / "part.xml"
    path.write_text(HEAD + BOOK_OPEN + body, encoding="utf-8")
    assert read_book_info(path).subtitle == "DICOM PS3.9 2031b - Synthetic"


def test_read_book_info_of_a_head_cut_right_behind_the_subtitle(tmp_path: Path) -> None:
    """A byte range of the first kilobytes (plan §5.10, edition check) ends after the head."""
    body = "<title>PS3.9</title><subtitle>DICOM PS3.9 2031b - Synthetic</subtitle>"
    path = tmp_path / "head.xml"
    path.write_text(HEAD + BOOK_OPEN + body, encoding="utf-8")
    assert read_book_info(path) == NodeInfo(
        "book", "PS3.99", "PS3.9", "PS3.99", "DICOM PS3.9 2031b - Synthetic"
    )
    with pytest.raises(etree.XMLSyntaxError):
        list(iter_sections(path))


# --- anchors of tables -----------------------------------------------------------------------


def test_table_anchor_title_falls_back_to_the_normalized_caption(tmp_path: Path) -> None:
    body = (
        '<chapter xml:id="c"><title>T</title>'
        f'<table xml:id="t1" label="C.7-10 "><caption>Sample{Z} Plane   Module'
        "\n Attributes</caption>"
        "<tbody><tr><td><para>x</para></td></tr></tbody></table>"
        '<table xml:id="t2" label="C.7-11"><title>The Title Wins</title><caption>Caption</caption>'
        "<tbody><tr><td><para>x</para></td></tr></tbody></table>"
        '<table xml:id="t3" label="C.7-12"><title/><caption>Caption of an Empty Title</caption>'
        "<tbody><tr><td><para>x</para></td></tr></tbody></table>"
        '<informaltable xml:id="t4"><caption>An Informal Caption</caption>'
        "<tbody><tr><td><para>x</para></td></tr></tbody></informaltable>"
        '<informaltable xml:id="t5"><tbody><tr><td><para>x</para></td></tr></tbody></informaltable>'
        "</chapter>"
    )
    sections, anchors = _stream(tmp_path, _document(body))
    by_id = {anchor.xml_id: anchor for anchor in anchors}
    assert [(by_id[key].kind, by_id[key].label, by_id[key].title) for key in ("t1", "t2")] == [
        ("table", "C.7-10", "Sample Plane Module Attributes"),
        ("table", "C.7-11", "The Title Wins"),
    ]
    assert by_id["t3"].title == "Caption of an Empty Title"
    assert by_id["t4"].title == "An Informal Caption"
    assert by_id["t5"].title == ""
    assert {by_id[key].section_id for key in ("t1", "t2", "t3", "t4", "t5")} == {"c"}
    blocks = _by_id(sections, "c").blocks
    assert [block.local_name for block in blocks] == ["table"] * 3 + ["informaltable"] * 2
    for block in blocks:
        table = parse_table(block.element)
        expected = "The Title Wins" if table.xml_id == "t2" else table.caption
        assert by_id[table.xml_id].title == expected
        assert table.caption != "The Title Wins"


def test_cals_and_foreign_tables_also_take_their_caption(tmp_path: Path) -> None:
    body = (
        '<chapter xml:id="c"><title>T</title>'
        '<table xml:id="cal" label="1-1"><caption>CALS Caption</caption>'
        '<tgroup cols="1"><tbody><row><entry>a</entry></row></tbody></tgroup></table>'
        f'<x:table xmlns:x="{FOREIGN}" xml:id="foreign" label="2-1">'
        "<x:caption>Foreign Caption</x:caption><x:tbody><x:tr><x:td>a</x:td></x:tr></x:tbody>"
        "</x:table>"
        "</chapter>"
    )
    _, anchors = _stream(tmp_path, _document(body))
    by_id = {anchor.xml_id: anchor for anchor in anchors}
    assert (by_id["cal"].kind, by_id["cal"].title) == ("table", "CALS Caption")
    assert (by_id["foreign"].kind, by_id["foreign"].label, by_id["foreign"].title) == (
        "table",
        "2-1",
        "Foreign Caption",
    )


def test_nested_table_and_figure_anchors_are_reported_once(tmp_path: Path) -> None:
    body = (
        '<chapter xml:id="c"><title>T</title>'
        '<para xml:id="p1">See<note xml:id="n1"><para xml:id="p2">'
        '<table xml:id="t1" label="1-1"><caption>Nested</caption>'
        '<tbody><tr><td><para xml:id="cell1">a</para></td><td><para>b</para></td></tr></tbody>'
        '</table></para></note>and<figure xml:id="f1"><title>Inline Figure</title></figure>.</para>'
        "</chapter>"
    )
    text = _document(body)
    sections, anchors = _stream(tmp_path, text)
    _assert_every_id_once(text, anchors)
    by_id = {anchor.xml_id: anchor for anchor in anchors}
    assert [(by_id[key].kind, by_id[key].title, by_id[key].section_id) for key in ("t1", "f1")] == [
        ("table", "Nested", "c"),
        ("figure", "Inline Figure", "c"),
    ]
    assert by_id["n1"].kind == "note"
    chapter = _by_id(sections, "c")
    assert [block.local_name for block in chapter.blocks] == ["para"]
    nested = list(chapter.blocks[0].element.iter())
    table = next(node for node in nested if node.get(XML_ID_ATTR) == "t1")
    assert [row_texts(row) for row in parse_table(table).rows] == [["a", "b"]]


# --- tables ----------------------------------------------------------------------------------


def test_rowspan_larger_than_the_remaining_rows_is_cut_at_the_last_row() -> None:
    """The IE-column pattern with a span far beyond the last row."""
    table = parse_table(
        _fragment(
            "<table><thead><tr><th>IE</th><th>Module</th></tr></thead><tbody>"
            "<tr><td rowspan='1000000'>span</td><td>r0</td></tr>"
            "<tr><td>r1</td></tr><tr><td>r2</td></tr></tbody></table>"
        )
    )
    assert (table.n_rows, table.n_cols) == (4, 2)
    assert [row_texts(row) for row in table.rows] == [
        ["IE", "Module"],
        ["span", "r0"],
        ["span", "r1"],
        ["span", "r2"],
    ]
    assert [[cell.is_covered for cell in row] for row in table.rows] == [
        [False, False],
        [False, False],
        [True, False],
        [True, False],
    ]
    assert table.rows[2][0].row_span == 1000000
    assert table.rows[2][0].blocks == table.rows[1][0].blocks


def test_oversized_rowspan_in_every_row_follows_the_html_slot_rule() -> None:
    """Each spanning cell takes the first free slot, so the cells form a staircase."""
    rows = "".join(f"<tr><td rowspan='1000000'>span</td><td>r{n}</td></tr>" for n in range(3))
    table = parse_table(_fragment(f"<table><tbody>{rows}</tbody></table>"))
    assert [row_texts(row) for row in table.rows] == [
        ["span", "r0", "", ""],
        ["span", "span", "r1", ""],
        ["span", "span", "span", "r2"],
    ]
    assert table.n_cols == 4


def test_row_with_more_cells_than_the_header_widens_the_grid() -> None:
    table = parse_table(
        _fragment(
            "<table><thead><tr><th>A</th></tr></thead>"
            "<tbody><tr><td>a</td><td>b</td><td>c</td></tr><tr><td>d</td></tr></tbody></table>"
        )
    )
    assert (table.n_rows, table.n_cols) == (3, 3)
    assert table.header is not None
    assert [row_texts(row) for row in table.header] == [["A", "", ""]]
    assert [row_texts(row) for row in table.rows] == [["A", "", ""], ["a", "b", "c"], ["d", "", ""]]
    assert [cell.is_header for cell in table.rows[0]] == [True, False, False]


def test_tfoot_only_table_has_rows_but_no_header() -> None:
    table = parse_table(
        _fragment(
            "<table><caption>Foot</caption><tfoot><tr><td>a</td><td>b</td></tr></tfoot></table>"
        )
    )
    assert table.caption == "Foot"
    assert table.header is None
    assert [row_texts(row) for row in table.rows] == [["a", "b"]]
    assert (table.n_rows, table.n_cols, table.has_cals) == (1, 2, False)
    all_th = parse_table(_fragment("<table><tfoot><tr><th>a</th></tr></tfoot></table>"))
    assert all_th.header == (all_th.rows[0],)


def test_cell_with_only_an_empty_para() -> None:
    table = parse_table(
        _fragment(
            "<table><tbody><tr><td><para/></td><td><para> </para></td><td/>"
            "<td><para><imagedata fileref='x.png'/></para></td></tr></tbody></table>"
        )
    )
    cells = table.rows[0]
    assert [cell.text for cell in cells] == ["", "", "", ""]
    assert [cell.blocks for cell in cells[:3]] == [(), (), ()]
    assert [block.local_name for block in cells[3].blocks] == ["para"]


def test_tr_directly_under_the_table_without_a_row_group() -> None:
    table = parse_table(
        _fragment("<table><tr><th>A</th><th>B</th></tr><tr><td>1</td><td>2</td></tr></table>")
    )
    assert table.header is not None
    assert [row_texts(row) for row in table.rows] == [["A", "B"], ["1", "2"]]
    assert table.header == (table.rows[0],)


def test_covered_cell_after_a_gap_in_a_short_row() -> None:
    table = parse_table(
        _fragment(
            "<table><thead><tr><th>a</th><th>b</th><th>c</th><th rowspan='3'>span</th></tr></thead>"
            "<tbody><tr><td>1</td><td>2</td></tr><tr><td>3</td></tr></tbody></table>"
        )
    )
    assert [row_texts(row) for row in table.rows] == [
        ["a", "b", "c", "span"],
        ["1", "2", "", "span"],
        ["3", "", "", "span"],
    ]
    assert [[cell.is_covered for cell in row] for row in table.rows[1:]] == [
        [False, False, False, True],
        [False, False, False, True],
    ]


def test_cals_inside_a_tggroup_is_detected() -> None:
    table = parse_table(
        _fragment(
            '<table xml:id="t" label="1-1"><caption>Cap</caption><tggroup>'
            "<tgroup cols='1'><tbody><row><entry>only</entry></row></tbody></tgroup>"
            "</tggroup></table>"
        )
    )
    assert table.has_cals is True
    assert (table.xml_id, table.label, table.caption) == ("t", "1-1", "Cap")
    assert [row_texts(row) for row in table.rows] == [["Cap only"]]


# --- parser hardening ------------------------------------------------------------------------


def test_external_entities_are_not_loaded_from_files_or_the_network(tmp_path: Path) -> None:
    doctype = (
        "<!DOCTYPE book ["
        '  <!ENTITY local SYSTEM "secret.txt">'
        '  <!ENTITY remote SYSTEM "http://127.0.0.1:9/secret.xml">'
        '  <!ENTITY internal "INTERNAL-VALUE">'
        "]>\n"
    )
    body = (
        "<title>PS3.99</title><subtitle>DICOM PS3.99 2026z - Synthetic</subtitle>"
        '<chapter xml:id="c"><title>T &amp; &#65;</title>'
        '<para xml:id="p">A &local; B &remote; C &internal; D &amp; E</para></chapter>'
    )
    text = HEAD + doctype + BOOK_OPEN + body + "</book>\n"
    path = tmp_path / "part.xml"
    (tmp_path / "secret.txt").write_text(SECRET, encoding="utf-8")
    sections, anchors = _stream(tmp_path, text)
    chapter = _by_id(sections, "c")
    assert chapter.info.title == "T & A"
    paragraph = chapter.blocks[0].element
    assert element_text(paragraph) == "A B C D & E"
    serialized = etree.tostring(paragraph, encoding="unicode")
    assert SECRET not in serialized
    assert "INTERNAL-VALUE" not in serialized
    assert [anchor.xml_id for anchor in anchors] == ["c", "p", "PS3.99"]
    info = read_book_info(path)
    assert info.subtitle == "DICOM PS3.99 2026z - Synthetic"
    assert "INTERNAL-VALUE" not in info.title
    path.unlink()


def test_closed_file_after_a_callback_error_inside_the_book(tmp_path: Path) -> None:
    path = tmp_path / "part.xml"
    path.write_text(_document("<title>T</title>" + '<para xml:id="p">x</para>'), encoding="utf-8")

    def failing(part: str, xml_id: str, *_: str) -> None:
        if xml_id == "p":
            raise RuntimeError("consumer failed")

    with pytest.raises(RuntimeError, match="consumer failed"):
        list(iter_sections(path, failing))
    path.unlink()
