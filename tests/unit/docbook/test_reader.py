"""Unit tests of ``dicom_docs_mcp.docbook.reader``: the streaming section reader.

The fixtures under ``tests/fixtures/docbook`` are synthetic DocBook 5 files modelled on the
markup facts of plan §2.1; all text in them is invented.
"""

from __future__ import annotations

import ctypes
import dataclasses
import gc
import os
import re
import sys
import time
from collections import Counter
from collections.abc import Callable, Generator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final, NoReturn

import lxml.etree as etree
import pytest

import dicom_docs_mcp.docbook.reader as reader
from dicom_docs_mcp.docbook.reader import (
    ANCHOR_KINDS,
    SECTION_ELEMENTS,
    TITLE_ELEMENTS,
    Block,
    NodeInfo,
    SectionContent,
    anchor_kind,
    iter_sections,
    read_book_info,
)
from dicom_docs_mcp.docbook.tables import header_texts, parse_table, row_texts
from dicom_docs_mcp.docbook.xmlutil import (
    MATHML_NS,
    XML_ID_ATTR,
    element_text,
    is_mathml,
    local_name,
    make_parser,
)

FIXTURES: Final = Path(__file__).resolve().parents[2] / "fixtures" / "docbook"
FIXTURE_NAMES: Final = sorted(path.name for path in FIXTURES.glob("*.xml"))
NS: Final = "http://docbook.org/ns/docbook"
Z: Final = "\u200b"
PARA: Final = "para_00000000-0000-4000-8000-000000000"
P1: Final = PARA + "001"
P2: Final = PARA + "002"
P3: Final = PARA + "003"
P4: Final = PARA + "004"
P301: Final = PARA + "301"
P302: Final = PARA + "302"
P401: Final = PARA + "401"
EXTERNAL_VALUE: Final = "EXTERNAL-VALUE"
RSS_LIMIT_BYTES: Final = 600 * 2**20
TIME_LIMIT_SECONDS: Final = 90.0
XML_ID_PATTERN: Final = re.compile(r'xml:id="([^"]*)"')
SUBTITLE_PATTERN: Final = re.compile(r"<subtitle>([^<]*)</subtitle>")
SUBTITLE: Final = "DICOM PS3.99 2026z - Synthetic Fixture Part"

CHAPTER: Final = NodeInfo("chapter", "1", "Invented Overview", "chapter_1")
OUTER: Final = NodeInfo("section", "1.1", "First Nested Section", "sect_1.1")
INNER: Final = NodeInfo("section", "1.1.1", "Deepest Section", "sect_1.1.1")
BOOK: Final = NodeInfo("book", "PS3.99", "PS3.99", "PS3.99", SUBTITLE)
"""The book of ``minimal_part.xml``; its subtitle is the first one of the fixture."""
DIRECTORY_ERROR: Final = PermissionError if sys.platform == "win32" else IsADirectoryError
"""What ``open`` raises for a directory on this platform."""
NOTE_ELEMENTS: Final = ("note", "tip", "important", "warning", "caution")


@dataclass(frozen=True)
class _Anchor:
    """One ``on_anchor`` call."""

    part: str
    xml_id: str
    kind: str
    label: str
    title: str
    section_id: str


def _fixture(name: str) -> Path:
    """Return the path of a fixture file."""
    return FIXTURES / name


def _book_of(name: str) -> NodeInfo:
    """Return the :class:`NodeInfo` that ``read_book_info`` must report for a fixture."""
    subtitle = SUBTITLE_PATTERN.findall(_fixture(name).read_text(encoding="utf-8"))[0]
    return NodeInfo("book", "PS3.99", "PS3.99", "PS3.99", subtitle)


def _record(anchors: list[_Anchor]) -> Callable[..., None]:
    """Return an ``on_anchor`` callback that appends to ``anchors``."""

    def on_anchor(*args: str) -> None:
        anchors.append(_Anchor(*args))

    return on_anchor


def _collect(path: Path, part: str = "PS3.99") -> tuple[list[SectionContent], list[_Anchor]]:
    """Stream ``path`` and return its sections in yield order and the anchors reported."""
    anchors: list[_Anchor] = []
    sections = list(iter_sections(path, _record(anchors), part=part))
    return sections, anchors


def _document(
    body: str, root: str = "book", attributes: str = ' label="PS3.99" xml:id="PS3.99"'
) -> str:
    """Return a small DocBook document around ``body``."""
    head = '<?xml version="1.0" encoding="UTF-8"?>\n'
    return f'{head}<{root} xmlns="{NS}"{attributes}>{body}</{root}>\n'


def _titled(kind: str, xml_id: str = "", title: str = "", label: str = "", inner: str = "") -> str:
    """Return ``<kind xml:id label><title>inner</kind>`` with the optional parts left out."""
    attrs = f' xml:id="{xml_id}"' if xml_id else ""
    attrs += f' label="{label}"' if label else ""
    head = f"<title>{title}</title>" if title else ""
    return f"<{kind}{attrs}>{head}{inner}</{kind}>"


def _para(xml_id: str = "", text: str = "x") -> str:
    """Return a paragraph with an optional ``xml:id``."""
    return f'<para xml:id="{xml_id}">{text}</para>' if xml_id else f"<para>{text}</para>"


def _one_row_table(
    xml_id: str = "", label: str = "", caption: str = "", kind: str = "table"
) -> str:
    """Return a one-row table with an optional ``xml:id``, ``label`` and ``caption``."""
    attrs = f' xml:id="{xml_id}"' if xml_id else ""
    attrs += f' label="{label}"' if label else ""
    cap = f"<caption>{caption}</caption>" if caption else ""
    return f"<{kind}{attrs}>{cap}<tbody><tr><td><para>x</para></td></tr></tbody></{kind}>"


def _write(path: Path, text: str) -> Path:
    """Write ``text`` to ``path`` as UTF-8 and return the path."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _write_bytes(path: Path, data: bytes) -> Path:
    """Write ``data`` to ``path`` and return the path."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def _stream(
    tmp_path: Path, text: str, part: str = "PS3.99"
) -> tuple[list[SectionContent], list[_Anchor]]:
    """Write ``text`` to a temporary file, stream it and return sections and anchors."""
    return _collect(_write(tmp_path / "part.xml", text), part)


def _by_id(sections: list[SectionContent], xml_id: str) -> SectionContent:
    """Return the one yielded section whose ``xml:id`` is ``xml_id``."""
    matches = [section for section in sections if section.info.xml_id == xml_id]
    assert len(matches) == 1
    return matches[0]


def _names(sections: list[SectionContent], xml_id: str) -> list[str]:
    """Return the block local names of the section with ``xml_id``."""
    return [block.local_name for block in _by_id(sections, xml_id).blocks]


def _document_order(sections: list[SectionContent]) -> list[SectionContent]:
    """Return the sections sorted by their document index."""
    return sorted(sections, key=lambda section: section.index)


def test_fixture_names_are_known() -> None:
    assert FIXTURE_NAMES == [
        "cals_table.xml",
        "glossary_biblio.xml",
        "informaltable.xml",
        "iod_modules_like.xml",
        "mini_cid.xml",
        "mini_frontmatter.xml",
        "mini_iods.xml",
        "mini_module.xml",
        "mini_registry.xml",
        "mini_sop_classes.xml",
        "mini_uids.xml",
        "mini_usages.xml",
        "minimal_part.xml",
        "registry_like.xml",
        "zwsp.xml",
    ]


def test_sections_are_yielded_children_first_and_the_book_last() -> None:
    sections, _ = _collect(_fixture("minimal_part.xml"))
    assert [(section.info.kind, section.info.xml_id) for section in sections] == [
        ("section", "sect_1.1.1"),
        ("section", "sect_1.1"),
        ("chapter", "chapter_1"),
        ("book", "PS3.99"),
    ]


def test_index_is_the_position_in_the_document() -> None:
    sections, _ = _collect(_fixture("minimal_part.xml"))
    assert [section.index for section in sections] == [3, 2, 1, 0]
    ordered = _document_order(sections)
    assert [section.info.xml_id for section in ordered] == [
        "PS3.99",
        "chapter_1",
        "sect_1.1",
        "sect_1.1.1",
    ]
    assert [section.index for section in ordered] == [0, 1, 2, 3]


def test_parents_run_from_the_chapter_to_the_direct_parent() -> None:
    sections, _ = _collect(_fixture("minimal_part.xml"))
    assert _by_id(sections, "sect_1.1.1").parents == [CHAPTER, OUTER]
    assert _by_id(sections, "sect_1.1").parents == [CHAPTER]
    assert _by_id(sections, "chapter_1").parents == []
    assert _by_id(sections, "PS3.99").parents == []


def test_info_holds_kind_label_title_and_id() -> None:
    sections, _ = _collect(_fixture("minimal_part.xml"))
    assert _by_id(sections, "chapter_1").info == CHAPTER
    assert _by_id(sections, "sect_1.1").info == OUTER
    assert _by_id(sections, "sect_1.1.1").info == INNER
    assert _by_id(sections, "PS3.99").info == BOOK


def test_blocks_are_the_own_content_in_document_order() -> None:
    sections, _ = _collect(_fixture("minimal_part.xml"))
    assert _names(sections, "sect_1.1.1") == ["para", "informalequation", "figure"]
    assert _names(sections, "sect_1.1") == ["para", "note", "variablelist", "para", "example"]
    assert _names(sections, "chapter_1") == ["para", "para", "table"]
    assert _names(sections, "PS3.99") == []


def test_block_texts_follow_the_document_order() -> None:
    sections, _ = _collect(_fixture("minimal_part.xml"))
    chapter = _by_id(sections, "chapter_1")
    assert [element_text(block.element) for block in chapter.blocks[:2]] == [
        "An invented introductory paragraph.",
        "Paragraph without an identifier.",
    ]
    assert chapter.blocks[2].local_name == "table"


def test_the_section_title_is_the_direct_title_child() -> None:
    sections, _ = _collect(_fixture("minimal_part.xml"))
    section = _by_id(sections, "sect_1.1")
    assert section.info.title == "First Nested Section"
    listing = [block for block in section.blocks if block.local_name == "variablelist"][0]
    assert element_text(listing.element[0]) == "Allowed Values:"


def test_mathml_and_figure_content_is_kept() -> None:
    sections, _ = _collect(_fixture("minimal_part.xml"))
    inner = _by_id(sections, "sect_1.1.1")
    equation = [block for block in inner.blocks if block.local_name == "informalequation"][0]
    assert is_mathml(equation.element[0], "math")
    assert element_text(equation.element) == "a=12"
    figure = [block for block in inner.blocks if block.local_name == "figure"][0]
    assert element_text(figure.element[0]) == "An Invented Figure"


def test_blocks_are_detached_from_the_tree() -> None:
    sections, _ = _collect(_fixture("minimal_part.xml"))
    for section in sections:
        for block in section.blocks:
            assert block.element.getparent() is None
            assert block.element.tail is None
            assert block.local_name == local_name(block.element.tag)
    paragraph = _by_id(sections, "chapter_1").blocks[0]
    assert paragraph == Block("para", paragraph.element)
    name, element = paragraph
    assert (name, element is paragraph.element) == ("para", True)


def test_blocks_stay_valid_after_the_source_tree_is_released() -> None:
    sections, _ = _collect(_fixture("minimal_part.xml"))
    gc.collect()
    table_block = _by_id(sections, "chapter_1").blocks[2]
    table = parse_table(table_block.element)
    assert header_texts(table) == ["Column One", "Column Two"]
    assert [row_texts(row) for row in table.rows] == [
        ["Column One", "Column Two"],
        ["alpha", "beta"],
    ]
    assert element_text(_by_id(sections, "sect_1.1.1").blocks[0].element) == (
        "Text of the deepest section."
    )
    assert re.match(rb"<ns\d+:table [^>]*xml:id=\"table_1-1\"", etree.tostring(table_block.element))


def test_block_and_section_types() -> None:
    sections, _ = _collect(_fixture("minimal_part.xml"))
    section = sections[0]
    assert dataclasses.is_dataclass(NodeInfo) and dataclasses.is_dataclass(SectionContent)
    assert Block._fields == ("local_name", "element")
    with pytest.raises(dataclasses.FrozenInstanceError):
        section.index = 99  # type: ignore[misc]
    with pytest.raises(dataclasses.FrozenInstanceError):
        section.info.label = "x"  # type: ignore[misc]
    assert {CHAPTER, CHAPTER, OUTER} == {CHAPTER, OUTER}


def test_tables_are_parsed_from_blocks() -> None:
    sections, _ = _collect(_fixture("iod_modules_like.xml"))
    tables = [parse_table(block.element) for block in _by_id(sections, "sect_A.1.1").blocks[1:]]
    assert [(table.xml_id, table.n_rows, table.n_cols) for table in tables] == [
        ("table_A.1-1", 28, 4),
        ("table_A.1-2", 4, 4),
    ]


def test_on_anchor_receives_every_id_exactly_once() -> None:
    sections, anchors = _collect(_fixture("minimal_part.xml"))
    ids = [anchor.xml_id for anchor in anchors]
    expected = XML_ID_PATTERN.findall(_fixture("minimal_part.xml").read_text(encoding="utf-8"))
    assert len(expected) == 13
    assert len(ids) == len(set(ids)) == 13
    assert Counter(ids) == Counter(expected)
    assert {anchor.part for anchor in anchors} == {"PS3.99"}
    assert len(sections) == 4


def test_on_anchor_sequence_kinds_labels_titles_and_section_ids() -> None:
    _, anchors = _collect(_fixture("minimal_part.xml"))
    assert [(a.xml_id, a.kind, a.label, a.title, a.section_id) for a in anchors] == [
        ("sect_1.1.1", "section", "1.1.1", "Deepest Section", "sect_1.1.1"),
        (P3, "para", "", "", "sect_1.1.1"),
        ("eq_1.1.1-1", "equation", "", "", "sect_1.1.1"),
        ("figure_1-1", "figure", "1-1", "An Invented Figure", "sect_1.1.1"),
        ("sect_1.1", "section", "1.1", "First Nested Section", "sect_1.1"),
        (P2, "para", "", "", "sect_1.1"),
        ("note_1.1-1", "note", "", "", "sect_1.1"),
        (P4, "para", "", "", "sect_1.1"),
        ("example_1-1", "example", "", "An Invented Example", "sect_1.1"),
        ("chapter_1", "chapter", "1", "Invented Overview", "chapter_1"),
        (P1, "para", "", "", "chapter_1"),
        ("table_1-1", "table", "1-1", "An Invented Caption", "chapter_1"),
        ("PS3.99", "book", "PS3.99", "PS3.99", "PS3.99"),
    ]


def test_anchors_are_reported_before_their_section_is_yielded(tmp_path: Path) -> None:
    log: list[tuple[str, str]] = []
    body = _titled(
        "chapter",
        "c",
        "C",
        inner=(
            _para("p1", "a")
            + _titled("section", "s", "S", inner=_para("p2", "b"))
            + _para("p3", "c")
        ),
    )
    path = _write(tmp_path / "part.xml", _document(body))
    for section in iter_sections(path, lambda _part, xml_id, *_: log.append(("anchor", xml_id))):
        log.append(("section", section.info.xml_id))
    assert log == [
        ("anchor", "s"),
        ("anchor", "p2"),
        ("section", "s"),
        ("anchor", "c"),
        ("anchor", "p1"),
        ("anchor", "p3"),
        ("section", "c"),
        ("anchor", "PS3.99"),
        ("section", "PS3.99"),
    ]


def test_top_level_anchors_belong_to_the_book(tmp_path: Path) -> None:
    sections, anchors = _stream(
        tmp_path,
        _document(
            "<title>T</title>"
            + _titled("chapter", "c", "C")
            + _titled("preface", "pre", "Invented Preface", inner=_para("p1", "a"))
            + _titled("colophon", "colo", inner=_para("p2", "b"))
        ),
    )
    book = _by_id(sections, "PS3.99")
    assert [block.local_name for block in book.blocks] == ["preface", "colophon"]
    assert [(a.xml_id, a.kind, a.title, a.section_id) for a in anchors] == [
        ("c", "chapter", "C", "c"),
        ("PS3.99", "book", "T", "PS3.99"),
        ("pre", "other", "Invented Preface", "PS3.99"),
        ("p1", "para", "", "PS3.99"),
        ("colo", "other", "", "PS3.99"),
        ("p2", "para", "", "PS3.99"),
    ]


def test_anchor_kinds_form_the_closed_set(tmp_path: Path) -> None:
    chapter = _titled(
        "chapter",
        "chapter_A",
        "Kinds",
        inner="".join(
            [
                _titled("section", "sect_1", inner=_para("p", "text")),
                _para("p2", "text"),
                _one_row_table("t1", "T-1", "C"),
                _one_row_table("t2", kind="informaltable"),
                _titled("figure", "f1", "Figure Title"),
                '<informalfigure xml:id="f2"/>',
                _titled("example", "e1", "Example Title"),
                *[_titled(kind, f"n{n}", inner=_para()) for n, kind in enumerate(NOTE_ELEMENTS, 1)],
                _titled("equation", "q1", "Equation Title"),
                f'<informalequation xml:id="q2"><math xmlns="{MATHML_NS}">'
                '<mi xml:id="m1">x</mi></math></informalequation>',
                _titled("sidebar", "s1", inner=_para()),
                '<glossentry xml:id="g1"><glossterm>term</glossterm></glossentry>',
                _titled("biblioentry", "b1", "Biblio Title"),
            ]
        ),
    )
    entry = '<glossentry xml:id="{}"><glossterm>term</glossterm></glossentry>'
    body = (
        chapter
        + _titled("glossary", "gl", inner=entry.format("g2"))
        + _titled("bibliography", "bi", inner=_titled("biblioentry", "b2", "Biblio Title"))
    )
    _, anchors = _stream(tmp_path, _document(body))
    kinds = {anchor.xml_id: anchor.kind for anchor in anchors}
    assert kinds == {
        "PS3.99": "book",
        "chapter_A": "chapter",
        "sect_1": "section",
        "p": "para",
        "p2": "para",
        "t1": "table",
        "t2": "table",
        "f1": "figure",
        "f2": "figure",
        "e1": "example",
        "n1": "note",
        "n2": "note",
        "n3": "note",
        "n4": "note",
        "n5": "note",
        "q1": "equation",
        "q2": "equation",
        "m1": "other",
        "s1": "other",
        "g1": "glossentry",
        "b1": "biblioentry",
        "gl": "other",
        "g2": "glossentry",
        "bi": "other",
        "b2": "biblioentry",
    }
    assert set(kinds.values()) == set(ANCHOR_KINDS)
    by_id = {anchor.xml_id: anchor for anchor in anchors}
    assert by_id["t1"].label == "T-1"
    assert by_id["t1"].title == "C"
    assert by_id["t2"].title == ""
    assert by_id["f1"].title == "Figure Title"
    assert by_id["e1"].title == "Example Title"
    assert by_id["q1"].title == "Equation Title"
    assert by_id["b1"].title == "Biblio Title"
    assert by_id["m1"].section_id == "chapter_A"
    assert by_id["g2"].section_id == "gl"


def test_anchor_kind_helper() -> None:
    root = etree.fromstring(
        _document('<para xml:id="p"/><x:td xmlns:x="urn:x" xml:id="d"/>').encode(), make_parser()
    )
    assert anchor_kind(root[0]) == "para"
    assert anchor_kind(root[1]) == "other"
    assert anchor_kind(etree.Comment("para")) == "other"
    foreign_table = etree.fromstring(b'<table xmlns="urn:x"/>', make_parser())
    assert anchor_kind(foreign_table) == "table"


def test_reader_constants() -> None:
    assert ANCHOR_KINDS == (
        "book",
        "chapter",
        "section",
        "table",
        "figure",
        "example",
        "glossentry",
        "biblioentry",
        "note",
        "equation",
        "para",
        "other",
    )
    assert SECTION_ELEMENTS == ("chapter", "section", "glossary", "bibliography")
    assert TITLE_ELEMENTS == ("title", "subtitle")


@pytest.mark.parametrize("name", FIXTURE_NAMES)
def test_every_xml_id_of_the_fixtures_is_reported_exactly_once(name: str) -> None:
    sections, anchors = _collect(_fixture(name))
    expected = XML_ID_PATTERN.findall(_fixture(name).read_text(encoding="utf-8"))
    ids = [anchor.xml_id for anchor in anchors]
    assert len(expected) > 0
    assert len(ids) == len(expected)
    assert Counter(ids) == Counter(expected)
    assert len({section.index for section in sections}) == len(sections)
    assert all(anchor.section_id for anchor in anchors)
    assert all(anchor.part == "PS3.99" for anchor in anchors)


def test_elements_without_ids_are_not_reported(tmp_path: Path) -> None:
    body = "<title>T</title>" + _titled("chapter", label="7", title="C", inner=_para("p1"))
    sections, anchors = _stream(tmp_path, _document(body, attributes=""))
    assert [(a.xml_id, a.kind, a.section_id) for a in anchors] == [("p1", "para", "")]
    assert [section.info for section in sections] == [
        NodeInfo("chapter", "7", "C", ""),
        NodeInfo("book", "", "T", ""),
    ]


def test_ids_on_titles_are_reported_before_the_blocks(tmp_path: Path) -> None:
    body = (
        '<chapter xml:id="c"><title xml:id="t">T</title><subtitle xml:id="sub">S</subtitle>'
        '<para xml:id="p">x</para></chapter>'
    )
    _, anchors = _stream(tmp_path, _document(body))
    assert [(a.xml_id, a.kind, a.section_id) for a in anchors] == [
        ("c", "chapter", "c"),
        ("t", "other", "c"),
        ("sub", "other", "c"),
        ("p", "para", "c"),
        ("PS3.99", "book", "PS3.99"),
    ]


def test_section_without_title_or_content(tmp_path: Path) -> None:
    body = '<chapter xml:id="c" status="1"><section xml:id="s"/><para>x</para></chapter>'
    sections, anchors = _stream(tmp_path, _document(body))
    inner = _by_id(sections, "s")
    assert inner.info == NodeInfo("section", "", "", "s")
    assert inner.blocks == []
    assert inner.parents == [NodeInfo("chapter", "", "", "c")]
    assert _names(sections, "c") == ["para"]
    assert [anchor.xml_id for anchor in anchors] == ["s", "c", "PS3.99"]


def test_first_title_wins_and_inline_markup_is_joined(tmp_path: Path) -> None:
    body = (
        '<chapter xml:id="c"><title>First\n   <emphasis>Bold</emphasis>   title</title>'
        "<title>Second</title><para>x</para></chapter>"
    )
    sections, _ = _stream(tmp_path, _document(body))
    assert _by_id(sections, "c").info.title == "First Bold title"
    assert _names(sections, "c") == ["para"]


def test_subtitle_is_not_a_block_but_part_of_the_info(tmp_path: Path) -> None:
    body = '<chapter xml:id="c"><title>T</title><subtitle>S</subtitle></chapter>'
    sections, _ = _stream(tmp_path, _document(body))
    assert _by_id(sections, "c").info == NodeInfo("chapter", "", "T", "c", "S")
    assert _names(sections, "c") == []
    assert _names(sections, "PS3.99") == []


def test_comments_and_processing_instructions_are_not_blocks(tmp_path: Path) -> None:
    body = (
        '<!-- hidden --><chapter xml:id="c"><title>T</title><?pi data?><para>a</para>'
        "<!-- between --><para>b</para></chapter>"
    )
    sections, _ = _stream(tmp_path, _document(body))
    assert _names(sections, "c") == ["para", "para"]
    assert _names(sections, "PS3.99") == []


def test_section_nested_inside_a_block(tmp_path: Path) -> None:
    body = _titled(
        "chapter",
        "c",
        "C",
        inner=_titled(
            "note",
            "n",
            inner=(
                _para("p1", "before")
                + _titled("section", "inner", "Inner", inner=_para("p2", "in"))
            ),
        ),
    )
    sections, anchors = _stream(tmp_path, _document(body))
    inner = _by_id(sections, "inner")
    assert inner.parents == [NodeInfo("chapter", "", "C", "c")]
    assert inner.info.title == "Inner"
    note = _by_id(sections, "c").blocks[0].element
    assert [local_name(node.tag) for node in note] == ["para", "section"]
    assert len(note[1]) == 0
    assert note[1].get(XML_ID_ATTR) is None
    assert [anchor.xml_id for anchor in anchors] == ["inner", "p2", "c", "n", "p1", "PS3.99"]


def test_deeply_nested_sections(tmp_path: Path) -> None:
    depth = 300
    opening = "".join(f'<section xml:id="s{n}"><title>t</title>' for n in range(depth))
    sections, anchors = _stream(tmp_path, _document(opening + "</section>" * depth))
    assert len(sections) == depth + 1
    assert [len(section.parents) for section in sections] == list(range(depth - 1, -1, -1)) + [0]
    assert [section.index for section in sections] == list(range(depth, -1, -1))
    assert [anchor.xml_id for anchor in anchors] == [f"s{n}" for n in range(depth - 1, -1, -1)] + [
        "PS3.99"
    ]


def test_section_like_elements_are_matched_by_namespace(tmp_path: Path) -> None:
    foreign = "urn:example:not-docbook"
    body = (
        "<title>Real Title</title>"
        + f'<x:title xmlns:x="{foreign}" xml:id="x0">Not The Book Title</x:title>'
        + _titled(
            "chapter",
            "c",
            "Real Chapter",
            inner=(
                f'<x:title xmlns:x="{foreign}">Not The Chapter Title</x:title>'
                f'<x:section xmlns:x="{foreign}" xml:id="x1">'
                f'<x:para xml:id="x2">x</x:para></x:section>' + _para("p1", "real")
            ),
        )
    )
    sections, anchors = _stream(tmp_path, _document(body))
    assert _by_id(sections, "PS3.99").info == NodeInfo("book", "PS3.99", "Real Title", "PS3.99")
    assert _by_id(sections, "c").info.title == "Real Chapter"
    assert _names(sections, "c") == ["title", "section", "para"]
    assert _names(sections, "PS3.99") == ["title"]
    assert [(a.xml_id, a.kind, a.section_id) for a in anchors] == [
        ("c", "chapter", "c"),
        ("x1", "other", "c"),
        ("x2", "other", "c"),
        ("p1", "para", "c"),
        ("PS3.99", "book", "PS3.99"),
        ("x0", "other", "PS3.99"),
    ]


def test_non_book_root(tmp_path: Path) -> None:
    body = _titled("section", "s", "S", inner=_para("p"))
    sections, anchors = _stream(tmp_path, _document(body, root="article"))
    assert [section.info for section in sections] == [
        NodeInfo("section", "", "S", "s"),
        NodeInfo("article", "PS3.99", "", "PS3.99"),
    ]
    assert [anchor.kind for anchor in anchors] == ["section", "para", "other"]


def test_on_anchor_is_optional_and_part_is_keyword_only(tmp_path: Path) -> None:
    path = _write(tmp_path / "part.xml", _document(_titled("chapter", "c", inner=_para())))
    assert [section.info.xml_id for section in iter_sections(path)] == ["c", "PS3.99"]
    without_callback = iter_sections(str(path), None, part="PS3.16")
    assert [section.info.xml_id for section in without_callback] == ["c", "PS3.99"]
    seen: list[str] = []
    list(iter_sections(path, lambda part, *_: seen.append(part), part="RN"))
    assert seen == ["RN", "RN"]


def test_registry_chapter_holds_its_table_directly() -> None:
    sections, anchors = _collect(_fixture("registry_like.xml"))
    chapter = _by_id(sections, "chapter_6")
    assert chapter.parents == []
    assert _names(sections, "chapter_6") == ["table"]
    table = parse_table(chapter.blocks[0].element)
    assert header_texts(table) == [
        "Tag",
        "Name",
        "Keyword",
        "VR",
        "VM",
        "",
    ]
    assert [anchor.xml_id for anchor in anchors] == ["chapter_6", "table_6-1", "PS3.99"]
    assert anchors[1].label == "6-1"
    assert anchors[1].title == table.caption == "Registry of Synthetic Elements"


def test_iod_sections_and_their_anchors() -> None:
    sections, anchors = _collect(_fixture("iod_modules_like.xml"))
    chapter, iod, modules = (
        _by_id(sections, key) for key in ("chapter_A", "sect_A.1", "sect_A.1.1")
    )
    assert modules.parents == [chapter.info, iod.info]
    assert [section.index for section in (modules, iod, chapter)] == [3, 2, 1]
    assert _names(sections, "sect_A.1") == []
    assert _names(sections, "sect_A.1.1") == ["para", "table", "table"]
    assert _names(sections, "chapter_A") == []
    assert [(a.xml_id, a.kind, a.title, a.section_id) for a in anchors] == [
        ("sect_A.1.1", "section", "Sample Image IOD Modules", "sect_A.1.1"),
        ("para_A.1.1-1", "para", "", "sect_A.1.1"),
        ("table_A.1-1", "table", "Sample Image IOD Modules", "sect_A.1.1"),
        ("table_A.1-2", "table", "Sample Frame Content Macro Attributes", "sect_A.1.1"),
        ("sect_A.1", "section", "Sample Image IOD", "sect_A.1"),
        ("chapter_A", "chapter", "Synthetic Composite IODs", "chapter_A"),
        ("PS3.99", "book", "PS3.99", "PS3.99"),
    ]
    parsed = [parse_table(block.element) for block in modules.blocks[1:]]
    assert [table.caption for table in parsed] == [
        anchors[2].title,
        anchors[3].title,
    ]


def test_informaltable_has_no_anchor() -> None:
    sections, anchors = _collect(_fixture("informaltable.xml"))
    assert _names(sections, "sect_5.1") == ["para", "informaltable"]
    assert parse_table(_by_id(sections, "sect_5.1").blocks[1].element).xml_id == ""
    assert [anchor.xml_id for anchor in anchors] == ["sect_5.1", "chapter_5", "PS3.99"]


def test_glossary_and_bibliography_are_section_like() -> None:
    sections, anchors = _collect(_fixture("glossary_biblio.xml"))
    book, chapter, glossary, bibliography = (
        _by_id(sections, key) for key in ("PS3.99", "chapter_3", "glossary_1", "bibliography_1")
    )
    assert [section.index for section in (book, chapter, glossary, bibliography)] == [0, 1, 2, 3]
    assert glossary.info == NodeInfo("glossary", "", "Glossary of Invented Terms", "glossary_1")
    assert glossary.parents == []
    assert _names(sections, "glossary_1") == ["glossentry"]
    assert bibliography.info == NodeInfo(
        "bibliography", "", "References to Invented Works", "bibliography_1"
    )
    assert _names(sections, "bibliography_1") == ["biblioentry"]
    assert _names(sections, "chapter_3") == ["para"]
    assert book.blocks == []
    assert [(a.xml_id, a.kind, a.title, a.section_id) for a in anchors] == [
        ("chapter_3", "chapter", "Synthetic Definitions", "chapter_3"),
        (P401, "para", "", "chapter_3"),
        ("glossary_1", "other", "Glossary of Invented Terms", "glossary_1"),
        ("gloss_1", "glossentry", "", "glossary_1"),
        ("bibliography_1", "other", "References to Invented Works", "bibliography_1"),
        ("biblio_1-1", "biblioentry", "An Invented Reference", "bibliography_1"),
        ("PS3.99", "book", "PS3.99", "PS3.99"),
    ]


def test_zero_width_space_is_stripped_from_text_and_attributes() -> None:
    sections, anchors = _collect(_fixture("zwsp.xml"))
    chapter, section = _by_id(sections, "chapter_6"), _by_id(sections, "sect_C.1.1")
    assert chapter.info.label == "6"
    assert section.info.label == "C.1.1"
    assert section.info.title == "Specific Character Set"
    paragraph, listing, literal, table_block = section.blocks
    assert Z in "".join(paragraph.element.itertext())
    assert element_text(paragraph.element) == (
        "The keyword SpecificCharacterSet selects the character repertoire of an invented "
        "data set. It may be repeated."
    )
    assert element_text(literal.element) == "An invisible separator inside a literal: Table 3."
    table = parse_table(table_block.element)
    assert table.label == "C.1-1"
    assert row_texts(table.rows[0]) == ["SpecificCharacterSet", "(0008,0005)"]
    by_id = {anchor.xml_id: anchor for anchor in anchors}
    assert by_id["table_C.1-1"].label == "C.1-1"
    assert by_id["sect_C.1.1"].label == "C.1.1"
    assert by_id["chapter_6"].label == "6"


def test_whitespace_is_collapsed_in_prose_but_not_in_verbatim_blocks() -> None:
    sections, _ = _collect(_fixture("zwsp.xml"))
    listing = _by_id(sections, "sect_C.1.1").blocks[1]
    assert listing.local_name == "programlisting"
    assert element_text(listing.element, collapse=False) == (
        "  if (a == b) {\n      return   one;\n  }"
    )
    assert element_text(listing.element) == "if (a == b) { return one; }"


@pytest.mark.parametrize("name", FIXTURE_NAMES)
def test_read_book_info(name: str) -> None:
    """The root's label, title, subtitle and id are read without the body."""
    expected = _book_of(name)
    assert read_book_info(_fixture(name)) == expected
    assert expected.subtitle.startswith("DICOM PS3.99 2026z - ")
    sections, _ = _collect(_fixture(name))
    assert _by_id(sections, "PS3.99").info == expected


def test_read_book_info_stops_before_the_body(tmp_path: Path) -> None:
    head = _document("<title>PS3.99</title><subtitle>DICOM PS3.99 2026z - Synthetic</subtitle>")
    path = _write(tmp_path / "part.xml", head.replace("</book>", "<chapter><para>unterminated"))
    assert read_book_info(path) == NodeInfo(
        "book", "PS3.99", "PS3.99", "PS3.99", "DICOM PS3.99 2026z - Synthetic"
    )
    path.unlink()


def test_read_book_info_without_a_subtitle(tmp_path: Path) -> None:
    head = _document("<title>Title Only</title>", attributes=' xml:id="b1"')
    path = _write(tmp_path / "part.xml", head.replace("</book>", "<chapter><para>unterminated"))
    assert read_book_info(path) == NodeInfo("book", "", "Title Only", "b1")


def test_read_book_info_of_a_root_without_id_or_label(tmp_path: Path) -> None:
    body = "<title>T</title><subtitle>S</subtitle>"
    path = _write(tmp_path / "part.xml", _document(body, root="article", attributes=""))
    assert read_book_info(path) == NodeInfo("article", "", "T", "", "S")


def test_read_book_info_reads_non_ascii_paths(tmp_path: Path) -> None:
    document = _document("<title>T</title><subtitle>S</subtitle>")
    path = _write(tmp_path / "часть" / "книга.xml", document)
    assert read_book_info(path) == NodeInfo("book", "PS3.99", "T", "PS3.99", "S")


def test_read_book_info_rejects_a_broken_prolog(tmp_path: Path) -> None:
    path = _write(tmp_path / "part.xml", f'<?xml version="1.0"?>\n<book xmlns="{NS}"><title>broken')
    with pytest.raises(etree.XMLSyntaxError):
        read_book_info(path)


def test_read_book_info_rejects_a_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        read_book_info(tmp_path / "missing.xml")


def test_malformed_xml_raises_and_never_hangs(tmp_path: Path) -> None:
    complete = _fixture("minimal_part.xml").read_bytes()
    truncated = _write_bytes(tmp_path / "truncated.xml", complete[: int(len(complete) * 0.6)])
    with pytest.raises(etree.XMLSyntaxError):
        list(iter_sections(truncated))


def test_broken_markup_inside_the_body_raises(tmp_path: Path) -> None:
    body = '<chapter xml:id="c"><para>a</td></chapter>'
    path = _write(tmp_path / "part.xml", _document(body))
    with pytest.raises(etree.XMLSyntaxError):
        list(iter_sections(path))


def test_external_entities_are_neither_loaded_nor_expanded(tmp_path: Path) -> None:
    body = (
        '<!DOCTYPE book [ <!ENTITY external SYSTEM "external-value.txt"> ]>\n'
        f'<book xmlns="{NS}" label="PS3.99" xml:id="PS3.99"><title>PS3.99</title>'
        + _titled("chapter", "c", "C", inner='<para xml:id="p">Left &external; right</para>')
        + "</book>\n"
    )
    path = _write(tmp_path / "part.xml", body)
    _write(tmp_path / "external-value.txt", EXTERNAL_VALUE)
    sections, anchors = _collect(path)
    paragraph = _by_id(sections, "c").blocks[0].element
    assert element_text(paragraph) == "Left right"
    assert EXTERNAL_VALUE not in etree.tostring(paragraph, encoding="unicode")
    assert [anchor.xml_id for anchor in anchors] == ["c", "p", "PS3.99"]
    path.unlink()


def test_streaming_never_opens_the_file_before_the_first_iteration(tmp_path: Path) -> None:
    path = _write(tmp_path / "part.xml", _document("<title>T</title>"))
    sections = iter_sections(path)
    path.unlink()
    with pytest.raises(FileNotFoundError):
        next(sections)


def test_input_file_is_closed_after_the_last_section(tmp_path: Path) -> None:
    path = _write(tmp_path / "part.xml", _document("<title>T</title>" + _titled("chapter", "c")))
    assert len(list(iter_sections(path))) == 2
    path.unlink()


def test_input_file_is_closed_when_the_consumer_stops_early(tmp_path: Path) -> None:
    body = "<title>T</title>" + _titled("chapter", "c") + _titled("chapter", "d")
    path = _write(tmp_path / "part.xml", _document(body))
    sections = iter_sections(path)
    assert isinstance(sections, Generator)
    assert next(sections).info.xml_id == "c"
    sections.close()
    path.unlink()


def test_input_file_is_closed_when_the_generator_is_dropped(tmp_path: Path) -> None:
    path = _write(tmp_path / "part.xml", _document("<title>T</title>" + _titled("chapter", "c")))
    sections = iter_sections(path)
    next(sections)
    del sections
    gc.collect()
    path.unlink()


def test_input_file_is_closed_after_a_syntax_error(tmp_path: Path) -> None:
    path = _write(tmp_path / "part.xml", _document("<title>T</title><chapter><para>broken"))
    with pytest.raises(etree.XMLSyntaxError):
        list(iter_sections(path))
    gc.collect()
    path.unlink()


def test_input_file_is_closed_when_the_callback_raises(tmp_path: Path) -> None:
    path = _write(tmp_path / "part.xml", _document("<title>T</title>" + _titled("chapter", "c")))

    def failing(part: str, *_: str) -> None:
        raise RuntimeError("consumer failed")

    with pytest.raises(RuntimeError, match="consumer failed"):
        list(iter_sections(path, failing))
    path.unlink()


def test_missing_file_raises_file_not_found(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        list(iter_sections(tmp_path / "missing.xml"))


def test_duplicate_xml_ids_raise_and_the_file_is_closed(tmp_path: Path) -> None:
    """libxml2 rejects a repeated ``xml:id`` without any DTD; the error is not masked."""
    body = '<chapter xml:id="c"><para xml:id="p">a</para><para xml:id="p">b</para></chapter>'
    path = _write(tmp_path / "part.xml", _document(body))
    with pytest.raises(etree.XMLSyntaxError, match="(?i)already (defined|used)") as caught:
        list(iter_sections(path))
    assert type(caught.value) is etree.XMLSyntaxError
    assert "ID p" in str(caught.value)
    assert caught.value.__context__ is None
    assert caught.value.__cause__ is None
    os.replace(path, path)
    path.unlink()


def _stream_whole(path: Path) -> None:
    """Consume ``iter_sections`` to its end."""
    list(iter_sections(path))


@pytest.mark.parametrize("stream", [_stream_whole, read_book_info], ids=["stream", "info"])
@pytest.mark.parametrize(
    ("path_kind", "expected"),
    [("missing", FileNotFoundError), ("directory", DIRECTORY_ERROR)],
    ids=["missing", "directory"],
)
def test_an_unopenable_path_raises_the_original_os_error(
    tmp_path: Path, stream: Callable[[Path], object], path_kind: str, expected: type[OSError]
) -> None:
    """The ``OSError`` of ``open`` reaches the caller unchanged; nothing masks it."""
    path = tmp_path / "missing.xml" if path_kind == "missing" else tmp_path
    with pytest.raises(expected) as caught:
        stream(path)
    assert type(caught.value) is expected
    assert caught.value.__context__ is None
    assert caught.value.__cause__ is None
    assert caught.value.filename == str(path)


def test_a_failing_parser_setup_propagates_unchanged_and_closes_the_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An error raised while the parser is set up is neither masked nor leaves the file open."""
    path = _write(tmp_path / "part.xml", _document("<title>T</title>" + _titled("chapter", "c")))

    def failing(source: object, events: Sequence[str] = ("start", "end")) -> NoReturn:
        raise RuntimeError("parser setup failed")

    monkeypatch.setattr(reader, "open_iterparse", failing)
    for stream in (_stream_whole, read_book_info):
        with pytest.raises(RuntimeError, match="^parser setup failed$") as caught:
            stream(path)
        assert type(caught.value) is RuntimeError
        assert caught.value.__context__ is None
        assert caught.value.__cause__ is None
        os.replace(path, path)
    path.unlink()


PARAGRAPHS_PER_SECTION: Final = 6
TABLE_ROWS: Final = 8
TABLE_COLUMNS: Final = 4
REGISTRY_ROWS: Final = 5270
REGISTRY_COLUMNS: Final = 6


def _generate_part(path: Path, chapters: int, sections_per_chapter: int) -> int:
    """Write a synthetic part shaped like the real ones; return its section-like count.

    The part starts with a registry-like chapter holding one table of ``REGISTRY_ROWS``
    rows directly under it, followed by ``chapters`` chapters of ``sections_per_chapter``
    sections each; every section has a title, paragraphs with inline markup and one
    table. Paragraphs and tables carry ``xml:id`` attributes as in the real source. The
    count covers chapters and sections, without the book.
    """
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        write = handle.write
        write(
            '<?xml version="1.0" encoding="UTF-8"?>\n'
            f'<book xmlns="{NS}" label="PS3.99" version="5.0" xml:id="PS3.99">\n'
            "<title>PS3.99</title>\n"
            "<subtitle>DICOM PS3.99 2026z - Generated Performance Fixture</subtitle>\n"
        )
        head = "".join(f"<th><para>Column {c}</para></th>" for c in range(REGISTRY_COLUMNS))
        write(
            '<chapter label="6" status="1" xml:id="chapter_registry">\n'
            "<title>Generated Registry Chapter</title>\n"
            '<table frame="box" label="6-1" rules="all" xml:id="table_registry">\n'
            "<caption>Generated Registry</caption>\n"
            f"<thead><tr>{head}</tr></thead>\n<tbody>\n"
        )
        for row in range(REGISTRY_ROWS):
            cells = "".join(
                f'<td align="left" colspan="1" rowspan="1"><para xml:id="para_reg_{row}_{c}">'
                f"Registry value {row}-{c} of a moderate length.</para></td>"
                for c in range(REGISTRY_COLUMNS)
            )
            write(f'<tr valign="top">{cells}</tr>\n')
        write("</tbody></table>\n</chapter>\n")
        filler = "with several plain words and an invented statement " * 5
        for chapter in range(1, chapters + 1):
            write(
                f'<chapter label="{chapter}" status="1" xml:id="chapter_{chapter}">\n'
                f"<title>Generated Chapter {chapter}</title>\n"
            )
            for number in range(1, sections_per_chapter + 1):
                label = f"{chapter}.{number}"
                write(
                    f'<section label="{label}" status="2" xml:id="sect_{label}">\n'
                    f"<title>Generated Section {label}</title>\n"
                )
                for n in range(PARAGRAPHS_PER_SECTION):
                    write(
                        f'<para xml:id="para_{label}_{n}">Generated paragraph {n} of {label} '
                        f'{filler}<emphasis role="bold">bold</emphasis> and '
                        f"<literal>value-{n}</literal>.</para>\n"
                    )
                head = "".join(f"<th><para>Column {c}</para></th>" for c in range(TABLE_COLUMNS))
                write(
                    f'<table frame="box" label="{label}-1" rules="all" xml:id="table_{label}-1">\n'
                    f"<caption>Generated Table {label}</caption>\n"
                    f"<thead><tr>{head}</tr></thead>\n<tbody>\n"
                )
                for row in range(TABLE_ROWS):
                    cells = "".join(
                        f'<td align="left"><para xml:id="para_{label}_{row}_{c}">'
                        f"Cell {label}-{row}-{c} holds an invented value "
                        "of a moderate length for the fixture.</para></td>"
                        for c in range(TABLE_COLUMNS)
                    )
                    write(f"<tr>{cells}</tr>\n")
                write("</tbody></table>\n</section>\n")
            write(
                f'<para xml:id="para_chapter_{chapter}">Closing paragraph of chapter {chapter}.'
                "</para>\n</chapter>\n"
            )
        write("</book>\n")
    return 1 + chapters * (sections_per_chapter + 1)


def _working_set_bytes() -> tuple[int, int] | None:
    """Return ``(peak working set, working set)`` of this process in bytes (Windows only)."""
    if sys.platform != "win32":
        return None
    from ctypes import wintypes

    class _ProcessMemoryCounters(ctypes.Structure):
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

    counters = _ProcessMemoryCounters()
    counters.cb = ctypes.sizeof(_ProcessMemoryCounters)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    psapi = ctypes.WinDLL("psapi", use_last_error=True)
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    psapi.GetProcessMemoryInfo.argtypes = [
        wintypes.HANDLE,
        ctypes.POINTER(_ProcessMemoryCounters),
        wintypes.DWORD,
    ]
    psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
    ok = psapi.GetProcessMemoryInfo(
        kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb
    )
    if not ok:
        return None
    return int(counters.PeakWorkingSetSize), int(counters.WorkingSetSize)


def _peak_rss_elsewhere() -> int | None:
    """Return the peak resident set size in bytes on platforms that have ``resource``."""
    if sys.platform == "win32":
        return None
    try:
        import resource
    except ImportError:
        return None
    max_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(max_rss) if sys.platform == "darwin" else int(max_rss) * 1024


def _megabytes(value: int | None) -> str:
    """Format a byte count in MiB, or ``n/a`` when it is unknown."""
    return "n/a" if value is None else f"{value / 2**20:.1f} MiB"


@pytest.mark.slow
def test_streaming_a_generated_25_mb_part_stays_fast_and_small(tmp_path: Path) -> None:
    path = tmp_path / "generated_part.xml"
    chapters, sections_per_chapter = 180, 20
    generated = _generate_part(path, chapters, sections_per_chapter)
    sections_written = chapters * sections_per_chapter
    size_mb = path.stat().st_size / 1e6
    assert size_mb >= 25.0, f"the fixture is only {size_mb:.1f} MB"

    counted = {"anchors": 0, "rows": 0, "tables": 0, "cell_blocks": 0}

    def on_anchor(*_args: str) -> None:
        counted["anchors"] += 1

    started = time.perf_counter()
    yielded = 0
    registry: dict[str, int] = {}
    for section in iter_sections(path, on_anchor, part="PS3.99"):
        for block in section.blocks:
            if block.local_name == "table":
                table = parse_table(block.element)
                counted["tables"] += 1
                counted["rows"] += table.n_rows
                counted["cell_blocks"] += sum(
                    len(cell.blocks) for row in table.rows for cell in row
                )
                if section.info.xml_id == "chapter_registry":
                    registry = {
                        "blocks": len(section.blocks),
                        "rows": table.n_rows,
                        "cols": table.n_cols,
                    }
                del table
            else:
                element_text(block.element)
        yielded += 1
    seconds = time.perf_counter() - started
    memory = _working_set_bytes()
    peak = memory[0] if memory is not None else _peak_rss_elsewhere()
    rss = memory[1] if memory is not None else peak
    print(
        f"slow test: fixture {size_mb:.1f} MB, {yielded} sections, {counted['anchors']} anchors, "
        f"{counted['rows']} grid rows, {seconds:.1f} s, peak RSS {_megabytes(peak)}, "
        f"RSS after processing {_megabytes(rss)}"
    )

    assert yielded == generated + 1
    expected_anchors = (
        2
        + generated
        + sections_written * (PARAGRAPHS_PER_SECTION + 1 + TABLE_ROWS * TABLE_COLUMNS)
        + chapters
        + REGISTRY_ROWS * REGISTRY_COLUMNS
    )
    assert counted["anchors"] == expected_anchors
    assert counted["tables"] == sections_written + 1
    assert counted["rows"] == sections_written * (TABLE_ROWS + 1) + REGISTRY_ROWS + 1
    registry_cells = (REGISTRY_ROWS + 1) * REGISTRY_COLUMNS
    assert (
        counted["cell_blocks"]
        == sections_written * (TABLE_ROWS + 1) * TABLE_COLUMNS + registry_cells
    )
    assert registry == {"blocks": 1, "rows": REGISTRY_ROWS + 1, "cols": REGISTRY_COLUMNS}
    assert seconds < TIME_LIMIT_SECONDS, f"streaming took {seconds:.1f} s"
    if peak is not None:
        assert peak < RSS_LIMIT_BYTES, f"peak RSS {_megabytes(peak)}"
    if rss is not None:
        assert rss < RSS_LIMIT_BYTES, f"RSS after processing {_megabytes(rss)}"
