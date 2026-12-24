"""Unit tests of ``dicom_docs_mcp.docbook.xmlutil``.

Namespace helpers, the hardened parser factory and the text normalization of decision D16.
"""

from __future__ import annotations

import gc
import os
from pathlib import Path
from typing import BinaryIO, Final

import lxml.etree as etree
import pytest

from dicom_docs_mcp.docbook.xmlutil import (
    BLOCK_ELEMENTS,
    DOCBOOK_NS,
    MATHML_NS,
    PARSER_OPTIONS,
    VERBATIM_ELEMENTS,
    XML_ID_ATTR,
    XML_NS,
    element_text,
    is_docbook,
    is_mathml,
    is_table_element,
    local_name,
    make_parser,
    namespace,
    normalize_attribute,
    normalize_text,
    open_iterparse,
)

Source = str | os.PathLike[str] | BinaryIO

NS_DECL: Final = 'xmlns="http://docbook.org/ns/docbook"'
EXTERNAL_VALUE: Final = "EXTERNAL-VALUE"
DOCTYPE_WITH_ENTITIES: Final = f"""<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE book [
  <!ENTITY external SYSTEM "external-value.txt">
  <!ENTITY inner "INNER-VALUE">
]>
<book {NS_DECL}>
  <title>Before &inner; after</title>
  <para xml:id="para_1">Left &external; right</para>
</book>
"""
BOOK: Final = (
    f'<book {NS_DECL} xml:id="book_1"><title>Title</title>'
    '<chapter xml:id="chapter_1"><para xml:id="para_1">Text</para></chapter></book>'
)


def _write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _parse(xml: str) -> etree._Element:
    """Parse ``xml`` with the hardened parser and return the root."""
    return etree.fromstring(xml.encode("utf-8"), make_parser())


def _fragment(xml: str) -> etree._Element:
    """Return the first child of ``xml`` wrapped in a root with the DocBook namespace."""
    return _parse(f"<root {NS_DECL}>{xml}</root>")[0]


def _names(source: Source) -> list[str]:
    """Return the local names of the ``end`` events of a document."""
    return [local_name(element.tag) for _, element in open_iterparse(source, events=("end",))]


def test_local_name_and_namespace_split_a_namespaced_tag() -> None:
    tag = f"{{{DOCBOOK_NS}}}chapter"
    assert local_name(tag) == "chapter"
    assert namespace(tag) == DOCBOOK_NS


def test_local_name_and_namespace_of_a_plain_tag() -> None:
    assert local_name("td") == "td"
    assert namespace("td") == ""


def test_local_name_and_namespace_of_other_nodes() -> None:
    assert local_name(etree.Comment("hidden").tag) == ""
    assert local_name(etree.ProcessingInstruction("pi", "data").tag) == ""
    assert local_name(None) == ""
    assert namespace(etree.Comment("hidden").tag) == ""


def test_namespace_constants_come_from_the_project_constants() -> None:
    assert DOCBOOK_NS == "http://docbook.org/ns/docbook"
    assert XML_NS == "http://www.w3.org/XML/1998/namespace"
    assert XML_ID_ATTR == f"{{{XML_NS}}}id"
    assert MATHML_NS == "http://www.w3.org/1998/Math/MathML"


def test_parser_options_are_the_hardened_ones() -> None:
    assert dict(PARSER_OPTIONS) == {
        "resolve_entities": False,
        "no_network": True,
        "load_dtd": False,
        "huge_tree": True,
        "recover": False,
    }


def test_namespace_predicates_match_docbook_and_mathml_aware() -> None:
    para = _fragment("<para/>")
    assert is_docbook(para, "para")
    assert not is_docbook(para, "title")
    assert not is_mathml(para, "para")
    math = _fragment(f'<math xmlns="{MATHML_NS}"><mi>x</mi></math>')
    assert is_mathml(math[0], "mi")
    assert is_mathml(math, "math")
    assert not is_docbook(math[0], "mi")
    assert not is_docbook(math, "math")
    assert not is_mathml(_fragment("<math/>"), "math")
    assert not is_mathml(etree.Comment("math"), "math")


def test_table_elements_match_by_local_name_only() -> None:
    docbook_table = _fragment("<table/>")
    foreign_table = _fragment('<table xmlns="http://www.w3.org/1999/xhtml"/>')
    assert is_table_element(docbook_table, "table")
    assert is_table_element(foreign_table, "table")
    assert not is_table_element(docbook_table, "informaltable")
    assert not is_docbook(foreign_table, "table")
    assert not is_table_element(etree.Comment("table"), "table")


def test_make_parser_returns_a_new_parser_for_every_call() -> None:
    first = make_parser()
    assert first is not None
    assert first is not make_parser()


def test_parser_never_resolves_entities(tmp_path: Path) -> None:
    directory = tmp_path / "данные"
    path = _write(directory / "book.xml", DOCTYPE_WITH_ENTITIES)
    _write(directory / "external-value.txt", EXTERNAL_VALUE)
    root = etree.fromstring(path.read_bytes(), make_parser())
    title, para = root[0], root[1]
    assert element_text(title) == "Before after"
    assert element_text(para) == "Left right"
    streamed = [
        element
        for _, element in open_iterparse(path, events=("end",))
        if isinstance(element.tag, str) and local_name(element.tag) == "para"
    ]
    assert [element_text(element) for element in streamed] == ["Left right"]


def test_parser_refuses_to_recover_from_broken_markup() -> None:
    with pytest.raises(etree.XMLSyntaxError):
        etree.fromstring(f"<book {NS_DECL}><para>broken</book>".encode(), make_parser())


def test_parser_accepts_documents_deeper_than_the_libxml2_limit() -> None:
    depth = 2000
    xml = f"<book {NS_DECL}><para>" + "<emphasis>" * depth + "x" + "</emphasis>" * depth
    xml += "</para></book>"
    assert element_text(_parse(xml)) == "x"


def test_open_iterparse_reports_start_and_end_events(tmp_path: Path) -> None:
    path = _write(tmp_path / "book.xml", BOOK)
    events = [
        (event, local_name(element.tag))
        for event, element in open_iterparse(path)
        if isinstance(element.tag, str)
    ]
    assert events == [
        ("start", "book"),
        ("start", "title"),
        ("end", "title"),
        ("start", "chapter"),
        ("start", "para"),
        ("end", "para"),
        ("end", "chapter"),
        ("end", "book"),
    ]


def test_open_iterparse_accepts_paths_and_file_handles(tmp_path: Path) -> None:
    path = _write(tmp_path / "book.xml", BOOK)
    expected = ["title", "para", "chapter", "book"]
    assert _names(path) == expected
    assert _names(str(path)) == expected
    with path.open("rb") as handle:
        assert _names(handle) == expected
        assert handle.closed is False
    assert handle.closed is True


def test_open_iterparse_accepts_a_non_ascii_path(tmp_path: Path) -> None:
    path = _write(tmp_path / "část" / "книга.xml", BOOK)
    assert _names(path) == ["title", "para", "chapter", "book"]


def test_open_iterparse_closes_a_path_once_the_document_is_consumed(tmp_path: Path) -> None:
    path = _write(tmp_path / "book.xml", BOOK)
    assert _names(path) == ["title", "para", "chapter", "book"]
    path.unlink()


def test_open_iterparse_closes_a_path_when_the_iteration_stops_early(tmp_path: Path) -> None:
    path = _write(tmp_path / "book.xml", BOOK)
    context = open_iterparse(path, events=("start",))
    assert next(iter(context))[0] == "start"
    del context
    gc.collect()
    path.unlink()


def test_open_iterparse_closes_a_path_after_a_syntax_error(tmp_path: Path) -> None:
    path = _write(tmp_path / "book.xml", f"<book {NS_DECL}><title>broken</book")
    with pytest.raises(etree.XMLSyntaxError):
        _names(path)
    gc.collect()
    path.unlink()


def test_open_iterparse_raises_on_a_truncated_document(tmp_path: Path) -> None:
    path = _write(tmp_path / "book.xml", f"<book {NS_DECL}><title>Title</title><chapter><para>")
    with pytest.raises(etree.XMLSyntaxError):
        for _ in open_iterparse(path):
            pass


def test_open_iterparse_raises_on_an_empty_document(tmp_path: Path) -> None:
    path = _write(tmp_path / "book.xml", "")
    with pytest.raises(etree.XMLSyntaxError):
        _names(path)


def test_open_iterparse_propagates_a_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        _names(tmp_path / "missing.xml")


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Specific\u200bCharacter\u200bSet", "SpecificCharacterSet"),
        ("a\u200bb\u200cc\u200dd\ufeff", "abcd"),
        ("one\u00a0two", "one two"),
        ("  line one\n\tline two  \n", "line one line two"),
        ("", ""),
        ("\n\t ", ""),
        ("\u00a0", ""),
        ("x\u2028y", "x y"),
        ("already normal", "already normal"),
    ],
)
def test_normalize_text_collapses_prose(text: str, expected: str) -> None:
    assert normalize_text(text) == expected
    assert normalize_text(text, collapse=True) == expected


def test_normalize_text_keeps_verbatim_whitespace() -> None:
    text = "  if (a \u200b== b) {\r\n\t\treturn;\r\n  }\u00a0\n"
    expected = "  if (a == b) {\n\t\treturn;\n  } \n"
    assert normalize_text(text, collapse=False) == expected


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("C.7.6.30.1 ", "C.7.6.30.1"),
        ("", ""),
        ("   ", ""),
        ("\u200bA\u200b", "A"),
        ("a\u00a0 b\n c", "a b c"),
        ("Table\u200b 3", "Table 3"),
    ],
)
def test_normalize_attribute_trims_and_collapses(value: str, expected: str) -> None:
    assert normalize_attribute(value) == expected


def test_element_text_joins_inline_nodes_without_inserting_spaces() -> None:
    keyword = _fragment("<para>Specific\u200bCharacter\u200bSet</para>")
    assert element_text(keyword) == "SpecificCharacterSet"
    tag = _fragment("<para>(<literal>0028</literal>,<literal>0002</literal>)</para>")
    assert element_text(tag) == "(0028,0002)"


def test_element_text_keeps_the_spaces_of_the_source() -> None:
    para = _fragment(
        "<para>See <emphasis>note</emphasis>\n        and <xref linkend='x'/> too.</para>"
    )
    assert element_text(para) == "See note and too."


def test_element_text_separates_block_children() -> None:
    cell = _fragment("<td><para>first</para><para>second</para></td>")
    assert element_text(cell) == "first second"
    nested = _fragment(
        "<para>See<itemizedlist><listitem><simpara>one</simpara></listitem>"
        "<listitem><simpara>two</simpara></listitem></itemizedlist>for details</para>"
    )
    assert element_text(nested) == "See one two for details"


def test_element_text_includes_text_around_comments_and_processing_instructions() -> None:
    para = _fragment("<para>a<!-- hidden -->b<?pi data?>c</para>")
    assert element_text(para) == "abc"


def test_element_text_ignores_entity_references() -> None:
    root = _parse(
        f'<!DOCTYPE r [<!ENTITY e "{EXTERNAL_VALUE}">]><r {NS_DECL}><para>a &e; b</para></r>'
    )
    assert element_text(root[0]) == "a b"


def test_element_text_keeps_verbatim_whitespace() -> None:
    listing = _fragment("<programlisting>  a   b\n\tc\u200b\n</programlisting>")
    assert element_text(listing, collapse=False) == "  a   b\n\tc\n"
    assert element_text(listing) == "a b c"


def test_element_text_of_empty_elements_is_empty() -> None:
    assert element_text(_fragment("<para/>")) == ""
    assert element_text(_fragment("<para> \n\u200b </para>")) == ""
    assert element_text(_fragment("<para/>"), collapse=False) == ""


def test_element_text_of_mathml_is_glued_like_inline_markup() -> None:
    equation = _fragment(
        f'<informalequation><math xmlns="{MATHML_NS}"><mi>a</mi><mo>=</mo>'
        "<mfrac><mn>1</mn><mn>2</mn></mfrac></math></informalequation>"
    )
    assert element_text(equation) == "a=12"


def test_element_and_verbatim_sets() -> None:
    assert VERBATIM_ELEMENTS == frozenset({"programlisting", "screen", "literallayout", "synopsis"})
    assert VERBATIM_ELEMENTS <= BLOCK_ELEMENTS
    assert {
        "para",
        "listitem",
        "itemizedlist",
        "table",
        "note",
        "caption",
        "title",
    } <= BLOCK_ELEMENTS
    assert "emphasis" not in BLOCK_ELEMENTS
    assert "link" not in BLOCK_ELEMENTS
