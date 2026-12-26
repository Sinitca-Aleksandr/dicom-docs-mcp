"""Unit tests of ``dicom_docs_mcp.docbook.render``: the DocBook → Markdown renderer.

Every document is written inline and modelled on the markup facts of plan §2.1; all text is
invented, except the captions and section titles the plan quotes as examples.
"""

from __future__ import annotations

import dataclasses
import xml.etree.ElementTree as ET
from collections.abc import Callable
from typing import Any, Final

import lxml.etree as etree
import pytest

import dicom_docs_mcp.docbook
from dicom_docs_mcp.docbook import render, xmlutil
from dicom_docs_mcp.docbook.links import StaticLinkResolver
from dicom_docs_mcp.docbook.reader import Block
from dicom_docs_mcp.docbook.render import (
    RENDER_BLOCK_ELEMENTS,
    RENDER_INLINE_ELEMENTS,
    RenderOptions,
    math_to_text,
    render_block,
    render_blocks,
    render_cell,
    render_inline,
    render_table_markdown,
)
from dicom_docs_mcp.docbook.tables import Cell, Table, parse_table
from dicom_docs_mcp.docbook.xmlutil import MATHML_NS, XML_ID_ATTR, make_parser

NS: Final = "http://docbook.org/ns/docbook"
XLINK: Final = "http://www.w3.org/1999/xlink"
Z: Final = "\u200b"
LQ: Final = "\u201c"
RQ: Final = "\u201d"
FIGURE_URL: Final = "https://example.invalid/figures/invented.svg"
TARGETS: Final = {
    "sect_1": ("section", "1", "Invented Section"),
    "sect_C.7.1.1": ("section", "C.7.1.1", "Invented General Series"),
    "sect_A.3": ("section", "A.3", "Computed Tomography Image IOD"),
    "table_8.8-1": ("table", "8.8-1", "Content Item Macro Attributes"),
    "table_C.7-10": ("table", "C.7-10", "Image Plane Module Attributes"),
    "figure_10-1": ("figure", "10-1", "Invented Figure"),
    "note_1": ("note", "", ""),
    "bib_1": ("biblioentry", "", ""),
    "glossentry_1": ("glossentry", "", ""),
    "para_1": ("para", "", ""),
}
LINKS: Final = {"sect_1": "https://example.invalid/part99.html#sect_1"}
RESOLVER: Final = StaticLinkResolver(TARGETS, LINKS)
WITH_URL: Final = RenderOptions(figure_url=lambda fileref: "https://example.invalid/" + fileref)
INLINE_NAMES: Final = (
    "emphasis literal code guilabel replaceable option parameter sgmltag filename command "
    "computeroutput xref olink link ulink footnote superscript subscript phrase quote trademark "
    "email uri inlinemediaobject abbrev acronym foreignphrase sp"
)
BLOCK_NAMES: Final = (
    "para itemizedlist orderedlist listitem variablelist note tip important warning caution "
    "example figure informalfigure programlisting screen literallayout synopsis glossentry "
    "procedure table informaltable bibliography biblioentry sidebar abstract remark comment "
    "indexterm anchor titleabbrev term glossterm"
)


def _root(inner: str) -> etree._Element:
    """Parse ``inner`` in the DocBook namespace and return the root of the fragment."""
    return etree.fromstring(f'<root xmlns="{NS}">{inner}</root>'.encode(), make_parser())


def _first(inner: str) -> etree._Element:
    """Return the first element of a parsed fragment."""
    return _root(inner)[0]


def _inline(inner: str, resolver: object = None, options: RenderOptions | None = None) -> str:
    """Return the inline rendering of ``inner`` inside a paragraph."""
    return render_inline(_first(f"<para>{inner}</para>"), resolver, options)  # type: ignore[arg-type]


def _block(inner: str, resolver: object = None, options: RenderOptions | None = None) -> str:
    """Return the block rendering of ``inner``."""
    return render_block(_first(inner), resolver, options)  # type: ignore[arg-type]


def _math(inner: str) -> etree._Element:
    """Return a MathML ``math`` element around ``inner``."""
    return etree.fromstring(f'<math xmlns="{MATHML_NS}">{inner}</math>'.encode(), make_parser())


def _rows(inner: str, attributes: str = "") -> Table:
    """Return the parsed table of ``<table attributes>inner</table>``."""
    return parse_table(_first(f"<table {attributes}>{inner}</table>"))


LIBXML_MAX_DEPTH: Final = 2048
"""Deepest nesting the hardened parser accepts on every platform.

libxml2 2.14, bundled in the Linux wheel of lxml, raises ``Excessive depth in document`` beyond
this many elements even with ``XML_PARSE_HUGE``; the Windows wheel bundles libxml2 2.11.9, which
has no such limit there. A deeper fixture passes on a Windows machine and fails in CI, so every
generated document of this module stays below this depth (checked with :func:`_tree_depth`).
"""


def _repetitions(depth: int, opening: str) -> int:
    """Return how often ``opening`` repeats to nest at least ``depth`` elements deep."""
    return -(-depth // opening.count("<"))


def _tree_depth(element: etree._Element) -> int:
    """Return the nesting depth of ``element`` (1 for a leaf), without recursion."""
    deepest = 0
    stack = [(element, 1)]
    while stack:
        node, level = stack.pop()
        deepest = max(deepest, level)
        stack.extend((child, level + 1) for child in node if isinstance(child.tag, str))
    return deepest


# --- inline elements -------------------------------------------------------------------------


def test_para_is_a_block_of_collapsed_prose() -> None:
    para = f"<para xml:id='p1'>  An invented\n   paragraph with   irregular {Z}spacing.  </para>"
    assert _block(para) == "An invented paragraph with irregular spacing."


BLOCK_STARTS: Final = [
    ("> quoted words", r"\> quoted words"),
    (">", r"\>"),
    (">Include the series", r"\>Include the series"),
    ("- bullet words", r"\- bullet words"),
    ("-", r"\-"),
    ("+ plus words", r"\+ plus words"),
    ("1. numbered words", r"1\. numbered words"),
    ("1) numbered words", r"1\) numbered words"),
    ("2026. numbered words", r"2026\. numbered words"),
    ("1.", r"1\."),
    ("# heading words", r"\# heading words"),
    ("###### heading words", r"\###### heading words"),
    ("#", r"\#"),
    ("---", r"\---"),
    ("----", r"\----"),
    ("- - -", r"\- - -"),
    ("~~~ words", r"\~~~ words"),
    ("``` words", r"\``` words"),
]
NOT_BLOCK_STARTS: Final = [
    "1.5 mm",
    "2026-12-24",
    "1.zero",
    "#hashtag",
    "####### seven hashes",
    "--force",
    "a - b",
    "-1 degree",
    "a\n> b",
]


@pytest.mark.parametrize(("text", "expected"), BLOCK_STARTS, ids=[t[0] for t in BLOCK_STARTS])
def test_a_paragraph_cannot_open_a_markdown_block(text: str, expected: str) -> None:
    """Prose escaping covers ``* _ | <`` and backslashes only; a quotation, a list, a heading
    or a fence that the first characters of a paragraph would open is neutralized, whatever
    ``RenderOptions.escape`` says."""
    assert _block(f"<para>{text}</para>") == expected
    assert _block(f"<para>{text}</para>", None, RenderOptions(escape=False)) == expected
    assert _block(f"<example><para>{text}</para></example>") == expected


@pytest.mark.parametrize("text", NOT_BLOCK_STARTS)
def test_words_that_only_look_like_a_block_marker_are_left_alone(text: str) -> None:
    assert _block(f"<para>{text}</para>") == text.replace("\n", " ")


def test_block_markers_are_neutralized_after_a_blank_line_inside_a_block() -> None:
    assert (
        _block("<listitem><para>First.</para><para>- second</para><para>> third</para></listitem>")
        == "First.\n\n\\- second\n\n\\> third"
    )
    assert (
        _block(
            "<itemizedlist><listitem><para>First.</para><para>1. second</para></listitem>"
            "</itemizedlist>"
        )
        == "- First.\n\n  1\\. second"
    )
    assert (
        _block(
            "<orderedlist><listitem><para>First.</para><para># second</para></listitem>"
            "</orderedlist>"
        )
        == "1. First.\n\n   \\# second"
    )
    assert _block("<note><para>First.</para><para>+ second</para></note>") == (
        "> **Note:** First.\n>\n> \\+ second"
    )
    assert (
        _block(
            "<variablelist><varlistentry><term>T</term><listitem><para>First.</para>"
            "<para>> second</para></listitem></varlistentry></variablelist>"
        )
        == "**T** — First.\n\n\\> second"
    )
    assert _block("<biblioentry><date>2020.</date><title>Invented</title></biblioentry>") == (
        "2020\\. Invented"
    )


def test_block_markers_stay_as_they_are_in_fenced_code_and_flattened_text() -> None:
    listing = (
        "<programlisting># not a heading\n- not a list item\n> not a quote\n"
        "```not a fence</programlisting>"
    )
    assert _block(listing) == (
        "````\n# not a heading\n- not a list item\n> not a quote\n```not a fence\n````"
    )
    table = _rows(
        "<tbody><tr><td><para>- not a list item</para></td><td><para># not a heading</para></td>"
        "<td><para>&gt; not a quote</para></td></tr></tbody>"
    )
    row = "| - not a list item | # not a heading | > not a quote |"
    assert render_table_markdown(table) == _lines(row, "| --- | --- | --- |")
    assert render_cell(table.rows[0][0]) == "- not a list item"
    footnote = "<para>Claim.<footnote><para>- not a list item</para></footnote></para>"
    assert _block(footnote) == "Claim. (Footnote: - not a list item)"


def test_the_offset_skips_the_escape_that_keeps_a_block_closed() -> None:
    """The escape is generated markup: an offset points at the first character after it."""
    markdown, offsets = _offsets(
        "<para xml:id='p'>- <emphasis xml:id='e'>invented</emphasis> w</para>"
    )
    assert markdown == "\\- *invented* w"
    assert offsets == {"p": 1, "e": 3}
    assert markdown[offsets["p"] :] == "- *invented* w"
    markdown, offsets = _offsets("<sidebar xml:id='s'><para xml:id='p'>> invented</para></sidebar>")
    assert markdown == "\\> invented"
    assert offsets == {"s": 1, "p": 1}
    markdown, offsets = _offsets("<para xml:id='p'><phrase xml:id='x'>- invented</phrase></para>")
    assert markdown == "\\- invented"
    assert offsets == {"p": 1, "x": 1}
    markdown, offsets = _offsets("<para xml:id='p'>1. invented</para>")
    assert markdown == "1\\. invented"
    assert offsets == {"p": 0}
    markdown, offsets = _offsets("<para xml:id='p'>* invented</para>")
    assert markdown == "\\* invented"
    assert offsets == {"p": 0}
    table = (
        "<table><thead><tr><th><para>K</para></th><th><para>M</para></th></tr></thead>"
        "<tbody><tr><td><para xml:id='c'>| value</para></td><td><para>a</para></td></tr>"
        "</tbody></table>"
    )
    markdown, offsets = _offsets(table)
    assert markdown == "| K | M |\n| --- | --- |\n| \\| value | a |"
    assert markdown[offsets["c"] :] == "\\| value | a |"


def test_a_leading_code_span_with_a_long_delimiter_becomes_html() -> None:
    """Three or more backticks at the start of a line open a fence, and a backslash in front
    of them would break the code span."""
    assert _block("<para><literal>``a``</literal> b</para>") == "<code>``a``</code> b"
    assert _block("<para><literal>`a`</literal> b</para>") == "`` `a` `` b"
    assert _block("<para>see <literal>``a``</literal> b</para>") == "see ``` ``a`` ``` b"
    assert _block("<listitem><para>x</para><para><literal>``a``</literal></para></listitem>") == (
        "x\n\n<code>``a``</code>"
    )
    markdown, offsets = _offsets("<para xml:id='p'><literal>``a``</literal></para>")
    assert markdown == "<code>``a``</code>"
    assert offsets == {"p": 0}


@pytest.mark.parametrize(
    ("inner", "expected"),
    [
        ("<emphasis>invented</emphasis>", "*invented*"),
        ('<emphasis role="bold">invented</emphasis>', "**invented**"),
        ('<emphasis role="italic">invented</emphasis>', "*invented*"),
        ('<emphasis role="bold italic">invented</emphasis>', "**invented**"),
        ("<literal>value-1</literal>", "`value-1`"),
        ("<code>value-1</code>", "`value-1`"),
        ("<guilabel>OK</guilabel>", "`OK`"),
        ("<replaceable>name</replaceable>", "`name`"),
        ("<option>--force</option>", "`--force`"),
        ("<parameter>count</parameter>", "`count`"),
        ('<sgmltag class="attribute">invented</sgmltag>', "`invented`"),
        ("<filename>invented.xml</filename>", "`invented.xml`"),
        ("<command>dicom-docs-mcp</command>", "`dicom-docs-mcp`"),
        ("<computeroutput>value-1</computeroutput>", "`value-1`"),
        (
            "<computeroutput>a <replaceable>name</replaceable> and *raw* |marks|</computeroutput>",
            "`a name and *raw* |marks|`",
        ),
        ("<computeroutput> spaced\n output </computeroutput>", "`spaced output`"),
        ("<phrase>plain words</phrase>", "plain words"),
        ("<quote>invented words</quote>", f"{LQ}invented words{RQ}"),
        ("Widget<trademark class='trade'/>", "Widget\u2122"),
        ("<trademark class='copyright'>Invented</trademark>", "Invented\u00a9"),
        ("<trademark class='registered'>Invented</trademark>", "Invented\u00ae"),
        ("<trademark class='service'>Invented</trademark>", "Invented\u2120"),
        ("<trademark>Invented</trademark>", "Invented"),
        (
            "<email>info@example.invalid</email>",
            "[info@example.invalid](mailto:info@example.invalid)",
        ),
        ("<uri>https://example.invalid/a_b</uri>", "https://example.invalid/a\\_b"),
        ("<abbrev>inv.</abbrev>", "inv."),
        ("<acronym>INV</acronym>", "INV"),
        ("<foreignphrase>faux mots</foreignphrase>", "faux mots"),
        ("a<sp/>b", "a b"),
        ("a <sp/> b", "a b"),
        ("<term>invented term</term>", "**invented term**"),
        ("<glossterm>invented term</glossterm>", "**invented term**"),
        ("x<superscript>2</superscript>", "x<sup>2</sup>"),
        ("x<subscript>i</subscript>", "x<sub>i</sub>"),
        (
            "A claim.<footnote><para>An invented note.</para></footnote>",
            "A claim. (Footnote: An invented note.)",
        ),
        (
            "<inlinemediaobject><imageobject>"
            "<imagedata fileref='a.png'/></imageobject></inlinemediaobject>",
            "[image]",
        ),
        ("<inlinedevice>unknown</inlinedevice> stays text", "unknown stays text"),
    ],
)
def test_inline_elements(inner: str, expected: str) -> None:
    assert _inline(inner) == expected


CODE_NAMES: Final = (
    "literal code guilabel replaceable option parameter sgmltag filename command computeroutput"
)


@pytest.mark.parametrize("name", CODE_NAMES.split())
def test_an_empty_code_element_is_no_code_span(name: str) -> None:
    """A pair of backticks without content is not a code span; whitespace alone keeps the
    neighbouring words apart, as an empty ``emphasis`` does."""
    assert _inline(f"<{name}/>") == ""
    assert _inline(f"<{name}></{name}>") == ""
    assert _block(f"<{name}/>") == ""
    assert _block(f"<{name}>   </{name}>") == ""
    assert _inline(f"a<{name}/>b") == "ab"
    assert _inline(f"a<{name}> </{name}>b") == "a b"
    assert _inline(f"a<{name}>\n  </{name}> b") == "a b"
    assert _inline(f"a<{name}><emphasis/></{name}>b") == "ab"
    assert _inline(f"<emphasis><{name}/> words</emphasis>") == "*words*"
    assert _inline(f"a<{name}>x</{name}>b") == "a`x`b"


# --- references ------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("style", "expected"),
    [
        ("select: label", "Section C.7.1.1"),
        ("select: labelnumber", "Section C.7.1.1"),
        ("select: title", "Invented General Series"),
        ("select: label quotedtitle", f"Section C.7.1.1 {LQ}Invented General Series{RQ}"),
        ("select: labelnumber quotedtitle", f"C.7.1.1 {LQ}Invented General Series{RQ}"),
        ("select: label title", "Section C.7.1.1 Invented General Series"),
        ("select: labelnumber title", "C.7.1.1 Invented General Series"),
        ("select: nopage", "Section C.7.1.1"),
        ("nopage", "Section C.7.1.1"),
        ("Select: label", "Section C.7.1.1"),
        ("select:label", "Section C.7.1.1"),
        ("label quotedtitle", f"Section C.7.1.1 {LQ}Invented General Series{RQ}"),
        ("labelnum", "Section C.7.1.1"),
        ("template:%t", "Section C.7.1.1"),
        (None, "Section C.7.1.1"),
    ],
)
def test_xref_styles(style: str | None, expected: str) -> None:
    attribute = "" if style is None else f' xrefstyle="{style}"'
    assert (
        _inline(f"See <xref linkend='sect_C.7.1.1'{attribute}/>.", RESOLVER) == f"See {expected}."
    )


@pytest.mark.parametrize("style", ["select: label", "select: labelnumber", None])
def test_xref_to_a_table_and_a_figure(style: str | None) -> None:
    assert _inline("<xref linkend='table_C.7-10' xrefstyle='select: label'/>", RESOLVER) == (
        "Table C.7-10"
    )
    assert _inline("<xref linkend='figure_10-1'/>", RESOLVER) == "Figure 10-1"
    attribute = "" if style is None else f" xrefstyle='{style}'"
    assert "C.7-10" in _inline(f"<xref linkend='table_C.7-10'{attribute}/>", RESOLVER)


@pytest.mark.parametrize(
    "resolver",
    [None, StaticLinkResolver({}), StaticLinkResolver({"table_8.8-1": ("table", "8.8-1", "")})],
)
def test_unresolved_xref_renders_its_fallback(resolver: object) -> None:
    assert _inline("<xref linkend='sect_missing' xrefstyle='select: title'/>", resolver) == (
        "[ref sect_missing]"
    )
    assert _inline("<xref linkend='sect_C.7.1.1'/>", None) == "[ref sect_C.7.1.1]"
    assert _inline("<xref linkend='sect_C.7.1.1'/>", StaticLinkResolver({})) == (
        "[ref sect_C.7.1.1]"
    )


@pytest.mark.parametrize(
    ("linkend", "style", "expected"),
    [
        ("note_1", None, "note"),
        ("note_1", "select: title", "note"),
        ("bib_1", "select: label quotedtitle", "bibliography entry"),
        ("glossentry_1", "nopage", "glossary entry"),
        ("para_1", "select: labelnumber", "reference"),
    ],
)
def test_a_target_without_label_and_title_renders_a_word_not_the_ref_fallback(
    linkend: str, style: str | None, expected: str
) -> None:
    """The real source references ``note_*``, ``biblio_*`` and ``glossentry_*`` ids whose
    elements have neither a label nor a title; they read as a kind word instead of ``[ref …]``."""
    attribute = "" if style is None else f" xrefstyle='{style}'"
    assert _inline(f"See <xref linkend='{linkend}'{attribute}/>", RESOLVER) == f"See {expected}"
    assert _inline(f"<olink targetdoc='PS3.3' targetptr='{linkend}'{attribute}/>", RESOLVER) == (
        f"PS3.3 {expected}"
    )


def test_xref_without_linkend() -> None:
    assert _inline("<xref/>", RESOLVER) == "[ref]"
    assert _inline("<xref linkend='  '/>", RESOLVER) == "[ref]"


@pytest.mark.parametrize(
    ("style", "expected"),
    [
        ("select: labelnumber", "PS3.3 Section A.3"),
        ("select: title", "PS3.3 A.3 Computed Tomography Image IOD"),
        (None, "PS3.3 Section A.3"),
        (
            "select: docname label quotedtitle",
            f"PS3.3 Section A.3 {LQ}Computed Tomography Image IOD{RQ}",
        ),
        ("docname label", "PS3.3 Section A.3"),
        ("select: docname labelnum title", "PS3.3 A.3 Computed Tomography Image IOD"),
        ("select: nopage", "PS3.3 Section A.3"),
    ],
)
def test_olink_styles(style: str | None, expected: str) -> None:
    attribute = "" if style is None else f" xrefstyle='{style}'"
    olink = f"<olink targetdoc='PS3.3' targetptr='sect_A.3'{attribute}/>"
    assert _inline(f"See {olink}.", RESOLVER) == f"See {expected}."


def test_unresolved_olink_renders_its_fallback() -> None:
    olink = "<olink targetdoc='PS3.4' targetptr='sect_missing' xrefstyle='select: title'/>"
    assert _inline(olink, RESOLVER) == "[ref PS3.4#sect_missing]"
    assert _inline(olink, None) == "[ref PS3.4#sect_missing]"
    assert _inline("<olink/>", RESOLVER) == "[ref #]"


def test_olink_with_an_empty_targetdoc_has_no_document_prefix() -> None:
    olink = "<olink targetdoc='' targetptr='sect_A.3' xrefstyle='select: title'/>"
    assert _inline(f"See {olink}.", RESOLVER) == "See A.3 Computed Tomography Image IOD."
    spaced = "<olink targetdoc='  ' targetptr='sect_A.3'/>"
    assert _inline(f"See {spaced}.", RESOLVER) == "See Section A.3."
    assert _inline(f"See {olink}.") == "See [ref #sect_A.3]."


class _Echo:
    """Resolver that answers with fixed texts, whatever the target."""

    def resolve_xref(self, linkend: str, xrefstyle: str | None) -> str | None:
        return "  *raw* _text_ | a<b \\c\n  more  "

    def resolve_olink(self, targetdoc: str, targetptr: str, xrefstyle: str | None) -> str | None:
        return "raw *olink*"

    def resolve_link(self, linkend: str) -> str | None:
        return None


def test_resolver_output_is_escaped_and_collapsed_like_plain_text() -> None:
    expected = r"\*raw\* \_text\_ \| a\<b \\c more"
    assert _inline("<xref linkend='x'/>", _Echo()) == expected
    assert (
        _inline("<xref linkend='x'/>", _Echo(), RenderOptions(escape=False))
        == "*raw* _text_ | a<b \\c more"
    )
    assert _inline("<olink targetdoc='PS3.3' targetptr='x'/>", _Echo()) == r"raw \*olink\*"


@pytest.mark.parametrize("answer", [None, "", "   ", "\n\t"])
def test_a_blank_resolver_answer_is_an_unresolved_reference(answer: str | None) -> None:
    class Blank:
        def resolve_xref(self, linkend: str, xrefstyle: str | None) -> str | None:
            return answer

        def resolve_olink(
            self, targetdoc: str, targetptr: str, xrefstyle: str | None
        ) -> str | None:
            return answer

        def resolve_link(self, linkend: str) -> str | None:
            return None

    assert _inline("<xref linkend='x'/>", Blank()) == "[ref x]"
    assert _inline("<olink targetdoc='PS3.3' targetptr='x'/>", Blank()) == "[ref PS3.3#x]"


def test_a_non_string_resolver_answer_is_rendered_as_text() -> None:
    class Odd:
        def resolve_xref(self, linkend: str, xrefstyle: str | None) -> object:
            return 42

        def resolve_olink(self, targetdoc: str, targetptr: str, xrefstyle: str | None) -> object:
            return b"bytes"

        def resolve_link(self, linkend: str) -> str | None:
            return None

    assert _inline("<xref linkend='x'/>", Odd()) == "42"
    assert _inline("<olink targetdoc='PS3.3' targetptr='x'/>", Odd()) == "bytes"


def test_link_with_a_resolver_url() -> None:
    assert _inline("<link linkend='sect_1'>the section</link>", RESOLVER) == (
        "[the section](https://example.invalid/part99.html#sect_1)"
    )


def test_link_without_a_known_url_is_plain_text() -> None:
    assert _inline("<link linkend='sect_1'>the section</link>") == "the section"
    assert (
        _inline("<link linkend='sect_1'>the section</link>", StaticLinkResolver(TARGETS))
        == "the section"
    )
    assert _inline("<link linkend='unknown'>the section</link>", RESOLVER) == "the section"


def test_link_with_an_external_href() -> None:
    link = f"<link xmlns:xl='{XLINK}' xl:href='https://example.invalid/doc'>the document</link>"
    assert _inline(link) == "[the document](https://example.invalid/doc)"
    assert _inline(link, None, RenderOptions(link_urls=False)) == "the document"
    assert _inline(link.replace(">the document</link>", "></link>"), None) == (
        "[https://example.invalid/doc](https://example.invalid/doc)"
    )


def test_link_without_text_renders_its_url_or_nothing() -> None:
    url = "https://example.invalid/part99.html#sect_1"
    assert _inline("a<link linkend='sect_1'/>b") == "ab"
    assert _inline("a<link linkend='unknown'/>b", RESOLVER) == "ab"
    assert _inline("a<link linkend='sect_1'/>b", RESOLVER) == f"a[{url}]({url})b"


def test_ulink() -> None:
    ulink = "<ulink url='https://example.invalid/x'><citetitle>Invented Doc</citetitle></ulink>"
    assert _inline(ulink) == "[Invented Doc](https://example.invalid/x)"
    xlink = f"<ulink xmlns:xl='{XLINK}' xl:href='https://example.invalid/x'>Text</ulink>"
    assert _inline(xlink) == "[Text](https://example.invalid/x)"
    assert _inline(xlink, None, RenderOptions(link_urls=False)) == "Text"
    assert (
        _inline("<ulink url='https://example.invalid/x'>a (b) c</ulink>")
        == "[a (b) c](https://example.invalid/x)"
    )
    assert (
        _inline("<ulink url='https://example.invalid/a b'>x</ulink>")
        == "[x](<https://example.invalid/a b>)"
    )
    assert _inline("<ulink>No address</ulink>") == "No address"


def test_email_without_link_urls() -> None:
    assert _inline("<email>info@example.invalid</email>", None, RenderOptions(link_urls=False)) == (
        "info@example.invalid"
    )


def test_link_text_with_edge_whitespace_keeps_it_outside_the_markup() -> None:
    assert _inline(
        "See <link linkend='sect_1'> the <emphasis>first</emphasis> section </link> now", RESOLVER
    ) == ("See [the *first* section](https://example.invalid/part99.html#sect_1) now")


def test_a_hyperlink_inside_a_hyperlink_is_only_text() -> None:
    """Markdown has no nested links: the inner one keeps its text, the outer one its URL."""
    url = "https://example.invalid/part99.html#sect_1"
    inner = f"<link xmlns:xl='{XLINK}' xl:href='https://example.invalid/inner'>inner</link>"
    outer = f"<link linkend='sect_1'>outer {inner} end</link>"
    assert _inline(outer, RESOLVER) == f"[outer inner end]({url})"
    plain = f"<link linkend='unknown'>outer {inner} end</link>"
    assert _inline(plain, RESOLVER) == "outer [inner](https://example.invalid/inner) end"
    assert _inline(plain) == "outer [inner](https://example.invalid/inner) end"
    mail = "<ulink url='https://example.invalid/x'><email>info@example.invalid</email></ulink>"
    assert _inline(mail) == "[info@example.invalid](https://example.invalid/x)"
    assert _inline(
        "<link linkend='sect_1'><ulink url='https://example.invalid/y'>u</ulink></link>", RESOLVER
    ) == (f"[u]({url})")


def test_reference_text_with_pipes_and_markup_is_escaped_in_every_position() -> None:
    class Pipes:
        def resolve_xref(self, linkend: str, xrefstyle: str | None) -> str | None:
            return "a|b*c"

        def resolve_olink(
            self, targetdoc: str, targetptr: str, xrefstyle: str | None
        ) -> str | None:
            return None

        def resolve_link(self, linkend: str) -> str | None:
            return None

    assert _inline("<xref linkend='x'/>", Pipes()) == r"a\|b\*c"


# --- escaping and nesting --------------------------------------------------------------------


def test_prose_escapes_markdown_characters() -> None:
    assert _block("<para>a*b _c_ d|e f&lt;g h\\i `j` #k [l] ~m~</para>") == (
        r"a\*b \_c\_ d\|e f\<g h\\i `j` #k [l] ~m~"
    )


def test_escaping_can_be_switched_off() -> None:
    assert _block("<para>a*b _c_ d|e f&lt;g h\\i</para>", None, RenderOptions(escape=False)) == (
        "a*b _c_ d|e f<g h\\i"
    )


@pytest.mark.parametrize(
    ("inner", "expected"),
    [
        ("<literal>a*b _c_ |d &lt;e&gt; \\f</literal>", "`a*b _c_ |d <e> \\f`"),
        ("<literal>a `tick` b</literal>", "``a `tick` b``"),
        ("<literal>`leading</literal>", "`` `leading ``"),
        ("<literal>trailing`</literal>", "`` trailing` ``"),
        ("<literal>``double``</literal>", "``` ``double`` ```"),
        ("<command>run <replaceable>name</replaceable> --force</command>", "`run name --force`"),
        ("<emphasis>value <literal>42</literal> here</emphasis>", "*value `42` here*"),
        (
            "<phrase>a <emphasis>b <emphasis role='bold'>c</emphasis> d</emphasis> e</phrase>",
            "a *b **c** d* e",
        ),
        (
            "<quote>quoted <emphasis>emphatic</emphasis> words</quote>",
            f"{LQ}quoted *emphatic* words{RQ}",
        ),
        ("<emphasis> spaced </emphasis> words", "*spaced* words"),
        ("<emphasis>   </emphasis>", ""),
        ("<superscript>2<emphasis>x</emphasis></superscript>", "<sup>2*x*</sup>"),
        ("<literal><emphasis>bold inside code</emphasis></literal>", "`bold inside code`"),
    ],
)
def test_nested_inline_markup(inner: str, expected: str) -> None:
    assert _inline(inner) == expected


def test_emphasis_inside_a_link_inside_emphasis() -> None:
    inner = (
        "<emphasis role='bold'>See <link linkend='sect_1'>the <emphasis>first</emphasis> "
        "section</link> now</emphasis>"
    )
    assert _inline(inner, RESOLVER) == (
        "**See [the *first* section](https://example.invalid/part99.html#sect_1) now**"
    )


def test_whitespace_is_collapsed_across_inline_boundaries() -> None:
    assert _inline("a \n <emphasis> b\nc </emphasis> \n d<sp/>e <xref linkend='x'/> f") == (
        "a *b c* d e [ref x] f"
    )
    assert _inline("Specific" + Z + "Character" + Z + "Set\u00a0 stays\u00a0one") == (
        "SpecificCharacterSet stays one"
    )


# --- blocks ----------------------------------------------------------------------------------


def test_itemizedlist() -> None:
    body = (
        "<listitem><para>First invented item.</para></listitem>"
        "<listitem><para>Second item with <emphasis>markup</emphasis>.</para></listitem>"
    )
    assert _block(f"<itemizedlist>{body}</itemizedlist>") == (
        "- First invented item.\n- Second item with *markup*."
    )


def test_itemizedlist_with_a_title() -> None:
    body = "<listitem><para>Only.</para></listitem>"
    assert _block(f"<itemizedlist><title>Invented List</title>{body}</itemizedlist>") == (
        "**Invented List**\n\n- Only."
    )


def test_nested_lists_are_indented() -> None:
    inner = "".join(f"<listitem><para>Inner {n}.</para></listitem>" for n in ("one", "two"))
    outer_one = f"<listitem><para>Outer one.</para><itemizedlist>{inner}</itemizedlist></listitem>"
    alpha = (
        '<listitem><para>Outer two.</para><orderedlist numeration="loweralpha">'
        "<listitem><para>Inner a.</para></listitem><listitem><para>Inner b.</para></listitem>"
        "</orderedlist></listitem>"
    )
    assert _block(f"<itemizedlist>{outer_one}{alpha}</itemizedlist>") == "\n".join(
        [
            "- Outer one.",
            "",
            "  - Inner one.",
            "  - Inner two.",
            "- Outer two.",
            "",
            "  a. Inner a.",
            "",
            "  b. Inner b.",
        ]
    )


def _ordered(numeration: str, count: int = 3) -> str:
    attribute = f' numeration="{numeration}"' if numeration else ""
    items = "".join(f"<listitem><para>Word {n}.</para></listitem>" for n in range(1, count + 1))
    return f"<orderedlist{attribute}>{items}</orderedlist>"


@pytest.mark.parametrize(
    ("numeration", "expected"),
    [
        ("arabic", "1. Word 1.\n2. Word 2.\n3. Word 3."),
        ("", "1. Word 1.\n2. Word 2.\n3. Word 3."),
        ("bogus", "1. Word 1.\n2. Word 2.\n3. Word 3."),
        ("loweralpha", "a. Word 1.\n\nb. Word 2.\n\nc. Word 3."),
        ("upperalpha", "A. Word 1.\n\nB. Word 2.\n\nC. Word 3."),
        ("lowerroman", "i. Word 1.\n\nii. Word 2.\n\niii. Word 3."),
        ("upperroman", "I. Word 1.\n\nII. Word 2.\n\nIII. Word 3."),
    ],
)
def test_orderedlist_honours_the_numeration(numeration: str, expected: str) -> None:
    assert _block(_ordered(numeration)) == expected


def test_roman_numerals_beyond_ten() -> None:
    assert _block(_ordered("upperroman", 15)).split("\n\n")[14] == "XV. Word 15."
    assert _block(_ordered("lowerroman", 14)).split("\n\n")[13] == "xiv. Word 14."
    assert _block(_ordered("loweralpha", 28)).split("\n\n")[27] == "ab. Word 28."


def test_numeration_is_inherited_by_nested_lists() -> None:
    inner = "<orderedlist><listitem><para>Inner.</para></listitem></orderedlist>"
    outer = (
        '<orderedlist numeration="upperalpha"><listitem><para>Outer.</para>'
        f"{inner}</listitem></orderedlist>"
    )
    assert _block(outer) == "A. Outer.\n\n   A. Inner."


def test_multi_paragraph_list_items_keep_their_indentation() -> None:
    item = "<listitem><para>First.</para><para>Second.</para></listitem>"
    assert _block(f"<orderedlist>{item}</orderedlist>") == "1. First.\n\n   Second."
    assert _block(f"<itemizedlist>{item}</itemizedlist>") == "- First.\n\n  Second."


def test_list_item_content_without_paragraphs() -> None:
    assert _block(
        "<itemizedlist><listitem>Bare <emphasis>text</emphasis>.</listitem></itemizedlist>"
    ) == ("- Bare *text*.")
    assert _block(
        "<orderedlist><para>Loose paragraph.</para><listitem>One.</listitem></orderedlist>"
    ) == ("Loose paragraph.\n\n1. One.")


def test_listitem_without_a_list() -> None:
    assert _block("<listitem><para>Solo.</para><para>Second.</para></listitem>") == (
        "Solo.\n\nSecond."
    )
    assert _block("<listitem>Solo text.</listitem>") == "Solo text."


def test_variablelist() -> None:
    body = (
        "<title>Allowed Values:</title>"
        "<varlistentry><term><literal>Y</literal></term>"
        "<listitem><para>An invented yes.</para></listitem></varlistentry>"
        "<varlistentry><term>Alpha</term><term>Beta</term>"
        "<listitem><para>Both.</para><para>More.</para></listitem></varlistentry>"
    )
    assert _block(f"<variablelist>{body}</variablelist>") == "\n".join(
        [
            "**Allowed Values:**",
            "",
            "**`Y`** — An invented yes.",
            "",
            "**Alpha / Beta** — Both.",
            "",
            "More.",
        ]
    )


def test_variablelist_without_title_and_incomplete_entries() -> None:
    entry = "<varlistentry><term>Key</term><listitem><para>Value.</para></listitem></varlistentry>"
    assert _block(f"<variablelist>{entry}</variablelist>") == "**Key** — Value."
    assert _block("<varlistentry><term>Lonely</term></varlistentry>") == "**Lonely**"
    assert _block("<varlistentry><listitem><para>No term.</para></listitem></varlistentry>") == (
        "No term."
    )
    assert _block("<variablelist/>") == ""
    assert _block(
        "<varlistentry><term>A</term><term>B</term><listitem>Both.</listitem></varlistentry>"
    ) == ("**A / B** — Both.")


ADMONITIONS: Final = [
    ("note", "Note"),
    ("tip", "Tip"),
    ("important", "Important"),
    ("warning", "Warning"),
    ("caution", "Caution"),
]


@pytest.mark.parametrize(("name", "kind"), ADMONITIONS)
def test_admonitions_quote_every_line(name: str, kind: str) -> None:
    body = (
        "<para>First invented.</para>"
        "<para>Second <emphasis>invented</emphasis>.</para>"
        "<itemizedlist><listitem><para>a</para></listitem><listitem><para>b</para></listitem></itemizedlist>"
    )
    assert _block(f"<{name}>{body}</{name}>") == "\n".join(
        [
            f"> **{kind}:** First invented.",
            ">",
            "> Second *invented*.",
            ">",
            "> - a",
            "> - b",
        ]
    )


def test_admonition_with_a_title_and_an_empty_one() -> None:
    assert _block("<warning><title>Custom Title</title><para>Text.</para></warning>") == (
        "> **Warning (Custom Title):** Text."
    )
    assert _block("<note/>") == "> **Note:**"


def test_admonition_inside_a_paragraph() -> None:
    source = "<para>Before.<note><para>In the note.</para></note>After.</para>"
    assert _block(source) == "Before.\n\n> **Note:** In the note.\n\nAfter."


def test_an_admonition_in_a_table_cell_has_no_quote_markers() -> None:
    """About 730 cells of PS3.3 hold a note; a table cell cannot contain a quotation, so the
    quotation marker would be literal text."""
    note = "<note><para>In the note.</para><para>More.</para></note>"
    cell = f"<td><para>Text.</para>{note}</td>"
    table = parse_table(_first(f"<table><tbody><tr>{cell}</tr></tbody></table>"))
    assert render_cell(table.rows[0][0]) == "Text.\n\n**Note:** In the note.\n\nMore."
    assert render_table_markdown(table) == _lines(
        "| Text.<br>**Note:** In the note.<br>More. |", "| --- |"
    )
    first = "<td><note><para>In the note.</para></note><para>After.</para></td>"
    table = parse_table(_first(f"<table><tbody><tr>{first}</tr></tbody></table>"))
    assert render_table_markdown(table) == _lines("| **Note:** In the note.<br>After. |", "| --- |")
    steps = (
        "<note><orderedlist><listitem><para>a</para></listitem>"
        "<listitem><para>b</para></listitem></orderedlist></note>"
    )
    table = parse_table(_first(f"<table><tbody><tr><td>{steps}</td></tr></tbody></table>"))
    assert render_table_markdown(table) == _lines("| **Note:**<br>1. a<br>2. b |", "| --- |")


def test_an_admonition_flattened_into_a_line_has_no_quote_markers() -> None:
    source = (
        "<para>Claim.<footnote><para>See:</para>"
        "<note><para>In the note.</para></note></footnote></para>"
    )
    assert _block(source) == "Claim. (Footnote: See: **Note:** In the note.)"
    inline = "<para>Before.<emphasis><note><para>In the note.</para></note></emphasis>After.</para>"
    assert _block(inline) == "Before.***Note:** In the note.*After."
    nested = "<note><para>Outer.</para><note><para>Inner.</para></note></note>"
    assert _block(nested) == "> **Note:** Outer.\n>\n> > **Note:** Inner."


def test_an_admonition_that_opens_with_a_list_keeps_the_list() -> None:
    """About 390 real admonitions start with a list; a list cannot begin behind the heading."""
    steps = (
        "<orderedlist><listitem><para>First.</para></listitem>"
        "<listitem><para>Second.</para></listitem></orderedlist>"
    )
    assert _block(f"<note>{steps}</note>") == "\n".join(
        ["> **Note:**", ">", "> 1. First.", "> 2. Second."]
    )
    assert _block(f"<note><title>Custom</title>{steps}</note>") == "\n".join(
        ["> **Note (Custom):**", ">", "> 1. First.", "> 2. Second."]
    )
    items = "<itemizedlist><listitem><para>Only.</para></listitem></itemizedlist>"
    assert _block(f"<warning>{items}<para>Then words.</para></warning>") == "\n".join(
        ["> **Warning:**", ">", "> - Only.", ">", "> Then words."]
    )
    assert _block(f"<note><para>Words first.</para>{items}</note>") == "\n".join(
        ["> **Note:** Words first.", ">", "> - Only."]
    )


def test_an_admonition_that_opens_with_a_table_or_fenced_code_starts_on_a_new_line() -> None:
    table = (
        "<table><thead><tr><th><para>K</para></th></tr></thead>"
        "<tbody><tr><td><para>a</para></td></tr></tbody></table>"
    )
    assert _block(f"<note>{table}</note>") == "\n".join(
        ["> **Note:**", ">", "> | K |", "> | --- |", "> | a |"]
    )
    assert _block("<tip><programlisting>x = 1</programlisting></tip>") == "\n".join(
        ["> **Tip:**", ">", "> ```", "> x = 1", "> ```"]
    )
    assert _block("<note><para>2. looks like a list item.</para></note>") == (
        "> **Note:** 2\\. looks like a list item."
    )
    assert _block("<note><para><superscript>2</superscript> starts with markup.</para></note>") == (
        "> **Note:** <sup>2</sup> starts with markup."
    )


def test_example() -> None:
    assert _block(
        '<example label="4-1"><title>Invented Example</title>'
        "<programlisting>x = 1</programlisting></example>"
    ) == ("**Example 4-1: Invented Example**\n\n```\nx = 1\n```")
    assert _block("<example><title>Untitled Numbering</title><para>Content.</para></example>") == (
        "**Example: Untitled Numbering**\n\nContent."
    )
    assert _block('<example label="4-2"><para>Content.</para></example>') == (
        "**Example 4-2**\n\nContent."
    )
    assert _block("<example><para>Content.</para></example>") == "Content."


def test_figure_with_a_url() -> None:
    media = (
        "<mediaobject><imageobject><imagedata fileref='figures/invented.svg'/>"
        "</imageobject></mediaobject>"
    )
    figure = (
        f'<figure xml:id="figure_1-1" label="1-1"><title>An Invented Figure</title>{media}</figure>'
    )
    assert _block(figure, None, WITH_URL) == f"**Figure 1-1: An Invented Figure** ({FIGURE_URL})"
    assert _block(figure) == "**Figure 1-1: An Invented Figure**"
    assert _block(figure, None, RenderOptions(figure_url=lambda _fileref: None)) == (
        "**Figure 1-1: An Invented Figure**"
    )
    informal = f"<informalfigure>{media}</informalfigure>"
    assert _block(informal, None, WITH_URL) == f"[image] ({FIGURE_URL})"
    assert _block(informal) == "[image]"


def test_figure_keeps_the_remaining_content() -> None:
    media = (
        "<mediaobject><imageobject><imagedata fileref='figures/other.svg'/>"
        "</imageobject></mediaobject>"
    )
    figure = (
        f'<figure label="2-1"><title>Cap</title>{media}<para>Invented description.</para></figure>'
    )
    url = "https://example.invalid/figures/other.svg"
    assert _block(figure, None, WITH_URL) == f"**Figure 2-1: Cap** ({url})\n\nInvented description."


def test_figure_caption_below_the_mediaobject_and_a_trailing_space_label() -> None:
    """``mediaobject`` allows a ``caption``; it is text of the document and is kept."""
    media = (
        "<mediaobject><imageobject><imagedata fileref='figures/a.svg'/></imageobject>"
        "<caption>An invented caption</caption></mediaobject>"
    )
    figure = f'<figure label="7-1 "><title>An Invented Figure</title>{media}</figure>'
    assert _block(figure, None, WITH_URL) == (
        "**Figure 7-1: An Invented Figure** (https://example.invalid/figures/a.svg)"
        "\n\nAn invented caption"
    )
    assert _block(f"<figure>{media}<para>Words.</para></figure>") == (
        "[image]\n\nAn invented caption\n\nWords."
    )
    assert _block("<figure><title>T</title><caption>Direct caption</caption></figure>") == (
        "**Figure: T**\n\nDirect caption"
    )


VERBATIM: Final = ["programlisting", "screen", "literallayout", "synopsis"]


@pytest.mark.parametrize("name", VERBATIM)
def test_verbatim_elements_become_fenced_code(name: str) -> None:
    source = f"<{name}>  if (a == b) {{\n      return   one;\n  }}</{name}>"
    assert _block(source) == "```\n  if (a == b) {\n      return   one;\n  }\n```"
    assert _block(f"<{name}>\n  a = 1\n  b = 2\n  </{name}>") == "```\n  a = 1\n  b = 2\n```"


def test_fenced_code_is_neither_escaped_nor_collapsed() -> None:
    source = "<programlisting>a*b _c_ |d &lt;e&gt; \\f  x\n\ty</programlisting>"
    assert _block(source) == "```\na*b _c_ |d <e> \\f  x\n\ty\n```"
    assert _block("<programlisting><emphasis>markup</emphasis> inside</programlisting>") == (
        "```\nmarkup inside\n```"
    )


def test_fence_grows_when_the_code_contains_backticks() -> None:
    source = "<programlisting>inline `code` and\n``` fenced ```` deeper</programlisting>"
    assert _block(source) == ("`````\ninline `code` and\n``` fenced ```` deeper\n`````")
    assert _block("<screen>only `one`</screen>") == "```\nonly `one`\n```"


def test_empty_verbatim_elements_render_nothing() -> None:
    assert _block("<programlisting>   \n </programlisting>") == ""
    assert _block("<screen/>") == ""


def test_glossentry() -> None:
    entry = (
        "<glossentry><glossterm>Invented Term</glossterm>"
        "<glossdef><para>An invented definition.</para></glossdef></glossentry>"
    )
    assert _block(entry) == "**Invented Term** — An invented definition."
    two = (
        "<glossentry><glossterm>Term</glossterm><glossdef><para>One.</para><para>Two.</para></glossdef>"
        "<glossdef><para>Three.</para></glossdef></glossentry>"
    )
    assert _block(two) == "**Term** — One.\n\nTwo.\n\nThree."
    assert _block("<glossentry><glossterm>Lonely</glossterm></glossentry>") == "**Lonely**"


def test_procedure() -> None:
    body = (
        "<title>Invented Steps</title>"
        "<step><para>First.</para></step>"
        "<step><para>Second.</para>"
        "<substeps><step><para>Sub.</para></step><step><para>Sub two.</para></step></substeps>"
        "</step>"
    )
    assert _block(f"<procedure>{body}</procedure>") == "\n".join(
        [
            "**Invented Steps**",
            "",
            "1. First.",
            "2. Second.",
            "",
            "   1. Sub.",
            "   2. Sub two.",
        ]
    )


def test_sidebar_and_abstract() -> None:
    assert _block(
        "<sidebar><title>Invented Side Note</title><para>Side text.</para></sidebar>"
    ) == ("**Invented Side Note**\n\nSide text.")
    assert _block("<abstract><para>Summary.</para><para>More.</para></abstract>") == (
        "Summary.\n\nMore."
    )
    assert _block("<sidebar/>") == ""


DROPPED: Final = ["remark", "comment", "indexterm", "anchor", "titleabbrev"]


@pytest.mark.parametrize("name", DROPPED)
def test_dropped_elements(name: str) -> None:
    assert _block(f"<{name} xml:id='x1'>Hidden text.</{name}>") == ""
    assert _inline(f"Visible. <{name}>Hidden text.</{name}>Still visible.") == (
        "Visible. Still visible."
    )


def test_bibliodiv_is_a_compact_list_below_its_title() -> None:
    entry = '<biblioentry xml:id="b1"><title>Entry</title></biblioentry>'
    division = f"<bibliodiv><title>Division</title>{entry}{entry.replace('b1', 'b2')}</bibliodiv>"
    markdown, offsets = render_blocks([Block("bibliodiv", _first(division))])
    assert markdown == "**Division**\n\nEntry\nEntry"
    assert sorted(offsets) == ["b1", "b2"]
    assert markdown[offsets["b2"] :] == "Entry"


def test_bibliography_is_a_compact_list() -> None:
    first = (
        '<biblioentry xml:id="bib_1"><title>An Invented Reference</title>'
        "<publisher><publishername>Invented Publisher</publishername></publisher></biblioentry>"
    )
    second = (
        "<biblioentry><abbrev>INV</abbrev><title>Second Invented Reference</title>"
        "<bibliosource>Journal of Invented Studies</bibliosource>"
        "<pagenums>1-9</pagenums><date>2031</date></biblioentry>"
    )
    expected = "\n".join(
        [
            "An Invented Reference. Invented Publisher",
            "INV. Second Invented Reference. Journal of Invented Studies. 1-9. 2031",
        ]
    )
    markdown, offsets = render_blocks(
        [Block("biblioentry", _first(first)), Block("biblioentry", _first(second))]
    )
    assert markdown == expected
    assert offsets == {"bib_1": 0}
    bibliography = f"<bibliography><title>References</title>{first}{second}</bibliography>"
    assert _block(bibliography) == "**References**\n\n" + expected


def test_unknown_block_renders_its_children() -> None:
    assert _block(
        "<inventedblock><para>Invented text.</para><para>Second.</para></inventedblock>"
    ) == ("Invented text.\n\nSecond.")
    assert _block("<inventedblock><title>Cap</title><para>Text.</para></inventedblock>") == (
        "**Cap**\n\nText."
    )
    assert _block("<inventedblock>Loose words <literal>code</literal>.</inventedblock>") == (
        "Loose words `code`."
    )
    assert _block("<inventedblock/>") == ""
    assert _block("<blockquote><para>Quoted invented words.</para></blockquote>") == (
        "Quoted invented words."
    )


def test_a_title_of_a_block_is_a_bold_line_first() -> None:
    assert _block("<inventedblock><para>Text.</para><title>Late</title></inventedblock>") == (
        "Text.\n\n**Late**"
    )
    assert _block("<title>T</title>") == "**T**"
    assert _block("<title/>") == ""


# --- render_blocks and the offsets of the xml:ids ---------------------------------------------


OFFSET_DOCUMENT: Final = (
    '<para xml:id="p1">First.</para>'
    '<note xml:id="n1"><para xml:id="p2">In the note.</para></note>'
    '<para>See <emphasis xml:id="e1">this</emphasis> and <anchor xml:id="a1"/>that.</para>'
    '<itemizedlist xml:id="l1"><listitem><para xml:id="i1">Item.</para></listitem></itemizedlist>'
    '<table xml:id="t1" label="9-1"><caption>Cap</caption><thead><tr><th><para>Key</para></th>'
    '</tr></thead><tbody><tr><td><para xml:id="c1">Cell <literal>x</literal>.</para></td></tr>'
    "</tbody></table>"
    '<remark xml:id="r1">Hidden.</remark>'
    '<para xml:id="p3"/>'
    '<programlisting xml:id="v1">code</programlisting>'
)


def _offsets(source: str, resolver: object = None) -> tuple[str, dict[str, int]]:
    """Return the Markdown and the offsets of the blocks of a parsed fragment."""
    return render_blocks(iter(list(_root(source))), resolver)  # type: ignore[arg-type]


def test_render_blocks_separates_blocks_with_a_blank_line() -> None:
    markdown, offsets = _offsets(
        "<para>One.</para><para>Two.</para><itemizedlist><listitem>Three.</listitem></itemizedlist>"
    )
    assert markdown == "One.\n\nTwo.\n\n- Three."
    assert offsets == {}


def test_render_blocks_returns_the_offset_of_every_xml_id() -> None:
    markdown, offsets = _offsets(OFFSET_DOCUMENT)
    assert offsets == {
        "p1": 0,
        "n1": len("First.") + 2,
        "p2": len("First.") + 2 + len("> **Note:** "),
        "e1": markdown.index("*this*"),
        "l1": markdown.index("- Item."),
        "i1": markdown.index("Item."),
        "t1": markdown.index("**Table 9-1: Cap**"),
        "c1": markdown.index("Cell `x`."),
        "v1": markdown.index("```"),
    }
    assert "\x00" not in markdown
    assert markdown[offsets["p1"] :].startswith("First.")
    assert markdown[offsets["n1"] :].startswith("> **Note:** In the note.")
    assert markdown[offsets["p2"] :].startswith("In the note.")
    assert markdown[offsets["e1"] :].startswith("*this* and that.")
    assert markdown[offsets["i1"] :].startswith("Item.")
    assert markdown[offsets["t1"] :].startswith("**Table 9-1: Cap**\n\n| Key |")
    assert markdown[offsets["c1"] :].startswith("Cell `x`. |")
    assert markdown[offsets["v1"] :] == "```\ncode\n```"


def test_render_blocks_ignores_elements_that_contribute_nothing() -> None:
    markdown, offsets = _offsets(
        "<para xml:id='p'>Text.<anchor xml:id='a'/></para><para xml:id='q'/>"
    )
    assert markdown == "Text."
    assert offsets == {"p": 0}


def test_render_blocks_without_blocks() -> None:
    assert render_blocks([]) == ("", {})
    assert render_blocks(iter([])) == ("", {})
    assert render_blocks([_first("<remark xml:id='r'>Hidden.</remark>")]) == ("", {})


def test_render_blocks_keeps_the_first_offset_of_a_repeated_id() -> None:
    table = (
        "<table><thead><tr><th><para>A</para></th></tr></thead><tbody>"
        '<tr><td rowspan="2"><para xml:id="carried">Up</para></td><td><para>a</para></td></tr>'
        "<tr><td><para>b</para></td></tr></tbody></table>"
    )
    markdown, offsets = _offsets(table)
    assert markdown.count("Up") == 2
    assert markdown[offsets["carried"] :].startswith("Up | a |")
    assert len(offsets) == 1


def test_render_block_accepts_blocks_and_elements_and_render_inline_the_children() -> None:
    element = _first("<para xml:id='p'>Invented <emphasis>words</emphasis>.</para>")
    assert render_block(Block("para", element)) == "Invented *words*."
    assert render_block(element) == "Invented *words*."
    assert render_inline(element) == "Invented *words*."
    listing = _first("<programlisting>a\n b</programlisting>")
    assert render_inline(listing) == "a b"
    assert render_inline(_first("<emphasis role='bold'> x <literal>y</literal> </emphasis>")) == (
        "x `y`"
    )
    assert render_inline(etree.Comment("para")) == ""
    assert render_inline(None) == ""  # type: ignore[arg-type]


FORGED: Final = "\x00forged\x01"
"""A complete marker as it would have to appear in content to forge an offset."""


def test_lxml_admits_no_control_characters() -> None:
    """The offset scheme rests on U+0000 and U+0001 never occurring in an element tree. With
    this libxml2 (lxml 6.2.1, huge-tree mode on) ``&#1;`` and ``&#0;`` are fatal errors, not
    warnings, and lxml refuses the characters as the text of a tree as well; should another
    version admit them, ``_leaf`` strips them and this test has to be rewritten."""
    document = b"<para xml:id='p'>&#1;forged&#0;x</para>"
    with pytest.raises(etree.XMLSyntaxError, match="invalid xmlChar value"):
        etree.fromstring(document, make_parser())
    with pytest.raises(ValueError, match="control characters"):
        _first("<para>x</para>").text = FORGED


def _tree(source: str) -> Any:
    """Return the first element of ``source`` as a tree of the standard library.

    The renderer only needs ``tag``, ``text``, ``tail`` and ``get`` of an element; such a tree
    is the only way to put the marker characters into content at all.
    """
    return ET.fromstring(f'<root xmlns="{NS}">{source}</root>')[0]


def test_control_characters_of_a_tree_cannot_forge_an_offset() -> None:
    """Whatever path content takes into the output, the marker characters are removed there:
    text nodes, verbatim code, MathML text, attributes, ``xml:id`` values and resolver
    answers. The text around them stays, and only the ``xml:id`` of the elements themselves
    is recorded."""

    class Forging:
        def resolve_xref(self, linkend: str, xrefstyle: str | None) -> str | None:
            return f"{FORGED}x"

        def resolve_olink(
            self, targetdoc: str, targetptr: str, xrefstyle: str | None
        ) -> str | None:
            return "\x01x\x00"

        def resolve_link(self, linkend: str) -> str | None:
            return None

    para = _tree("<para xml:id='p'>x</para>")
    para.text = f"{FORGED}x{FORGED}"
    assert render_blocks([para]) == ("forgedxforged", {"p": 0})
    assert render_block(para) == "forgedxforged"
    assert render_inline(para) == "forgedxforged"
    listing = _tree("<programlisting xml:id='v'>x</programlisting>")
    listing.text = f"{FORGED}print()\n\x01other\x00"
    assert render_blocks([listing]) == ("```\nforgedprint()\nother\n```", {"v": 0})
    node = _tree(f'<math xmlns="{MATHML_NS}"><mi>x</mi></math>')
    node[0].text = f"{FORGED}x"
    assert math_to_text(node) == "forgedx"
    xref = _tree("<xref linkend='x'/>")
    xref.set("linkend", f"{FORGED}x")
    assert render_blocks([xref]) == ("[ref forgedx]", {})
    link = _tree("<link url='https://example.invalid/'>t</link>")
    link.set("url", f"https://example.invalid/{FORGED}x")
    assert render_block(link) == "[t](https://example.invalid/forgedx)"
    figure = _tree("<figure><title>T</title></figure>")
    figure.set("label", f"{FORGED}L")
    assert render_block(figure) == "**Figure forgedL: T**"
    para.set(XML_ID_ATTR, f"{FORGED}p")
    assert render_blocks([para]) == ("forgedxforged", {"forgedp": 0})
    references = "<para xml:id='p'><xref linkend='x'/> <olink targetdoc='d' targetptr='x'/></para>"
    assert render_blocks([_tree(references)], Forging()) == ("forgedx x", {"p": 0})


# --- tables ----------------------------------------------------------------------------------


def _lines(*rows: str) -> str:
    return "\n".join(rows)


def test_table_with_a_thead() -> None:
    table = _rows(
        "<thead><tr><th><para>Key</para></th><th><para>Meaning</para></th></tr></thead>"
        "<tbody><tr><td><para>a</para></td><td><para>Alpha</para></td></tr>"
        "<tr><td><para>b</para></td><td><para>Beta</para></td></tr></tbody>"
    )
    assert render_table_markdown(table) == _lines(
        "| Key | Meaning |", "| --- | --- |", "| a | Alpha |", "| b | Beta |"
    )


CAPTIONED: Final = (
    '<table xml:id="table_1-1" label="1-1"><caption>An Invented Caption</caption>'
    "<thead><tr><th><para>Key</para></th></tr></thead>"
    "<tbody><tr><td><para>a</para></td></tr></tbody></table>"
)
CAPTION_LINES: Final = "| Key |\n| --- |\n| a |"
CAPTION_LINE: Final = "**Table 1-1: An Invented Caption**"


def test_table_rendered_as_a_block_writes_its_caption_line() -> None:
    assert _block(CAPTIONED) == f"{CAPTION_LINE}\n\n{CAPTION_LINES}"
    assert _block(CAPTIONED, RESOLVER) == f"{CAPTION_LINE}\n\n{CAPTION_LINES}"
    assert _block(f"<note>{CAPTIONED}</note>") == "\n".join(
        ["> **Note:**", ">", f"> {CAPTION_LINE}", ">"]
        + [f"> {line}" for line in CAPTION_LINES.split("\n")]
    )


def test_caption_line_keeps_only_the_parts_that_exist() -> None:
    without_label = CAPTIONED.replace(' label="1-1"', "")
    assert _block(without_label) == f"**An Invented Caption**\n\n{CAPTION_LINES}"
    without_caption = CAPTIONED.replace("<caption>An Invented Caption</caption>", "")
    assert _block(without_caption) == CAPTION_LINES
    spaced = CAPTIONED.replace(' label="1-1"', ' label=" 2-2 "').replace(
        "An Invented Caption", "  Spaced   Caption\n"
    )
    assert _block(spaced).split("\n")[0] == "**Table 2-2: Spaced Caption**"
    informal = CAPTIONED.replace("<table ", "<informaltable ", 1).replace(
        "</table>", "</informaltable>"
    )
    assert _block(informal) == f"{CAPTION_LINE}\n\n{CAPTION_LINES}"


def test_caption_line_escapes_markdown_characters_like_prose() -> None:
    marked = CAPTIONED.replace(
        "An Invented Caption", "A *marked* caption | with &lt;pipes&gt; \\ and _x_"
    )
    assert _block(marked).split("\n")[0] == (
        r"**Table 1-1: A \*marked\* caption \| with \<pipes> \\ and \_x\_**"
    )
    assert _block(marked, None, RenderOptions(escape=False)).split("\n")[0] == (
        "**Table 1-1: A *marked* caption | with <pipes> \\ and _x_**"
    )


def test_render_table_markdown_adds_the_caption_line_only_on_request() -> None:
    table = parse_table(_first(CAPTIONED))
    assert render_table_markdown(table) == CAPTION_LINES
    assert render_table_markdown(table, resolver=RESOLVER) == CAPTION_LINES
    assert (
        render_table_markdown(table, include_caption=True) == f"{CAPTION_LINE}\n\n{CAPTION_LINES}"
    )
    assert (
        render_table_markdown(table, header=[["New"]], resolver=RESOLVER, include_caption=True)
        == f"{CAPTION_LINE}\n\n| New |\n| --- |\n| a |"
    )
    with pytest.raises(TypeError):
        render_table_markdown(table, True)  # type: ignore[call-overload]


def test_no_caption_line_above_a_cals_fallback_or_an_empty_table() -> None:
    """The plain text of a CALS fallback already contains the caption; an empty table has
    nothing to put the line above."""
    cals = _rows(
        "<caption>Cap</caption><tgroup cols='1'><tbody>"
        "<row><entry>only *raw*</entry></row></tbody></tgroup>"
    )
    assert render_table_markdown(cals, include_caption=True) == r"Cap only \*raw\*"
    assert (
        render_table_markdown(_rows("<caption>Only a caption</caption>"), include_caption=True)
        == ""
    )


def test_a_table_without_rows_keeps_its_text() -> None:
    assert _block(
        '<table xml:id="t" label="1-1"><caption>Cap</caption><para>Loose words.</para></table>'
    ) == ("**Table 1-1: Cap**\n\nLoose words.")
    assert _block("<table><colgroup/><thead/><para>Bare.</para></table>") == "Bare."
    assert _block("<table/>") == ""
    assert _block("<table><tbody><tr><td><para>Deep.</para></td></tr></tbody></table>") == (
        "| Deep. |\n| --- |"
    )


def test_first_row_of_th_cells_is_the_header() -> None:
    table = _rows(
        "<tbody><tr><th>K</th><th>M</th></tr><tr><td><para>a</para></td><td><para>b</para></td></tr></tbody>"
    )
    assert render_table_markdown(table) == _lines("| K | M |", "| --- | --- |", "| a | b |")


def test_without_a_header_the_first_grid_row_becomes_the_header() -> None:
    table = _rows(
        "<tbody><tr><td><para>r1a</para></td><td><para>r1b</para></td></tr><tr><td><para>r2a</para></td><td><para>r2b</para></td></tr></tbody>"
    )
    assert render_table_markdown(table) == _lines("| r1a | r1b |", "| --- | --- |", "| r2a | r2b |")
    single = _rows("<tbody><tr><td><para>only</para></td></tr></tbody>")
    assert render_table_markdown(single) == _lines("| only |", "| --- |")


def test_an_explicit_header_replaces_the_table_header() -> None:
    table = _rows(
        "<thead><tr><th><para>Old A</para></th><th><para>Old B</para></th></tr></thead>"
        "<tbody><tr><td><para>a</para></td><td><para>b</para></td></tr></tbody>"
    )
    expected = _lines("| New A | New B |", "| --- | --- |", "| a | b |")
    assert render_table_markdown(table, header=[["New A", "New B"]]) == expected
    headerless = _rows("<tbody><tr><td><para>a</para></td><td><para>b</para></td></tr></tbody>")
    assert render_table_markdown(headerless, header=[["A*|"]]) == _lines(
        r"| A\*\| |  |", "| --- | --- |", "| a | b |"
    )


def test_multi_row_headers_are_merged_into_one_row() -> None:
    table = _rows(
        "<thead><tr><th><para>Group</para></th><th colspan='2'><para>SCU</para></th></tr>"
        "<tr><th><para>Usage</para></th><th><para>Requirement</para></th><th><para>Zero</para></th></tr></thead>"
        "<tbody><tr><td><para>a</para></td><td><para>b</para></td><td><para>c</para></td></tr></tbody>"
    )
    assert render_table_markdown(table) == _lines(
        "| Group Usage | SCU Requirement | SCU Zero |",
        "| --- | --- | --- |",
        "| a | b | c |",
    )


def test_carried_cells_repeat_their_text() -> None:
    table = _rows(
        "<thead><tr><th><para>IE</para></th><th><para>Module</para></th></tr></thead>"
        '<tbody><tr><td rowspan="3"><para>Sample Image</para></td><td><para>M1</para></td></tr>'
        "<tr><td><para>M2</para></td></tr><tr><td><para>M3</para></td></tr></tbody>"
    )
    assert render_table_markdown(table) == _lines(
        "| IE | Module |",
        "| --- | --- |",
        "| Sample Image | M1 |",
        "| Sample Image | M2 |",
        "| Sample Image | M3 |",
    )


def test_pipes_are_escaped_in_cells() -> None:
    table = _rows(
        "<tbody><tr><td><para>a|b</para></td><td><para><literal>x|y</literal></para></td>"
        "<td><para>already \\| escaped</para></td></tr></tbody>"
    )
    assert render_table_markdown(table) == _lines(
        r"| a\|b | `x\|y` | already \\\| escaped |",
        "| --- | --- | --- |",
    )
    markdown, _ = _offsets(
        "<table><thead><tr><th><para>K</para></th></tr></thead><tbody><tr><td><para>a|b</para></td>"
        "</tr></tbody></table>"
    )
    assert markdown == _lines("| K |", "| --- |", r"| a\|b |")


def test_a_pipe_behind_an_escaped_backslash_is_escaped_too() -> None:
    """Only a pipe behind an odd number of backslashes is escaped already."""
    counts = (0, 1, 2, 3, 4, 5)

    def escaped(count: int) -> str:
        return "\\" * (count if count % 2 else count + 1) + "|x"

    prose = _rows(
        "<tbody><tr>"
        + "".join(f"<td><para>{'\\' * n}|x</para></td>" for n in counts)
        + "</tr></tbody>"
    )
    assert render_table_markdown(prose, options=RenderOptions(escape=False)) == _lines(
        "| " + " | ".join(escaped(n) for n in counts) + " |", "| " + " | ".join(["---"] * 6) + " |"
    )
    assert render_table_markdown(prose) == _lines(
        "| " + " | ".join("\\" * (2 * n + 1) + "|x" for n in counts) + " |",
        "| " + " | ".join(["---"] * 6) + " |",
    )
    code = _rows(
        "<tbody><tr>"
        + "".join(f"<td><para><literal>{'\\' * n}|x</literal></para></td>" for n in counts)
        + "</tr></tbody>"
    )
    assert render_table_markdown(code) == _lines(
        "| " + " | ".join(f"`{escaped(n)}`" for n in counts) + " |",
        "| " + " | ".join(["---"] * 6) + " |",
    )


def test_multi_paragraph_cells_are_joined_with_br() -> None:
    table = _rows(
        "<thead><tr><th><para>Name</para></th></tr></thead>"
        "<tbody><tr><td><para>One.</para>"
        "<para>Two <emphasis>words</emphasis>.</para></td></tr></tbody>"
    )
    assert render_table_markdown(table) == _lines("| Name |", "| --- |", "| One.<br>Two *words*. |")


def test_references_inside_cells_use_the_resolver() -> None:
    table = _rows(
        "<thead><tr><th><para>IE</para></th><th><para>Reference</para></th></tr></thead>"
        "<tbody><tr><td><para>Image</para></td>"
        '<td><para><xref linkend="sect_C.7.1.1" xrefstyle="select: labelnumber"/>'
        "</para></td></tr></tbody>"
    )
    unresolved = _lines("| IE | Reference |", "| --- | --- |", "| Image | [ref sect_C.7.1.1] |")
    assert render_table_markdown(table) == unresolved
    assert render_table_markdown(table, resolver=RESOLVER) == _lines(
        "| IE | Reference |", "| --- | --- |", "| Image | Section C.7.1.1 |"
    )
    source = _root(
        '<table xml:id="t"><thead><tr><th><para>IE</para></th></tr></thead>'
        "<tbody><tr><td><para>Image</para></td></tr></tbody></table>"
    )[0]
    assert render_block(source, RESOLVER).startswith("| IE |")


def test_empty_uneven_and_headerless_tables() -> None:
    assert render_table_markdown(_rows("")) == ""
    assert render_table_markdown(
        _rows("<tbody><tr><td><para>a</para></td></tr><tr/></tbody>")
    ) == _lines("| a |", "| --- |", "|  |")
    assert render_table_markdown(
        _rows("<tbody><tr><td><para>a</para></td></tr><tr><td/><td><para/></td></tr></tbody>")
    ) == _lines("| a |  |", "| --- | --- |", "|  |  |")
    assert render_table_markdown(_rows("<caption>Only a caption</caption>")) == ""


def test_cals_fallback_is_plain_text() -> None:
    table = _rows(
        "<caption>Cap</caption><tgroup cols='1'><tbody>"
        "<row><entry>only *raw*</entry></row></tbody></tgroup>"
    )
    assert render_table_markdown(table) == r"Cap only \*raw\*"


def test_render_cell_joins_the_cell_blocks_with_blank_lines() -> None:
    table = _rows(
        "<tbody><tr><td><para>One.</para><para>Two.</para></td><td/><td><para> </para></td>"
        "<th>Bare</th><td><para>A <emphasis>marked</emphasis> cell.</para></td></tr></tbody>"
    )
    assert render_cell(table.rows[0][0]) == "One.\n\nTwo."
    assert render_cell(table.rows[0][1]) == ""
    assert render_cell(table.rows[0][2]) == ""
    assert render_cell(table.rows[0][3]) == "Bare"
    assert render_cell(table.rows[0][4]) == "A *marked* cell."
    assert render_cell(Cell("", (), 1, 1, False)) == ""
    assert (
        render_cell(Cell("raw *text*", (), 1, 1, False), None, RenderOptions(escape=False))
        == "raw *text*"
    )


def test_render_cell_resolves_references_and_keeps_markup() -> None:
    entry = (
        '<td><para><xref linkend="sect_C.7.1.1" xrefstyle="select: label title"/></para>'
        "<para>More.</para></td>"
    )
    cell = parse_table(_first(f"<table><tbody><tr>{entry}</tr></tbody></table>")).rows[0][0]
    assert render_cell(cell) == "[ref sect_C.7.1.1]\n\nMore."
    assert render_cell(cell, RESOLVER) == "Section C.7.1.1 Invented General Series\n\nMore."


def test_render_cell_with_a_nested_table_or_list_never_raises() -> None:
    nested = (
        "<td><para>Outer.</para>"
        "<table><tbody><tr><td><para>Inner.</para></td></tr></tbody></table></td>"
    )
    table = parse_table(_first(f"<table><tbody><tr>{nested}</tr></tbody></table>"))
    assert "Inner." in render_cell(table.rows[0][0])
    listing = "<td><itemizedlist><listitem><para>Item.</para></listitem></itemizedlist></td>"
    table = parse_table(_first(f"<table><tbody><tr>{listing}</tr></tbody></table>"))
    assert render_table_markdown(table) == _lines("| - Item. |", "| --- |")


# --- probes of It4 QA: references and notes inside cells, nested definition lists ------------


def test_xref_inside_emphasis_inside_a_cell_with_a_pipe() -> None:
    cell = (
        '<td><para xml:id="c1">See <emphasis role="bold">'
        '<xref linkend="table_C.7-10" xrefstyle="select: label"/></emphasis> and a|b.</para></td>'
    )
    head = "<thead><tr><th><para>Ref</para></th></tr></thead>"
    table = parse_table(_first(f"<table>{head}<tbody><tr>{cell}</tr></tbody></table>"))
    assert render_table_markdown(table, resolver=RESOLVER) == _lines(
        "| Ref |", "| --- |", r"| See **Table C.7-10** and a\|b. |"
    )
    assert render_table_markdown(table) == _lines(
        "| Ref |", "| --- |", r"| See **[ref table_C.7-10]** and a\|b. |"
    )
    assert render_cell(table.rows[1][0], RESOLVER) == r"See **Table C.7-10** and a\|b."
    source = (
        f'<para xml:id="p1">Before.</para><table xml:id="t1">{head}'
        f"<tbody><tr>{cell}</tr></tbody></table>"
    )
    markdown, offsets = _offsets(source, RESOLVER)
    assert offsets == {
        "p1": 0,
        "t1": len("Before.\n\n"),
        "c1": markdown.index("See **Table C.7-10**"),
    }
    assert markdown[offsets["c1"] :] == r"See **Table C.7-10** and a\|b. |"


def test_footnote_inside_a_table_cell() -> None:
    inline = (
        '<td><para xml:id="c1">Claim.'
        "<footnote><para>An invented footnote.</para></footnote></para></td>"
    )
    table = parse_table(_first(f"<table><tbody><tr>{inline}</tr></tbody></table>"))
    assert render_table_markdown(table) == _lines(
        "| Claim. (Footnote: An invented footnote.) |", "| --- |"
    )
    assert render_cell(table.rows[0][0]) == "Claim. (Footnote: An invented footnote.)"
    sibling = (
        "<td><para xml:id='a'>A.</para>"
        "<footnote><para>Two lines.</para><para>Of note.</para></footnote></td>"
    )
    table = parse_table(_first(f"<table><tbody><tr>{sibling}</tr></tbody></table>"))
    assert render_table_markdown(table) == _lines(
        "| A.<br>(Footnote: Two lines. Of note.) |", "| --- |"
    )


def test_nested_variablelist_inside_a_listitem() -> None:
    inner = (
        "<variablelist><varlistentry><term>Inner</term>"
        "<listitem><para>Inner definition.</para></listitem></varlistentry></variablelist>"
    )
    outer = (
        "<variablelist><varlistentry><term>Outer</term>"
        f"<listitem><para>Outer definition.</para>{inner}</listitem></varlistentry></variablelist>"
    )
    assert _block(outer) == "**Outer** — Outer definition.\n\n**Inner** — Inner definition."
    item = f"<listitem><para>Item.</para>{inner}</listitem>"
    assert _block(f"<itemizedlist>{item}</itemizedlist>") == (
        "- Item.\n\n  **Inner** — Inner definition."
    )


# --- MathML ----------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("inner", "expected"),
    [
        ("<msub><mi>a</mi><mi>i</mi></msub>", "a_i"),
        ("<msup><mi>x</mi><mn>2</mn></msup>", "x^2"),
        ("<msubsup><mi>x</mi><mi>i</mi><mn>2</mn></msubsup>", "x_i^2"),
        ("<mfrac><mn>1</mn><mn>2</mn></mfrac>", "(1)/(2)"),
        ("<msqrt><mrow><mi>x</mi><mo>+</mo><mn>1</mn></mrow></msqrt>", "sqrt(x+1)"),
        ("<mrow><mi>a</mi><mo>=</mo><mn>1</mn></mrow>", "a=1"),
        ("<mi>a</mi><mo>=</mo><mn>12</mn>", "a=12"),
        ("<mtext>where x</mtext><mtext>holds</mtext>", "where xholds"),
        (
            "<mtable><mtr><mtd><mi>a</mi></mtd><mtd><mi>b</mi></mtd></mtr><mtr><mtd><mi>c</mi></mtd><mtd><mi>d</mi></mtd></mtr></mtable>",
            "a & b; c & d",
        ),
        ("<mstyle><msup><mi>x</mi><mn>2</mn></msup></mstyle>", "x^2"),
        (
            "<munderover><mi>lim</mi><mrow><mi>n</mi><mo>\u2192</mo><mn>0</mn></mrow><mrow><mi>n</mi><mo>\u2192</mo><mn>\u221e</mn></mrow></munderover>",
            "limn\u21920n\u2192\u221e",
        ),
        ("<mfenced><mi>a</mi><mi>b</mi></mfenced>", "ab"),
        ("<mspace width='1em'/>x", "x"),
        ("<msub><mi>a</mi></msub>", "a"),
        ("<mfrac><mn>1</mn></mfrac>", "1"),
        ("<mfrac><mn>1</mn><mn>2</mn><mn>3</mn></mfrac>", "(1)/(2)/(3)"),
        ("<mtable><mtr><mtd><mfrac><mn>1</mn><mn>2</mn></mfrac></mtd></mtr></mtable>", "(1)/(2)"),
        ("a<mi>b</mi>c", "abc"),
    ],
)
def test_math_to_text(inner: str, expected: str) -> None:
    assert math_to_text(_math(inner)) == expected


def test_math_to_text_nested() -> None:
    inner = "<mfrac><msub><mi>a</mi><mn>1</mn></msub><msup><mi>b</mi><mn>2</mn></msup></mfrac>"
    assert math_to_text(_math(inner)) == "(a_1)/(b^2)"
    assert (
        math_to_text(_math("<msqrt><mfrac><mn>1</mn><mn>2</mn></mfrac></msqrt>")) == "sqrt((1)/(2))"
    )


def test_math_to_text_ignores_whitespace_between_elements() -> None:
    inner = "\n  <mi>a</mi><mo>=</mo>\n  <mfrac><mn>1</mn>\n        <mn>2</mn></mfrac>\n"
    assert math_to_text(_math(inner)) == "a=(1)/(2)"
    assert (
        math_to_text(_math("<mtext>  spaced   words \u00a0 here </mtext>")) == "spaced words here"
    )
    assert math_to_text(_math(f"<mtext>a{Z}b</mtext>")) == "ab"


def test_math_to_text_on_a_sub_element_comments_and_annotation() -> None:
    root = _math("<msub><mi>a</mi><mn>2</mn></msub><!-- hidden --><mtext>t</mtext>")
    assert math_to_text(root[0]) == "a_2"
    assert math_to_text(etree.Comment("mi")) == ""
    semantics = _math(
        "<semantics><msup><mi>x</mi><mn>2</mn></msup><annotation>x^2</annotation></semantics>"
    )
    assert math_to_text(semantics) == "x^2"
    assert math_to_text(semantics[0]) == "x^2"
    plain = etree.fromstring(b"<msub><mi>a</mi><mn>2</mn></msub>", make_parser())
    assert math_to_text(plain) == "a_2"
    docbook = _first("<msub><para>a 2</para></msub>")
    assert math_to_text(docbook) == "a 2"


def test_math_in_documents() -> None:
    frac = (
        f"<math xmlns='{MATHML_NS}'><mi>a</mi><mo>=</mo><mfrac><mn>1</mn><mn>2</mn></mfrac></math>"
    )
    assert _block(f"<informalequation>{frac}</informalequation>") == "a=(1)/(2)"
    assert _block(f"<equation><title>Law</title>{frac}</equation>") == "**Law**\n\na=(1)/(2)"
    assert _inline(f"x <inlineequation>{frac}</inlineequation> y") == "x a=(1)/(2) y"
    assert _block(f"<para>Rule: <emphasis>see</emphasis> {frac}</para>") == (
        "Rule: *see* a=(1)/(2)"
    )


# --- malformed nesting and unknown objects -------------------------------------------------


MALFORMED: Final = [
    "<emphasis role='bold'>Inline in block position.</emphasis>",
    "<para>a <emphasis><para>b</para></emphasis> c</para>",
    "<para>Text.<footnote><para>One.</para><para>Two.</para></footnote></para>",
    "<para><literal><para>code around a block</para></literal></para>",
    "<listitem><para>Without a list.</para></listitem>",
    "<step><para>Without a procedure.</para></step>",
    "<substeps><step><para>Alone.</para></step></substeps>",
    "<varlistentry><listitem><para>termless</para></listitem></varlistentry>",
    "<term><para>term</para></term>",
    "<glossdef><para>def</para></glossdef>",
    "<para><table><tbody><tr><td><para>cell</para></td></tr></tbody></table></para>",
    "<emphasis><itemizedlist><listitem><para>deep</para></listitem></itemizedlist></emphasis>",
    "<note><para>a</para><table><tbody><tr><td><para>b</para></td></tr></tbody></table></note>",
    "<itemizedlist><listitem><itemizedlist><listitem><para>nested</para></listitem></itemizedlist></listitem></itemizedlist>",
    "<para>before<programlisting>code\n  line</programlisting>after</para>",
    "<para><variablelist><varlistentry><term>t</term><listitem><para>d</para></listitem></varlistentry></variablelist></para>",
    "<para/>",
    "<note/>",
    "<itemizedlist/>",
    "<orderedlist/>",
    "<variablelist/>",
    "<table/>",
    "<example/>",
    "<figure/>",
    "<glossentry/>",
    "<procedure/>",
    "<bibliography/>",
    "<sidebar/>",
    "<abstract/>",
    "<title/>",
    "<para><emphasis><phrase><footnote><para/></footnote></phrase></emphasis></para>",
    "<para><!-- comment -->text<?pi data?>more</para>",
    "<para>text with <link linkend='x'>a <quote>quoted <emphasis>nested</emphasis> "
    "link</quote></link>.</para>",
    "<xref linkend='unknown' xrefstyle='select: title'/>",
    "<olink targetdoc='' targetptr=''/>",
    "<para>a<xref linkend='sect_C.7.1.1'/>b</para>",
    "<para><emphasis role='bold'></emphasis></para>",
    "<para>   </para>",
    "<para><sp/><sp/></para>",
    "<para><trademark class='unknown'>Invented</trademark></para>",
    "<para><link linkend='sect_1'><itemizedlist>"
    "<listitem><para>in a link</para></listitem></itemizedlist></link></para>",
    "<itemizedlist><listitem><para>a</para><para>b</para></listitem>loose text</itemizedlist>",
    "<orderedlist numeration='upperroman'><listitem><para>i</para></listitem></orderedlist>",
    "<para><subscript><superscript>both</superscript></subscript></para>",
    "<invented><invented2><para>deep unknown</para></invented2></invented>",
    "<para><inventeda><inventedb><inventedc>text</inventedc></inventedb></inventeda></para>",
]


@pytest.mark.parametrize("source", MALFORMED, ids=[str(index) for index in range(len(MALFORMED))])
@pytest.mark.parametrize("resolver", [None, RESOLVER], ids=["no-resolver", "resolver"])
def test_malformed_nesting_never_raises(source: str, resolver: object) -> None:
    for result in (
        _block(source, resolver),
        _inline(source, resolver),
        _offsets(source, resolver)[0],
    ):
        assert isinstance(result, str)
        assert "\x00" not in result
        assert "\x01" not in result
    assert isinstance(math_to_text(_first(source)), str)


def test_malformed_nesting_still_reads_well() -> None:
    assert _block("<emphasis role='bold'>Inline in block position.</emphasis>") == (
        "**Inline in block position.**"
    )
    assert _block("<para>a <emphasis><para>b</para></emphasis> c</para>") == "a *b* c"
    assert _block("<para>Text.<footnote><para>One.</para><para>Two.</para></footnote></para>") == (
        "Text. (Footnote: One. Two.)"
    )
    assert _block("<step><para>Without a procedure.</para></step>") == "Without a procedure."
    assert _block("<substeps><step><para>Alone.</para></step></substeps>") == "1. Alone."
    assert (
        _block("<para><emphasis><phrase><footnote><para/></footnote></phrase></emphasis></para>")
        == ""
    )
    assert _block("<para>   </para>") == ""
    assert _block("<para><sp/><sp/></para>") == ""
    assert _block("<para><!-- comment -->text<?pi data?>more</para>") == "textmore"
    assert _block(
        "<itemizedlist><listitem><para>a</para><para>b</para></listitem>loose text</itemizedlist>"
    ) == ("- a\n\n  b\n\nloose text")


def test_unknown_objects_do_not_raise() -> None:
    """Anything that is neither a ``Block`` nor an element renders as an empty string."""
    for odd in (None, 42, "text", object(), etree.Comment("c"), etree.PI("pi", "d"), [1, 2]):
        assert render_block(odd) == ""  # type: ignore[arg-type]
        assert render_inline(odd) == ""  # type: ignore[arg-type]
        assert math_to_text(odd) == ""  # type: ignore[arg-type]
        assert render_block(Block("invented", odd)) == ""  # type: ignore[arg-type]
    assert render_blocks([None, "x", 42]) == ("", {})  # type: ignore[list-item]


@pytest.mark.parametrize("depth", [30, 300, 1200])
def test_deeply_nested_markup_does_not_exhaust_the_recursion_limit(depth: int) -> None:
    inline = "<phrase>" * depth + "deep" + "</phrase>" * depth
    assert "deep" in _inline(inline)
    assert "deep" in _block(f"<para>{inline}</para>")
    blocks = "<invented>" * depth + "<para>deep</para>" + "</invented>" * depth
    assert "deep" in _block(blocks)
    # Two elements per repetition: 1200 pairs would nest 2402 levels, past what libxml2 2.14 parses.
    pairs = _repetitions(depth, "<itemizedlist><listitem>")
    lists = (
        "<itemizedlist><listitem>" * pairs
        + "<para>deep</para>"
        + "</listitem></itemizedlist>" * pairs
    )
    assert depth <= _tree_depth(_first(lists)) <= LIBXML_MAX_DEPTH
    assert "deep" in _block(lists)
    math = "<mrow>" * depth + "<mi>deep</mi>" + "</mrow>" * depth
    assert "deep" in math_to_text(_math(math))
    assert "deep" in _block(f"<para><inlineequation>{math}</inlineequation></para>")
    markdown, offsets = _offsets(f"<para xml:id='p'>{inline}</para>")
    assert offsets == {"p": 0}
    assert "deep" in markdown


def test_deep_mathml_gives_flat_text_instead_of_a_recursion_error() -> None:
    """``math_to_text`` recurses on its own, outside the depth guard of the engine: nested
    deeper than its own guard (32 levels below the root) an element gives the concatenated
    text of its subtree."""
    deep = 1500
    rows = "<mrow>" * deep + "<msup><mi>x</mi><mn>2</mn></msup>" + "</mrow>" * deep
    assert math_to_text(_math(rows)) == "x2"
    sups = "<msup><mi>s</mi>" * deep + "<mi>deep</mi>" + "</msup>" * deep
    assert "deep" in math_to_text(_math(sups))
    fracs = "<mfrac>" * deep + "<mn>1</mn><mn>deep</mn>" + "</mfrac>" * deep
    assert "deep" in math_to_text(_math(fracs))
    inner = "<msup><mi>x</mi><mn>2</mn></msup>"
    assert math_to_text(_math("<mrow>" * 30 + inner + "</mrow>" * 30)) == "x^2"
    assert math_to_text(_math("<mrow>" * 31 + inner + "</mrow>" * 31)) == "x2"
    cells = "<mn>1</mn><mn>2</mn>"
    assert math_to_text(_math("<mfrac>" * 31 + cells + "</mfrac>" * 31)) == "(1)/(2)"
    assert math_to_text(_math("<mfrac>" * 32 + cells + "</mfrac>" * 32)) == "12"


GUARD_CHAINS: Final = {
    "admonitions": ("<para><note>", "</note></para>", "deep"),
    "containers": ("<para><listitem>", "</listitem></para>", "deep"),
    "entries": ("<variablelist><varlistentry>", "</varlistentry></variablelist>", "deep"),
    "figures": ("<para><figure>", "</figure></para>", "deep"),
    "footnotes": ("<para><footnote>", "</footnote></para>", "deep"),
    "glossdefs": ("<para><glossdef>", "</glossdef></para>", "deep"),
    "links": ("<link linkend='x'>", "</link>", "deep"),
    "lists": (
        "<itemizedlist><listitem>",
        "</listitem></itemizedlist>",
        "<listitem>deep</listitem>",
    ),
    "math": (
        f"<para><inlineequation><math xmlns='{MATHML_NS}'><mrow>",
        "</mrow></math></inlineequation></para>",
        "deep",
    ),
    "sidebars": ("<para><sidebar>", "</sidebar></para>", "deep"),
    "steps": ("<procedure><step>", "</step></procedure>", "deep"),
    "unknown": ("<invented>", "</invented>", "deep"),
}


def _from_stack(depth: int, action: Callable[[], str]) -> str:
    """Call ``action`` with ``depth`` extra Python frames on the call stack."""
    if depth == 0:
        return action()
    return _from_stack(depth - 1, action)


@pytest.mark.parametrize("depth", [99, 100, 101, 600])
@pytest.mark.parametrize("chain", sorted(GUARD_CHAINS))
def test_markup_at_the_recursion_guard_renders_from_a_deep_caller_stack(
    chain: str, depth: int
) -> None:
    """The deepest chain costs six interpreter frames per level; with 200 frames already on the
    caller's stack the guard must still stop short of the default limit of 1000.

    Each chain nests at least ``depth`` elements deep and at most :data:`LIBXML_MAX_DEPTH`, so
    libxml2 parses it on every platform.
    """
    opening, closing, leaf = GUARD_CHAINS[chain]
    repetitions = _repetitions(depth, opening)
    element = _first(opening * repetitions + leaf + closing * repetitions)
    assert depth <= _tree_depth(element) <= LIBXML_MAX_DEPTH
    assert "deep" in _from_stack(200, lambda: render_block(element))
    assert "deep" in _from_stack(200, lambda: render_inline(element))
    assert "deep" in _from_stack(200, lambda: render_blocks([element])[0])


def test_a_failing_resolver_is_not_masked() -> None:
    class Broken:
        def resolve_xref(self, linkend: str, xrefstyle: str | None) -> str | None:
            raise RuntimeError("resolver failed")

        def resolve_olink(
            self, targetdoc: str, targetptr: str, xrefstyle: str | None
        ) -> str | None:
            return None

        def resolve_link(self, linkend: str) -> str | None:
            return None

    with pytest.raises(RuntimeError, match="resolver failed"):
        _inline("<xref linkend='x'/>", Broken())
    with pytest.raises(RuntimeError, match="resolver failed"):
        _offsets("<para><xref linkend='x'/></para>", Broken())
    with pytest.raises(RuntimeError, match="resolver failed"):
        render_table_markdown(
            _rows("<tbody><tr><td><para><xref linkend='x'/></para></td></tr></tbody>"),
            resolver=Broken(),
        )


def test_a_failing_figure_url_callable_is_not_masked() -> None:
    def failing(fileref: str) -> str | None:
        raise ValueError("no url")

    media = "<mediaobject><imageobject><imagedata fileref='x.png'/></imageobject></mediaobject>"
    with pytest.raises(ValueError, match="no url"):
        _block(f"<figure>{media}</figure>", None, RenderOptions(figure_url=failing))


def test_every_resolver_method_and_callback_propagates_its_exception_unchanged() -> None:
    sentinel = LookupError("resolver failed")

    class Broken:
        def resolve_xref(self, linkend: str, xrefstyle: str | None) -> str | None:
            raise sentinel

        def resolve_olink(
            self, targetdoc: str, targetptr: str, xrefstyle: str | None
        ) -> str | None:
            raise sentinel

        def resolve_link(self, linkend: str) -> str | None:
            raise sentinel

    def failing(fileref: str) -> str | None:
        raise sentinel

    media = "<mediaobject><imageobject><imagedata fileref='a.png'/></imageobject></mediaobject>"
    references = (
        "<para>See <xref linkend='x' xrefstyle='select: title'/>.</para>",
        "<para>See <olink targetdoc='PS3.3' targetptr='x'/>.</para>",
        "<para>See <link linkend='x'>text</link>.</para>",
        "<para>See <ulink url='https://example.invalid/'><xref linkend='x'/></ulink>.</para>",
        "<note><para><olink targetdoc='PS3.3' targetptr='x'/></para></note>",
        "<example label='1-1'><title>T</title><para><link linkend='x'>t</link></para></example>",
        "<listitem><para><link linkend='x'>t</link></para></listitem>",
        "<table><thead><tr><th><para>K</para></th></tr></thead><tbody><tr><td>"
        "<para><link linkend='x'>t</link></para></td><td><para><xref linkend='x'/></para></td>"
        "</tr></tbody></table>",
    )
    figures = (
        f"<figure><title>T</title>{media}</figure>",
        f"<informalfigure>{media}</informalfigure>",
    )
    options = RenderOptions(figure_url=failing)
    for source in (*references, *figures):
        element = _first(source)
        with pytest.raises(LookupError) as caught:
            render_blocks([element], Broken(), options)
        assert caught.value is sentinel
        with pytest.raises(LookupError) as caught:
            render_block(element, Broken(), options)
        assert caught.value is sentinel
    for source in references:
        with pytest.raises(LookupError) as caught:
            render_inline(_first(source), Broken(), options)
        assert caught.value is sentinel


# --- options, dispatch tables and the public surface ------------------------------------------


def test_render_options_defaults_and_frozen() -> None:
    options = RenderOptions()
    assert (options.link_urls, options.escape, options.figure_url) == (True, True, None)
    with pytest.raises(dataclasses.FrozenInstanceError):
        options.escape = False  # type: ignore[misc]
    assert RenderOptions(escape=False).escape is False
    assert RenderOptions(figure_url=WITH_URL.figure_url).figure_url is WITH_URL.figure_url


def test_options_are_given_per_call() -> None:
    assert _block("<para>a*b</para>", None, RenderOptions(escape=False)) == "a*b"
    assert _block("<para>a*b</para>") == r"a\*b"
    assert (
        _inline("<link linkend='sect_1'>text</link>", RESOLVER, RenderOptions(link_urls=False))
        == "text"
    )


def test_dispatch_tables_are_frozen_sets_of_the_handled_names() -> None:
    assert isinstance(RENDER_INLINE_ELEMENTS, frozenset)
    assert isinstance(RENDER_BLOCK_ELEMENTS, frozenset)
    assert RENDER_INLINE_ELEMENTS == frozenset(INLINE_NAMES.split())
    assert RENDER_BLOCK_ELEMENTS == frozenset(BLOCK_NAMES.split()) | {
        "title",
        "varlistentry",
        "bibliodiv",
        "glossdef",
        "step",
        "substeps",
    }
    assert not RENDER_INLINE_ELEMENTS & RENDER_BLOCK_ELEMENTS
    assert set(VERBATIM) <= RENDER_BLOCK_ELEMENTS
    assert {"note", "tip", "important", "warning", "caution"} <= RENDER_BLOCK_ELEMENTS
    assert set(DROPPED) <= RENDER_BLOCK_ELEMENTS


def test_every_dispatched_name_renders_without_raising() -> None:
    for name in sorted(RENDER_INLINE_ELEMENTS | RENDER_BLOCK_ELEMENTS):
        element = _first(f"<{name}><para>Invented <emphasis>text</emphasis>.</para></{name}>")
        for result in (
            render_block(element, RESOLVER),
            _inline(f"<{name} xml:id='x'>word</{name}>", RESOLVER),
        ):
            assert isinstance(result, str)


def test_public_names() -> None:
    assert sorted(render.__all__) == [
        "RENDER_BLOCK_ELEMENTS",
        "RENDER_INLINE_ELEMENTS",
        "RenderOptions",
        "math_to_text",
        "render_block",
        "render_blocks",
        "render_cell",
        "render_inline",
        "render_table_markdown",
    ]
    assert all(hasattr(render, name) for name in render.__all__)
    assert render.RenderOptions is RenderOptions


def test_the_package_exports_both_dispatch_tables_and_one_block_set() -> None:
    """The renderer's dispatch tables and the block-level text set of ``xmlutil`` are
    different sets with different names."""
    package = dicom_docs_mcp.docbook
    assert package.RENDER_INLINE_ELEMENTS is RENDER_INLINE_ELEMENTS
    assert package.RENDER_BLOCK_ELEMENTS is RENDER_BLOCK_ELEMENTS
    assert "RENDER_BLOCK_ELEMENTS" in package.__all__
    assert "RENDER_INLINE_ELEMENTS" in package.__all__
    assert not hasattr(render, "INLINE_ELEMENTS")
    assert not hasattr(render, "BLOCK_ELEMENTS")
    assert package.BLOCK_ELEMENTS == xmlutil.BLOCK_ELEMENTS
    assert package.BLOCK_ELEMENTS is not RENDER_BLOCK_ELEMENTS
    assert {"para", "note", "td"} <= package.BLOCK_ELEMENTS
    assert {"anchor", "remark"} <= RENDER_BLOCK_ELEMENTS - package.BLOCK_ELEMENTS
    assert {"td", "tr"} <= package.BLOCK_ELEMENTS - RENDER_BLOCK_ELEMENTS
