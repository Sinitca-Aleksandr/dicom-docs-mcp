"""Unit tests of ``dicom_docs_mcp.docbook.links``: rendered references of plan §5.7.

Identifiers, labels and titles are invented, except the few captions and section titles
the plan itself quotes as examples of the ``xrefstyle`` rules.
"""

from __future__ import annotations

import dataclasses
from typing import Final

import pytest

from dicom_docs_mcp.docbook import links
from dicom_docs_mcp.docbook.links import (
    KIND_PREFIXES,
    LinkResolver,
    StaticLinkResolver,
    format_olink,
    format_xref,
    parse_xrefstyle,
)

Z: Final = "\u200b"
LQ: Final = "\u201c"
RQ: Final = "\u201d"
SECTION: Final = ("section", "C.7.6.2", "Sample Plane Module")
MACRO_TABLE: Final = ("table", "8.8-1", "Content Item Macro Attributes")
MODULE_TABLE: Final = ("table", "C.7-10", "Image Plane Module Attributes")
IOD: Final = ("section", "A.3", "Computed Tomography Image IOD")
FIGURE: Final = ("figure", "10-1", "An Invented Figure")
TARGETS: Final = {
    "sect_C.7.6.2": SECTION,
    "table_8.8-1": MACRO_TABLE,
    "sect_A.3": IOD,
    "figure_10-1": FIGURE,
    "sect_front": ("section", "", "Invented Foreword"),
    "para_empty": ("para", "", ""),
}
URL: Final = "https://example.invalid/a"

PARSE_CASES: Final = [
    (None, ("label",)),
    ("", ("label",)),
    ("   ", ("label",)),
    ("select:", ("label",)),
    ("select: label", ("label",)),
    ("select:label", ("label",)),
    (" \tselect:label\n ", ("label",)),
    ("select : label", ("label",)),
    ("select: label quotedtitle", ("label", "quotedtitle")),
    ("select:   labelnumber  ", ("labelnumber",)),
    ("select: labelnumber quotedtitle", ("labelnumber", "quotedtitle")),
    ("select: label, title", ("label", "title")),
    ("select: label,labelnumber", ("label", "labelnumber")),
    ("select: LABEL TITLE", ("label", "title")),
    ("select: label label", ("label",)),
    ("select: title", ("title",)),
    ("select: nopage", ("label",)),
    ("select: nopage title", ("title",)),
    ("select: label nopage", ("label",)),
    ("select: nopage label title", ("label", "title")),
    ("select: nopage docname title", ("title",)),
    ("select: pagecite", ("label",)),
    ("select: title pagecite", ("title",)),
    ("select: docname", ("label",)),
    ("select: docname nopage", ("label",)),
    ("docname label", ("label",)),
    ("select: docname label", ("label",)),
    ("select: docname label quotedtitle", ("label", "quotedtitle")),
    ("select: docname labelnum title", ("labelnumber", "title")),
    ("select: label name", ("label",)),
    ("template:%t", ("label",)),
    ("template: the section called %t", ("label",)),
    ("TEMPLATE: Section %n", ("label",)),
    ("labelnumber", ("labelnumber",)),
    ("labelnum", ("labelnumber",)),
    ("select: labelnum", ("labelnumber",)),
    ("label quotedtitle", ("label", "quotedtitle")),
    ("Select: Label QuotedTitle", ("label", "quotedtitle")),
]

SPELLINGS: Final = [
    ("label", ("label",), "Section C.7.6.2"),
    ("labelnumber", ("labelnumber",), "Section C.7.6.2"),
    ("title", ("title",), "Sample Plane Module"),
    ("label quotedtitle", ("label", "quotedtitle"), f"Section C.7.6.2 {LQ}Sample Plane Module{RQ}"),
    (
        "labelnumber quotedtitle",
        ("labelnumber", "quotedtitle"),
        f"C.7.6.2 {LQ}Sample Plane Module{RQ}",
    ),
    ("label title", ("label", "title"), "Section C.7.6.2 Sample Plane Module"),
    ("labelnumber title", ("labelnumber", "title"), "C.7.6.2 Sample Plane Module"),
    ("nopage", ("label",), "Section C.7.6.2"),
    ("Select: label", ("label",), "Section C.7.6.2"),
    ("select:label", ("label",), "Section C.7.6.2"),
    ("labelnum", ("labelnumber",), "Section C.7.6.2"),
    ("template:Section %n “%t” in PS3.3", ("label",), "Section C.7.6.2"),
    (None, ("label",), "Section C.7.6.2"),
]

XREF_CASES: Final = [
    ("select: label", "Section C.7.6.2"),
    ("select: labelnumber", "Section C.7.6.2"),
    ("select: nopage", "Section C.7.6.2"),
    ("select: label nopage", "Section C.7.6.2"),
    ("select: title", "Sample Plane Module"),
    ("select: label quotedtitle", f"Section C.7.6.2 {LQ}Sample Plane Module{RQ}"),
    ("select: labelnumber quotedtitle", f"C.7.6.2 {LQ}Sample Plane Module{RQ}"),
    ("select: label title", "Section C.7.6.2 Sample Plane Module"),
    ("select: labelnumber title", "C.7.6.2 Sample Plane Module"),
    ("select: title labelnumber", "Sample Plane Module C.7.6.2"),
    ("template:%t", "Section C.7.6.2"),
    (None, "Section C.7.6.2"),
    ("", "Section C.7.6.2"),
    ("select: label pagecite", "Section C.7.6.2"),
    ("select: bogus", "Section C.7.6.2"),
    ("select: label name", "Section C.7.6.2"),
    ("Select: label", "Section C.7.6.2"),
    ("select:label", "Section C.7.6.2"),
    ("label quotedtitle", f"Section C.7.6.2 {LQ}Sample Plane Module{RQ}"),
    ("labelnum", "Section C.7.6.2"),
    ("docname label", "Section C.7.6.2"),
    ("nopage", "Section C.7.6.2"),
]

KIND_CASES: Final = [
    (
        MACRO_TABLE,
        "select: label quotedtitle",
        f"Table 8.8-1 {LQ}Content Item Macro Attributes{RQ}",
    ),
    (
        MACRO_TABLE,
        "select: labelnumber quotedtitle",
        f"8.8-1 {LQ}Content Item Macro Attributes{RQ}",
    ),
    (MACRO_TABLE, "select: label title", "Table 8.8-1 Content Item Macro Attributes"),
    (MODULE_TABLE, "select: label title", "Table C.7-10 Image Plane Module Attributes"),
    (MODULE_TABLE, "select: labelnumber", "Table C.7-10"),
    (FIGURE, "select: labelnumber", "Figure 10-1"),
    (FIGURE, "select: label quotedtitle", f"Figure 10-1 {LQ}An Invented Figure{RQ}"),
    (("example", "4-2", "An Invented Example"), "select: label", "Example 4-2"),
    (("chapter", "7", "An Invented Chapter"), "select: label", "Chapter 7"),
    (("equation", "3-1", "An Invented Equation"), "select: labelnumber", "Equation 3-1"),
    (("para", "para_x", ""), "select: labelnumber", "para_x"),
    (("note", "n1", "An Invented Note"), "select: label", "n1"),
    (("biblioentry", "bib_1", "An Invented Reference"), "select: title", "An Invented Reference"),
    (("appendix", "Q", "An Invented Appendix"), "select: label", "Q"),
    (MACRO_TABLE, "labelnumber title", "8.8-1 Content Item Macro Attributes"),
    (MACRO_TABLE, "select: labelnum title", "8.8-1 Content Item Macro Attributes"),
    (MACRO_TABLE, "select: labelnum quotedtitle", f"8.8-1 {LQ}Content Item Macro Attributes{RQ}"),
]

OLINK_CASES: Final = [
    ("select: labelnumber", "PS3.3 Section A.3"),
    ("select: title", "PS3.3 A.3 Computed Tomography Image IOD"),
    ("select: label", "PS3.3 Section A.3"),
    (None, "PS3.3 Section A.3"),
    ("select: nopage", "PS3.3 Section A.3"),
    ("select: labelnumber quotedtitle", f"PS3.3 A.3 {LQ}Computed Tomography Image IOD{RQ}"),
    ("select: label quotedtitle", f"PS3.3 Section A.3 {LQ}Computed Tomography Image IOD{RQ}"),
    ("template:%t", "PS3.3 Section A.3"),
    ("template:Section %n “%t” in PS3.4", "PS3.3 Section A.3"),
    ("docname label quotedtitle", f"PS3.3 Section A.3 {LQ}Computed Tomography Image IOD{RQ}"),
    ("docname label", "PS3.3 Section A.3"),
    ("select: docname label", "PS3.3 Section A.3"),
    ("select: docname labelnumber", "PS3.3 Section A.3"),
    ("select: docname label title", "PS3.3 Section A.3 Computed Tomography Image IOD"),
    ("select: docname labelnum title", "PS3.3 A.3 Computed Tomography Image IOD"),
    ("select: docname labelnumber quotedtitle", f"PS3.3 A.3 {LQ}Computed Tomography Image IOD{RQ}"),
]

FALLBACKS: Final = [
    ("note", "note"),
    ("biblioentry", "bibliography entry"),
    ("glossentry", "glossary entry"),
    ("book", "reference"),
    ("chapter", "reference"),
    ("section", "reference"),
    ("table", "reference"),
    ("figure", "reference"),
    ("para", "reference"),
    ("other", "reference"),
    ("", "reference"),
]

FALLBACK_STYLES: Final = (
    None,
    "",
    "label",
    "select: label",
    "select: labelnumber",
    "select: title",
    "select: label quotedtitle",
    "select: labelnumber title",
    "nopage",
    "docname label",
    "template:Note 3",
)

WORD_TARGETS: Final = {
    "note_1": ("note", "", ""),
    "bib_1": ("biblioentry", "", ""),
    "glossentry_1": ("glossentry", "", ""),
    "para_1": ("para", "", ""),
}


@pytest.mark.parametrize(("style", "expected"), PARSE_CASES)
def test_parse_xrefstyle(style: str | None, expected: tuple[str, ...]) -> None:
    assert parse_xrefstyle(style) == expected


@pytest.mark.parametrize(
    ("style", "parts", "expected"),
    SPELLINGS,
    ids=[str(index) for index in range(len(SPELLINGS))],
)
def test_real_xrefstyle_spellings(style: str | None, parts: tuple[str, ...], expected: str) -> None:
    """Every spelling named in the QA brief of It4 parses and formats as specified."""
    assert parse_xrefstyle(style) == parts
    assert format_xref(*SECTION, style) == expected
    assert StaticLinkResolver(TARGETS).resolve_xref("sect_C.7.6.2", style) == expected


def test_parse_xrefstyle_returns_only_known_parts() -> None:
    known = {"label", "labelnumber", "title", "quotedtitle"}
    for style in (
        None,
        "",
        "select: label",
        "select: nopage pagecite label",
        "template:%n",
        "select: bogus",
        "select: %t",
        "SELECT: QuotedTitle",
        "select: docname nopage labelnum",
        "docname",
        "select: labelnum name pagecite",
    ):
        parts = parse_xrefstyle(style)
        assert isinstance(parts, tuple)
        assert parts
        assert set(parts) <= known


@pytest.mark.parametrize(("style", "expected"), XREF_CASES)
def test_format_xref_styles(style: str | None, expected: str) -> None:
    assert format_xref(*SECTION, style) == expected


@pytest.mark.parametrize(
    ("target", "style", "expected"),
    KIND_CASES,
    ids=[str(index) for index in range(len(KIND_CASES))],
)
def test_format_xref_kinds(target: tuple[str, str, str], style: str | None, expected: str) -> None:
    assert format_xref(*target, style) == expected


def test_labelnumber_is_prefixed_alone_and_bare_next_to_other_parts() -> None:
    kind, label, title = MACRO_TABLE
    assert format_xref(kind, label, title, "select: labelnumber") == "Table 8.8-1"
    assert format_xref(kind, label, title, "select: labelnumber title") == f"8.8-1 {title}"
    assert format_xref(kind, label, title, "select: label") == "Table 8.8-1"
    assert format_xref(kind, label, title, "select: label title") == f"Table 8.8-1 {title}"


@pytest.mark.parametrize("style", ["select: label", "select: labelnumber", "select: nopage", None])
def test_an_empty_label_falls_back_to_the_title(style: str | None) -> None:
    assert format_xref("section", "", "Invented Foreword", style) == "Invented Foreword"
    assert format_xref("section", "  ", "Invented Foreword", "select: label title") == (
        "Invented Foreword"
    )


@pytest.mark.parametrize(
    "style",
    ["select: label", "select: labelnumber", "select: title", "select: label quotedtitle", None],
)
def test_nothing_is_known_about_the_target(style: str | None) -> None:
    assert format_xref("para", "", "", style) == "reference"
    assert format_xref("section", "", "", style) == "reference"


def test_a_target_without_label_and_title_is_named_by_its_kind() -> None:
    for style in FALLBACK_STYLES:
        for kind, word in FALLBACKS:
            assert format_xref(kind, "", "", style) == word
            assert format_xref(kind, " \u200b ", " \t ", style) == word


def test_the_kind_word_is_used_only_when_nothing_else_is_known() -> None:
    assert format_xref("note", "3", "", "select: title") == "3"
    assert format_xref("note", "3", "", "select: labelnumber title") == "3"
    assert format_xref("glossentry", "", "Invented Term", "select: labelnumber") == (
        "Invented Term"
    )
    assert format_xref("biblioentry", "", "Invented Reference", "select: label quotedtitle") == (
        "Invented Reference"
    )
    assert format_xref("section", "", "Invented Foreword", "select: labelnumber quotedtitle") == (
        f"{LQ}Invented Foreword{RQ}"
    )


def test_an_olink_to_a_target_without_label_and_title() -> None:
    assert format_olink("PS3.3", "biblioentry", "", "", "select: docname label quotedtitle") == (
        "PS3.3 bibliography entry"
    )
    assert format_olink("PS3.3", "note", "", "", "select: title") == "PS3.3 note"
    assert format_olink("", "glossentry", "", "", None) == "glossary entry"


def test_an_empty_title_never_leaves_a_dangling_quote_or_prefix() -> None:
    assert format_xref("section", "C.1", "", "select: title") == "Section C.1"
    assert format_xref("section", "C.1", "", "select: label quotedtitle") == "Section C.1"
    assert format_xref("section", "C.1", "", "select: labelnumber quotedtitle") == "C.1"


def test_label_and_title_are_normalized() -> None:
    result = format_xref("section", f" C.7.6.2{Z} ", "  Spaced   Title ", "select: label title")
    assert result == "Section C.7.6.2 Spaced Title"
    assert format_xref("section", "C.7.6.2", "a\u00a0b", "select: title") == "a b"


@pytest.mark.parametrize(("style", "expected"), OLINK_CASES)
def test_format_olink_prefixes_the_part(style: str | None, expected: str) -> None:
    assert format_olink("PS3.3", *IOD, style) == expected


def test_format_olink_without_a_label() -> None:
    assert format_olink("PS3.3", "section", "", "Invented Notice", "select: title") == (
        "PS3.3 Invented Notice"
    )
    assert format_olink("PS3.3", "section", "", "", "select: title") == "PS3.3 reference"


def test_format_olink_normalizes_the_part() -> None:
    assert format_olink(f" PS3.3{Z} ", *IOD, "select: labelnumber") == "PS3.3 Section A.3"
    assert format_olink("", *IOD, "select: labelnumber") == "Section A.3"


def test_kind_prefixes() -> None:
    assert KIND_PREFIXES == {
        "chapter": "Chapter",
        "equation": "Equation",
        "example": "Example",
        "figure": "Figure",
        "section": "Section",
        "table": "Table",
    }
    assert all(KIND_PREFIXES.get(kind, "") == "" for kind in ("para", "note", "book", "x"))


def test_kind_prefixes_is_read_only() -> None:
    with pytest.raises(TypeError):
        KIND_PREFIXES["para"] = "Paragraph"  # type: ignore[index]


def test_static_resolver_formats_xrefs() -> None:
    resolver = StaticLinkResolver(TARGETS)
    assert resolver.resolve_xref("sect_C.7.6.2", "select: labelnumber") == "Section C.7.6.2"
    assert resolver.resolve_xref("table_8.8-1", "select: label quotedtitle") == (
        f"Table 8.8-1 {LQ}Content Item Macro Attributes{RQ}"
    )
    assert resolver.resolve_xref("figure_10-1", None) == "Figure 10-1"
    assert resolver.resolve_xref("sect_front", "select: label") == "Invented Foreword"
    assert resolver.resolve_xref("para_empty", "select: title") == "reference"


@pytest.mark.parametrize(
    ("linkend", "style", "expected"),
    [
        ("note_1", None, "note"),
        ("note_1", "select: title", "note"),
        ("bib_1", "select: label quotedtitle", "bibliography entry"),
        ("bib_1", "nopage", "bibliography entry"),
        ("glossentry_1", "select: labelnumber title", "glossary entry"),
        ("para_1", "template:Note 3", "reference"),
    ],
)
def test_static_resolver_resolves_targets_without_label_and_title(
    linkend: str, style: str | None, expected: str
) -> None:
    """A target that is only known by its kind is resolved, so it never renders as ``[ref …]``."""
    resolver = StaticLinkResolver(WORD_TARGETS)
    assert resolver.resolve_xref(linkend, style) == expected
    assert resolver.resolve_olink("PS3.3", linkend, style) == f"PS3.3 {expected}"
    assert StaticLinkResolver({}).resolve_xref(linkend, style) is None


def test_static_resolver_formats_olinks_by_targetptr() -> None:
    resolver = StaticLinkResolver(TARGETS)
    assert resolver.resolve_olink("PS3.3", "sect_A.3", "select: title") == (
        "PS3.3 A.3 Computed Tomography Image IOD"
    )
    assert resolver.resolve_olink("PS3.3", "sect_A.3", "select: labelnumber") == (
        "PS3.3 Section A.3"
    )
    assert resolver.resolve_olink("PS3.3", "sect_A.3", None) == "PS3.3 Section A.3"
    assert resolver.resolve_olink("PS3.99", "sect_A.3", None) == "PS3.99 Section A.3"


def test_static_resolver_returns_none_for_unknown_targets() -> None:
    resolver = StaticLinkResolver(TARGETS, {"sect_C.7.6.2": URL})
    assert resolver.resolve_xref("sect_missing", "select: label") is None
    assert resolver.resolve_olink("PS3.3", "sect_missing", "select: title") is None
    assert resolver.resolve_xref("", None) is None
    assert resolver.resolve_olink("", "", None) is None


def test_static_resolver_links() -> None:
    with_links = StaticLinkResolver(TARGETS, {"sect_C.7.6.2": URL, "para_empty": "u"})
    assert with_links.resolve_link("sect_C.7.6.2") == URL
    assert with_links.resolve_link("sect_A.3") is None
    without_links = StaticLinkResolver(TARGETS)
    assert without_links.links is None
    assert without_links.resolve_link("sect_C.7.6.2") is None
    assert StaticLinkResolver(TARGETS, {}).resolve_link("sect_C.7.6.2") is None


def test_static_resolver_is_a_frozen_value_and_satisfies_the_protocol() -> None:
    resolver = StaticLinkResolver(TARGETS)
    assert isinstance(resolver, LinkResolver)
    with pytest.raises(dataclasses.FrozenInstanceError):
        resolver.targets = {}  # type: ignore[misc]


def test_any_object_with_the_three_methods_is_a_link_resolver() -> None:
    class Minimal:
        def resolve_xref(self, linkend: str, xrefstyle: str | None) -> str | None:
            return None

        def resolve_olink(
            self, targetdoc: str, targetptr: str, xrefstyle: str | None
        ) -> str | None:
            return None

        def resolve_link(self, linkend: str) -> str | None:
            return None

    assert isinstance(Minimal(), LinkResolver)
    assert not isinstance(object(), LinkResolver)


def test_public_names() -> None:
    assert sorted(links.__all__) == [
        "KIND_PREFIXES",
        "LinkResolver",
        "StaticLinkResolver",
        "format_olink",
        "format_xref",
        "parse_xrefstyle",
    ]
    assert all(hasattr(links, name) for name in links.__all__)
