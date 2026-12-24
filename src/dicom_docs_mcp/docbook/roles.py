"""Roles of sections and tables and the header of a part (plan §5.7; iteration It5).

Pure functions over the values of the reader and the table normalizer: no I/O, no logging.
:func:`parse_subtitle` and :func:`parse_part_header` read the edition and the title of a part
from ``<title>`` and ``<subtitle>``; :func:`classify_table` gives a table one of the roles of
It5 (``registry``, ``attribute``, ``generic``); :func:`first_header_row` gives the header cells
that decision reads; :func:`is_retired_row` tells a retired row of a
data element registry; :func:`table_pointer` builds the line that replaces a table with
structured rows in the prose of a section; :func:`is_front_matter` and :func:`embed_prose_of`
decide whether the prose of a section is stored only or also embedded.

Nothing here raises on unexpected input: an unparsable header gives empty strings and a
``problem`` message, and any table gets a role.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Final, Literal

import lxml.etree as etree

from dicom_docs_mcp.constants import PART_BY_ID
from dicom_docs_mcp.docbook.reader import SectionContent
from dicom_docs_mcp.docbook.records import TABLE_POINTER
from dicom_docs_mcp.docbook.tables import Cell, Table
from dicom_docs_mcp.docbook.xmlutil import is_docbook, normalize_attribute, normalize_text
from dicom_docs_mcp.domain.parts import is_part_id, parse_part

__all__ = [
    "REGISTRY_NAMES",
    "TABLE_ROLES",
    "PartHeader",
    "TableRole",
    "breadcrumb_of",
    "classify_table",
    "embed_prose_of",
    "first_header_row",
    "is_front_matter",
    "is_retired_row",
    "parse_part_header",
    "parse_subtitle",
    "registry_name",
    "table_pointer",
]

TableRole = Literal["registry", "attribute", "generic"]
"""Role of a table in It5: rows of a data element registry, attribute-style rows, anything else."""

TABLE_ROLES: Final[tuple[TableRole, ...]] = ("registry", "attribute", "generic")
"""Every value of :data:`TableRole`, in the order in which :func:`classify_table` tests them."""

REGISTRY_NAMES: Final[Mapping[int, str]] = MappingProxyType(
    {6: "data", 7: "file_meta", 8: "directory", 9: "rtp_payload"}
)
"""``registry`` value of a data element by the label of its chapter in PS3.06."""

REGISTRY_PART: Final = "PS3.06"
"""The only part whose registry tables give data elements."""

_REGISTRY_HEADER: Final[tuple[str, ...]] = ("tag", "name", "keyword", "vr", "vm")
"""Header cells of a registry table, lower-cased; the sixth column is the retirement flag."""

_REGISTRY_BY_LABEL: Final[Mapping[str, str]] = MappingProxyType(
    {str(chapter): name for chapter, name in REGISTRY_NAMES.items()}
)
"""Chapter label → ``registry`` value."""

_RET_COLUMN: Final = 5
"""Position of the retirement flag in a registry row, counted from the tag column."""

_TAG_HEADERS: Final[frozenset[str]] = frozenset(
    {"tag", "dicom tag", "attribute tag", "data element tag"}
)
"""Header cells (lower-cased) that mark an attribute-style table."""

_TAG_CELL: Final = re.compile(r"\((?:0[xX])?[0-9A-Fa-f]{4}\s*,\s*(?:0[xX])?[0-9A-Fa-f]{4}\)")
"""A parenthesized ``(gggg,eeee)`` inside a cell."""

_MIN_TAG_SHARE: Final = (3, 10)
"""Share of the body rows that must carry a tag in one column: 3 of every 10, inclusive."""

_DASHES: Final = "\u2010\u2013\u2014-"
"""Dashes accepted between the edition and the title: the hyphen and the typographic dashes."""

_SUBTITLE: Final = re.compile(
    r"DICOM\s+PS3(?:\.\d{1,2})?\s+(?P<edition>\d{4}[a-z]{0,2})\s*["
    + _DASHES
    + r"]\s*(?P<title>\S.*?)\s*",
    re.IGNORECASE,
)
"""``DICOM PS3.6 2026e - Data Dictionary``: part, edition, dash, title."""

_TITLE: Final = re.compile(r"DICOM\s+PS3\s+(?P<edition>\d{4}[a-z]{0,2})\s*", re.IGNORECASE)
"""``DICOM PS3 2026e``: the title of the release notes."""

_RET: Final = re.compile(r"RET\b")
"""Retirement flag of a registry row: ``RET``, or ``RET`` and the year of retirement."""

NUMBERED_FORM: Final = "'DICOM PS3.<number> <edition> - <title>'"
"""Header form of a numbered part (the subtitle)."""

NOTES_FORM: Final = "'DICOM PS3 <edition>'"
"""Header form of the release notes (the title; the subtitle names the part)."""


@dataclass(frozen=True, slots=True)
class PartHeader:
    """Edition and title of a part as read from its header."""

    edition: str
    """Edition such as ``2026e``; ``""`` when the header could not be parsed."""

    title: str
    """Part title such as ``Data Dictionary``; ``""`` when unknown."""

    number: str
    """Two-digit part number such as ``06``; ``""`` for the release notes and for ids that are
    no part."""

    problem: str
    """Why the header could not be read; ``""`` when it could."""


# --- part header --------------------------------------------------------------------------------


def parse_subtitle(subtitle: str) -> tuple[str, str]:
    """Return ``(edition, title)`` of the subtitle of a part.

    ``"DICOM PS3.6 2026e - Data Dictionary"`` gives ``("2026e", "Data Dictionary")``. The spacing
    is free, the part number has one or two digits or is absent, the dash may be a hyphen or a
    typographic dash and the edition is lower-cased. A subtitle that does not match gives
    ``("", "")``; nothing is raised.
    """
    match = _SUBTITLE.fullmatch(normalize_text(subtitle))
    if match is None:
        return "", ""
    return match.group("edition").lower(), match.group("title").strip()


def _part_number(part: str) -> str:
    """Return the two-digit number of ``part`` when it is a known numbered part, else ``""``."""
    if not is_part_id(part):
        return ""
    number = PART_BY_ID[parse_part(part)].number
    return "" if number is None else f"{number:02d}"


def _notes_edition(title: str) -> str:
    """Return the edition of a release-notes title such as ``DICOM PS3 2026e``, else ``""``."""
    match = _TITLE.fullmatch(title)
    return "" if match is None else match.group("edition").lower()


def parse_part_header(title: str, subtitle: str, part: str) -> PartHeader:
    """Return the :class:`PartHeader` of a part; never raises.

    A numbered part names its edition and its title in the subtitle (``DICOM PS3.6 2026e - Data
    Dictionary``). The release notes name the edition in the title (``DICOM PS3 2026e``) and the
    part in the subtitle (``Release Notes``); that form is accepted for any part. A header of
    neither form gives empty strings and a ``problem`` message that names the two forms and never
    quotes the header. ``number`` is ``""`` for the release notes and for ids that are no part.
    """
    number = _part_number(part)
    text = normalize_text(title)
    notes = normalize_text(subtitle)
    edition, name = parse_subtitle(notes)
    if not edition:
        edition, name = _notes_edition(text), notes
    if edition and name:
        return PartHeader(edition, name, number, "")
    if not notes:
        problem = "the book has no subtitle"
    elif not text:
        problem = "the book has no title"
    else:
        problem = "neither the book title nor the book subtitle has the form of a part header"
    forms = f"expected {NUMBERED_FORM} in the subtitle, or {NOTES_FORM} in the title"
    return PartHeader(
        "",
        "",
        number,
        f"{problem}: edition and title are unknown ({forms} and the part title in the subtitle)",
    )


# --- registry rows ------------------------------------------------------------------------------


def registry_name(chapter_label: str) -> str:
    """Return the ``registry`` value of a PS3.06 chapter label (``6`` → ``data``), else ``""``."""
    return _REGISTRY_BY_LABEL.get(normalize_text(chapter_label), "")


def _is_italic_emphasis(node: etree._Element) -> bool:
    """Return True for a DocBook ``emphasis`` that is italic.

    ``emphasis`` is italic by default, and the renderer prints it in italics when it has no
    ``role``, so a missing or blank ``role`` counts; a given ``role`` must name the token
    ``italic``.
    """
    if not is_docbook(node, "emphasis"):
        return False
    role = normalize_attribute(node.get("role") or "")
    return not role or "italic" in role.lower().split()


def _inside_italic(node: etree._Element) -> bool:
    """Return True when ``node`` or one of its ancestors is an italic emphasis."""
    current: etree._Element | None = node
    while current is not None:
        if _is_italic_emphasis(current):
            return True
        current = current.getparent()
    return False


def _is_italic_cell(cell: Cell) -> bool:
    """Return True when every non-blank character of ``cell`` lies inside an italic emphasis.

    An empty cell is italic as well, so that a row of italic cells with an empty VR or retirement
    column still counts as italic. Text that sits directly in the cell (not in a block) is never
    italic.
    """
    if not cell.blocks:
        return not cell.text.strip()
    for block in cell.blocks:
        for node in block.element.iter():
            if node.text and node.text.strip() and not _inside_italic(node):
                return False
            has_tail = any(child.tail and child.tail.strip() for child in node)
            if has_tail and not _inside_italic(node):
                return False
    return True


def is_retired_row(row: Sequence[Cell], tag_index: int = 0) -> bool:
    """Return True when a row of a registry table describes a retired data element.

    The row is retired when the cell ``_RET_COLUMN`` positions behind the tag column starts with
    ``RET`` (``RET``, ``RET (2004)``), or when the whole row is italic: the text of every
    non-empty cell lies inside an ``emphasis`` that is italic (``<emphasis role="italic">``, or
    an ``emphasis`` without a ``role``). Cells carried into the row by a ``rowspan`` are left
    out, and a row without any text is not retired.
    """
    flag = tag_index + _RET_COLUMN
    if flag < len(row) and _RET.match(row[flag].text.strip().upper()):
        return True
    own = [cell for cell in row if not cell.is_covered and cell.text.strip()]
    return bool(own) and all(_is_italic_cell(cell) for cell in own)


# --- tables -------------------------------------------------------------------------------------


def first_header_row(table: Table) -> tuple[str, ...]:
    """Return the texts of the first header row of ``table``, one per grid column.

    Further header rows stay in ``table.rows`` together with the body; ``()`` when the table
    has no header.
    """
    return tuple(cell.text for cell in table.header[0]) if table.header else ()


def _tag_share_reached(table: Table) -> bool:
    """Return True when at least 30 % of the body rows carry a parenthesized tag in one column."""
    header = table.header or ()
    own = {id(row) for row in header}
    body = [row for row in table.rows if id(row) not in own]
    if not body:
        return False
    hits = [0] * table.n_cols
    for row in body:
        for index, cell in enumerate(row):
            if cell.text and _TAG_CELL.search(cell.text) is not None:
                hits[index] += 1
    return any(hit * _MIN_TAG_SHARE[1] >= len(body) * _MIN_TAG_SHARE[0] for hit in hits)


def classify_table(table: Table, chapter_label: str, part: str) -> TableRole:
    """Return the role of ``table``; the first matching rule wins.

    ``registry``: in PS3.06, a table whose chapter label is 6, 7, 8 or 9 and whose first five
    header cells are Tag / Name / Keyword / VR / VM. ``attribute``: a header cell equal to Tag,
    DICOM Tag, Attribute Tag or Data Element Tag, or at least 30 % of the body rows carrying a
    parenthesized ``(gggg,eeee)`` in one column. ``generic``: everything else, CALS fallbacks
    included. ``chapter_label`` is the label of the chapter (the top-level section) around the
    table; ``part`` is the canonical part id.
    """
    if table.has_cals:
        return "generic"
    header = tuple(normalize_text(text).lower() for text in first_header_row(table))
    if header[:5] == _REGISTRY_HEADER and part == REGISTRY_PART and registry_name(chapter_label):
        return "registry"
    if any(cell in _TAG_HEADERS for cell in header) or _tag_share_reached(table):
        return "attribute"
    return "generic"


def table_pointer(label: str, caption: str) -> str:
    """Return the line that stands in for a table with structured rows in the prose of a section.

    The line is ``[Table <label> — <caption>: structured table, see lookup tools]``; a missing
    label or caption is left out, without both it is ``[structured table, see lookup tools]``.
    """
    head = ""
    if label:
        head = f"Table {normalize_text(label)}"
        if caption:
            head += f" — {normalize_text(caption)}"
    elif caption:
        head = normalize_text(caption)
    return f"[{head}: {TABLE_POINTER}]" if head else f"[{TABLE_POINTER}]"


# --- sections -----------------------------------------------------------------------------------


def is_front_matter(
    section: SectionContent, seen_labelled_chapter: bool = False, *, release_notes: bool = False
) -> bool:
    """Return True for an unlabelled top-level chapter before the first labelled chapter.

    Front matter is a property of that chapter and of everything inside it: the top-level
    ancestor of ``section`` decides, however deep ``section`` lies. Sections are delivered
    children first and top-level nodes in document order, so the caller passes in
    ``seen_labelled_chapter`` whether a labelled chapter was completed before ``section``. The
    release notes have no labelled chapter at all and are never front matter.
    """
    if release_notes:
        return False
    top = section.parents[0] if section.parents else section.info
    return top.kind == "chapter" and not top.label and not seen_labelled_chapter


def embed_prose_of(
    section: SectionContent, seen_labelled_chapter: bool = False, *, release_notes: bool = False
) -> bool:
    """Return whether the prose of ``section`` is embedded.

    False for front matter (the chapter and every section inside it) and for a ``bibliography``
    container (both are stored only); True for everything else, the ``glossary`` and the
    release notes included.
    """
    if section.info.kind == "bibliography":
        return False
    return not is_front_matter(section, seen_labelled_chapter, release_notes=release_notes)


_DISPLAY_PART: Final = re.compile(r"PS3\.0(\d)")
"""A one-digit part number in a canonical id: ``PS3.03`` is written ``PS3.3`` by the standard."""


def breadcrumb_of(part: str, label: str, title: str, ancestor_labels: Sequence[str] = ()) -> str:
    """Return the breadcrumb of a section: part, ancestor labels and own label and title.

    The parts are joined by ``" › "`` and empty labels are left out, so a section labelled
    ``C.7.6.2`` titled ``Image Plane Module`` below ``C.7`` and ``C.7.6`` of ``PS3.03`` gives
    ``PS3.3 › C.7 › C.7.6 › C.7.6.2 Image Plane Module``. The own part is ``"<label> <title>"``,
    ``"<label>"`` or ``"<title>"``. The part stands in the notation of the standard (``PS3.3``),
    every other id as given.
    """
    crumbs = [_DISPLAY_PART.sub(r"PS3.\1", part)]
    crumbs.extend(normalize_text(ancestor) for ancestor in ancestor_labels)
    crumbs.append(" ".join(text for text in (normalize_text(label), normalize_text(title)) if text))
    return " › ".join(crumb for crumb in crumbs if crumb)
