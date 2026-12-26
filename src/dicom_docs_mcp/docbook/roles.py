"""Roles of sections and tables and the header of a part (plan §5.7; iterations It5 and It6).

Pure functions over the values of the reader and the table normalizer: no I/O, no logging.
:func:`parse_subtitle` and :func:`parse_part_header` read the edition and the title of a part
from ``<title>`` and ``<subtitle>``; :func:`classify_table` gives a table one of the roles
(``registry``, ``iod_modules``, ``sop_class``, ``uid``, ``codes``, ``attribute``, ``generic``);
:func:`first_header_row` gives the header cells that decision reads; :func:`is_retired_row`
tells a retired row of a data element registry; :func:`is_placeholder_tag` tells a registry row
whose tag holds placeholder characters; :func:`table_owner` and :func:`section_role_of` read
the module, macro, IOD, SOP class group or context group of a section from its tables;
:func:`tag_column` and :func:`uid_column` find the column the rows are read from; :func:`cid_of`
names a context group; :func:`table_pointer` builds the line that replaces a table with
structured rows in the prose of a section; :func:`is_front_matter` and :func:`embed_prose_of`
decide whether the prose of a section is stored only or also embedded.

Nothing here raises on unexpected input: an unparsable header gives empty strings and a
``problem`` message, and any table gets a role.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping, Sequence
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
    "cid_of",
    "classify_table",
    "embed_prose_of",
    "first_header_row",
    "is_front_matter",
    "is_placeholder_tag",
    "is_retired_row",
    "parse_part_header",
    "parse_subtitle",
    "registry_name",
    "section_role_of",
    "table_owner",
    "table_pointer",
    "tag_column",
    "uid_column",
]

TableRole = Literal["registry", "iod_modules", "sop_class", "uid", "codes", "attribute", "generic"]
"""Role of a table: rows of a data element registry, IOD modules, SOP classes, UIDs, context
group codes, attribute-style rows, anything else."""

TABLE_ROLES: Final[tuple[TableRole, ...]] = (
    "registry",
    "iod_modules",
    "sop_class",
    "uid",
    "codes",
    "attribute",
    "generic",
)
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

_IOD_MODULES_SUFFIX: Final = " IOD Modules"
"""Ending of the caption of an IOD modules table; the IOD name is the caption without it."""

_IOD_HEADERS: Final[frozenset[str]] = frozenset({"ie", "module", "reference", "usage"})
"""Header cells (lower-cased) that an IOD modules table must carry; further columns are ignored."""

_SOP_CLASS_HEADERS: Final[frozenset[str]] = frozenset({"sop class name", "sop class uid"})
"""Header cells (lower-cased) that a SOP Class table must carry."""

_UID_VALUE_HEADER: Final = "uid value"
"""Header cell (lower-cased) that names the UID column of a UID table."""

_UID_DOTTED: Final = re.compile(r"\d+(?:\.\d+){2,}")
"""A dotted numeric value with at least two dots (three or more components): the shape of a UID;
a bare number, such as a code value, or a one-dot node number, such as ``3.1``, is not one."""

_UID_HEADER_REJECT: Final[frozenset[str]] = frozenset(
    {"node", "nest", "nesting", "nesting level", "item", "level", "index", "id", "ord", "order"}
)
"""Header cells that name a node, a position or an order: a column under one of them is no UID
column, even when every one of its cells has the shape of a UID."""

_NODE_WORD: Final[re.Pattern[str]] = re.compile(r"\bnode\b")
"""The word ``node`` inside a header cell, as in ``Node Number`` or ``Template Node``."""

_CODE_VALUE_HEADER: Final = "code value"
"""Header cell (lower-cased) that a context group code table must carry."""

_CID_SECTION: Final = re.compile(r"sect_CID_(\d+)")
"""The id of a context group section: ``sect_CID_<n>``."""

_PLACEHOLDER_TAG: Final = re.compile(r"\(\s*[0-9A-Fa-fxX]{4}\s*,\s*[0-9A-Fa-fxX]{4}\s*\)")
"""A registry tag cell whose two groups hold four hex-or-placeholder characters each."""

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


def is_placeholder_tag(text: str) -> bool:
    """Return True for a registry tag cell that holds placeholder characters.

    The repeating groups of the registry print one row for a whole range of tags, e.g.
    ``(50xx,xxxx)``: every group holds four characters that are hex digits or ``x`` / ``X``, and
    at least one character is a placeholder. A real tag such as ``(0010,0010)`` and any other
    text are not placeholders.
    """
    stripped = normalize_text(text)
    if _PLACEHOLDER_TAG.fullmatch(stripped) is None:
        return False
    return "x" in stripped.lower()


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


def classify_table(table: Table, chapter_label: str, part: str, section_id: str = "") -> TableRole:
    """Return the role of ``table``; the first matching rule wins.

    ``registry``: in PS3.06, a table whose chapter label is 6, 7, 8 or 9 and whose first five
    header cells are Tag / Name / Keyword / VR / VM. ``iod_modules``: a caption that ends with
    ``" IOD Modules"`` and a header with the cells IE, Module, Reference and Usage (further
    columns are ignored). ``sop_class``: a header with the cells ``"SOP Class Name"`` and
    ``"SOP Class UID"``. ``uid``: a header cell ``"UID Value"``, or — for a table that is no
    attribute-style table, no ``iod_modules``, ``sop_class`` or ``codes`` table — a column where
    every non-empty body cell is a dotted numeric UID (at least two dots) and whose header names
    no node or order. ``codes``: in a
    ``sect_CID_<n>`` section, a header with a ``"Code Value"`` cell, checked before the UID
    fallback so that code values are not read as UIDs.
    ``attribute``: a header cell equal to Tag, DICOM Tag, Attribute Tag or Data Element
    Tag, or at least 30 % of the body rows carrying a parenthesized ``(gggg,eeee)`` in one
    column. ``generic``: everything else, CALS fallbacks included. ``chapter_label`` is the
    label of the chapter (the top-level section) around the table; ``part`` is the canonical
    part id; ``section_id`` is the id of the section that holds the table.
    """
    if table.has_cals:
        return "generic"
    header = tuple(normalize_text(text).lower() for text in first_header_row(table))
    if header[:5] == _REGISTRY_HEADER and part == REGISTRY_PART and registry_name(chapter_label):
        return "registry"
    caption = normalize_text(table.caption)
    if caption.endswith(_IOD_MODULES_SUFFIX) and _IOD_HEADERS <= set(header):
        return "iod_modules"
    if _SOP_CLASS_HEADERS <= set(header):
        return "sop_class"
    if _UID_VALUE_HEADER in header:
        return "uid"
    if cid_of(section_id) and _CODE_VALUE_HEADER in header:
        return "codes"
    attribute_like = any(cell in _TAG_HEADERS for cell in header) or _tag_share_reached(table)
    if not attribute_like and _uid_column_complete(table) is not None:
        return "uid"
    if attribute_like:
        return "attribute"
    return "generic"


def _is_dotted_uid(text: str) -> bool:
    """Return True for a dotted numeric value such as ``1.2.840.10008.1.1``."""
    return _UID_DOTTED.fullmatch(text) is not None


def _uid_header_rejected(text: str) -> bool:
    """Return True when a header cell names a node or an order instead of a UID."""
    cell = normalize_text(text).lower()
    return cell in _UID_HEADER_REJECT or _NODE_WORD.search(cell) is not None


def _uid_column_complete(table: Table) -> int | None:
    """Return the first column whose non-empty body cells are all UIDs, else ``None``.

    A column qualifies only when every non-empty body cell is a dotted numeric value with at
    least two dots (three or more components) and its header cell names no node or order
    (:func:`_uid_header_rejected`); empty and covered cells are ignored. This keeps the node
    numbers of the TID and CID tables of PS3.17 out of the ``uid`` role while genuine UIDs stay.
    """
    header_rows = {id(row) for row in table.header or ()}
    headers = first_header_row(table)
    for index in range(table.n_cols):
        filled = hits = 0
        for row in table.rows:
            if id(row) in header_rows:
                continue
            cell = row[index]
            if cell.is_covered or not cell.text.strip():
                continue
            filled += 1
            if _is_dotted_uid(cell.text.strip()):
                hits += 1
        if filled and hits == filled:
            if index < len(headers) and _uid_header_rejected(headers[index]):
                continue
            return index
    return None


def _best_column(
    table: Table, matches: Callable[[str], bool], minimum: tuple[int, int] | None
) -> int | None:
    """Return the column index with the most matching non-empty body cells, else ``None``.

    A covered cell is left out. ``minimum`` is a ``(numerator, denominator)`` share that a
    candidate column must reach; without a candidate that reaches it, the column with the most
    matches wins regardless. Ties go to the lowest column index.
    """
    header = {id(row) for row in table.header or ()}
    hits = [0] * table.n_cols
    filled = [0] * table.n_cols
    for row in table.rows:
        if id(row) in header:
            continue
        for index, cell in enumerate(row):
            if cell.is_covered or not cell.text.strip():
                continue
            filled[index] += 1
            if matches(cell.text.strip()):
                hits[index] += 1
    candidates = [
        index
        for index in range(table.n_cols)
        if hits[index]
        and (minimum is None or hits[index] * minimum[1] >= filled[index] * minimum[0])
    ]
    if not candidates:
        candidates = [index for index in range(table.n_cols) if hits[index]]
    if not candidates:
        return None
    return max(candidates, key=lambda index: (hits[index], -index))


def tag_column(table: Table) -> int | None:
    """Return the column that holds the tags of an attribute-style table.

    The header cell Tag, DICOM Tag, Attribute Tag or Data Element Tag names the column; without
    one, the column with the most parenthesized ``(gggg,eeee)`` cells wins, a column that
    reaches the share of :func:`classify_table` first. ``None`` when no body cell holds a tag.
    """
    header = tuple(normalize_text(text).lower() for text in first_header_row(table))
    for index, cell in enumerate(header):
        if cell in _TAG_HEADERS:
            return index
    return _best_column(table, lambda text: _TAG_CELL.search(text) is not None, _MIN_TAG_SHARE)


def uid_column(table: Table) -> int | None:
    """Return the column that holds the UID values of a ``uid`` table.

    The header cell ``"UID Value"`` names the column; without one, the first column whose
    non-empty body cells are all dotted numeric UIDs with at least two dots and whose header
    names no node or order wins (:func:`_uid_column_complete`). ``None`` when none qualifies.
    """
    header = tuple(normalize_text(text).lower() for text in first_header_row(table))
    if _UID_VALUE_HEADER in header:
        return header.index(_UID_VALUE_HEADER)
    return _uid_column_complete(table)


def table_owner(caption: str) -> tuple[str, str]:
    """Return ``(owner_kind, owner_name)`` read from the caption of an attribute table.

    A caption that ends with ``"Module Attributes"`` or ``"Macro Attributes"`` names its owner:
    the kind is ``"module"`` or ``"macro"`` and the name is the caption without the trailing
    ``" Attributes"`` (``"Image Plane Module"``, ``"Person Identification Macro"``). Any other
    caption gives ``("other", "")``.
    """
    text = normalize_text(caption)
    for suffix, kind in (("Module Attributes", "module"), ("Macro Attributes", "macro")):
        if text.endswith(suffix):
            return kind, text[: -len(" Attributes")].strip()
    return "other", ""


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


def cid_of(section_id: str) -> str:
    """Return the ``"CID <n>"`` of a ``sect_CID_<n>`` section id, else ``""``."""
    match = _CID_SECTION.fullmatch(normalize_text(section_id))
    return f"CID {match.group(1)}" if match is not None else ""


def section_role_of(section_id: str, tables: Sequence[tuple[str, str]]) -> str:
    """Return the role of the section that holds ``tables`` (``(role, caption)`` pairs).

    The first table in document order that gives a role decides: an attribute table whose
    caption names a module or a macro gives ``"module"`` or ``"macro"``, an ``iod_modules``
    table gives ``"iod"`` and a ``sop_class`` table gives ``"sop_class_group"``. A section
    without such a table is a ``"context_group"`` when its id is ``sect_CID_<n>``, and ``""``
    otherwise.
    """
    for role, caption in tables:
        if role == "attribute":
            kind, _ = table_owner(caption)
            if kind in ("module", "macro"):
                return kind
        elif role == "iod_modules":
            return "iod"
        elif role == "sop_class":
            return "sop_class_group"
    if cid_of(section_id):
        return "context_group"
    return ""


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
