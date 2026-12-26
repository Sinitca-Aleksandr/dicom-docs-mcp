"""Typed records of the part extractor (plan §5.4 and §5.7; iterations It5 and It6).

Every record is a frozen slotted dataclass that mirrors the columns of one index table:
:class:`PartRecord` the part header, :class:`AnchorRecord` one ``xml:id``,
:class:`SectionRecord` one ``chapter`` / ``section`` / ``glossary`` / ``bibliography`` with its
own Markdown, :class:`TableRecord` a normalized table, :class:`DataElementRecord` a row of a
data element registry, :class:`WarningRecord` a problem that did not stop the extraction, and
the semantic records of It6: :class:`UsageRecord` and :class:`IncludeRecord` (attribute tables),
:class:`IodRecord` and :class:`IodModuleRecord`, :class:`SopClassRecord`, :class:`UidRecord`,
:class:`ContextGroupRecord` and :class:`CodeRecord`, and :class:`PlaceholderElementRecord` (the
registry rows whose tag holds placeholder characters).
:func:`dicom_docs_mcp.docbook.extract.extract_part` yields them in one streaming pass;
:data:`Record` is their union.

:class:`SectionRecord.text_md` carries the own prose of a section only. A table with structured
rows (any role but ``generic``) is replaced in the prose by a pointer line built around
:data:`TABLE_POINTER`; the table itself is stored as a :class:`TableRecord`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

__all__ = [
    "TABLE_POINTER",
    "AnchorRecord",
    "CodeRecord",
    "ContextGroupRecord",
    "DataElementRecord",
    "IncludeRecord",
    "IodModuleRecord",
    "IodRecord",
    "PartRecord",
    "PlaceholderElementRecord",
    "Record",
    "SectionRecord",
    "SopClassRecord",
    "TableRecord",
    "UidRecord",
    "UsageRecord",
    "WarningRecord",
]

TABLE_POINTER: Final = "structured table, see lookup tools"
"""Ending of the pointer line that :func:`dicom_docs_mcp.docbook.roles.table_pointer` puts in
place of a table with structured rows."""


@dataclass(frozen=True, slots=True)
class PartRecord:
    """Header of one part: what ``<title>`` and ``<subtitle>`` of the book say."""

    part: str
    """Canonical part id, e.g. ``PS3.06`` or ``RN``."""

    edition: str
    """Edition from the subtitle, e.g. ``2026e``; ``""`` when the header could not be parsed."""

    title: str
    """Part title from the subtitle, e.g. ``Data Dictionary``; ``""`` when unknown."""

    xml_id: str
    """``xml:id`` of the root element; ``""`` when it has none."""


@dataclass(frozen=True, slots=True)
class AnchorRecord:
    """One ``xml:id`` of the source with the section-like element that encloses it."""

    part: str
    """Canonical part id."""

    xml_id: str
    """The ``xml:id`` value."""

    kind: str
    """Anchor kind of :data:`dicom_docs_mcp.docbook.reader.ANCHOR_KINDS`."""

    label: str
    """Trimmed ``label`` attribute of the element; ``""`` when it has none."""

    title: str
    """Title of the element (the caption of a table); ``""`` when it has none."""

    section_id: str
    """``section_id`` of the enclosing section-like element, its synthetic ``auto_<index>``
    included. ``""`` only when the enclosing element is the root ``book`` without an ``xml:id``
    or when its section was skipped by an unexpected error."""


@dataclass(frozen=True, slots=True)
class SectionRecord:
    """One section-like element with its own prose (nested sections are records of their own)."""

    part: str
    """Canonical part id."""

    section_id: str
    """``xml:id`` of the element, else the synthetic id ``auto_<index>``."""

    kind: str
    """``chapter``, ``section``, ``glossary`` or ``bibliography``."""

    label: str
    """Trimmed ``label`` attribute, else the fallback numbering ``<parent label>.<n>``; ``""``
    when the element has neither."""

    title: str
    """Text of the element's ``title`` child; ``""`` when it has none."""

    breadcrumb: str
    """Part, the labels of the ancestors and the own label and title joined by ``" › "``, e.g.
    ``PS3.3 › C.7 › C.7.6 › C.7.6.2 Image Plane Module``."""

    parent_id: str
    """``section_id`` of the enclosing section-like element; ``""`` without one."""

    depth: int
    """Number of enclosing section-like elements: 0 for a chapter or a top-level container."""

    ord: int
    """Position in the document (:attr:`dicom_docs_mcp.docbook.reader.SectionContent.index`)."""

    text_md: str
    """Own content as Markdown; structured tables are replaced by pointer lines."""

    embed_prose: bool
    """False for front matter (the chapter and every section inside it) and for bibliography
    containers (stored, not embedded), else True."""

    role: str = ""
    """Section role: ``""``, ``module``, ``macro``, ``iod``, ``sop_class_group`` or
    ``context_group`` (assigned by the extractor of It6 from the tables the section holds)."""


@dataclass(frozen=True, slots=True)
class TableRecord:
    """One ``table`` or ``informaltable`` of a section, normalized to a grid."""

    part: str
    """Canonical part id."""

    table_id: str
    """``xml:id`` of the element, else ``auto_<n>`` counted per part."""

    section_id: str
    """``section_id`` of the enclosing section."""

    label: str
    """Trimmed ``label`` attribute; ``""`` when it has none."""

    caption: str
    """Text of the ``caption``; ``""`` when it has none."""

    role: str
    """``registry``, ``attribute``, ``generic`` (It5) or ``iod_modules``, ``sop_class``, ``uid``,
    ``codes`` (It6)."""

    header: tuple[str, ...]
    """Texts of the first header row, one per grid column; ``()`` when the table has no header.
    Further header rows are part of :attr:`rows`."""

    rows: tuple[tuple[str, ...], ...]
    """Grid rows as cell texts in document order, header rows included."""

    markdown: str
    """The table as a GFM pipe table (the plain text of a CALS fallback)."""


@dataclass(frozen=True, slots=True)
class DataElementRecord:
    """One row of a data element registry (plan §5.4, table ``data_elements``)."""

    tag_int: int
    """Packed tag value ``(group << 16) | element``."""

    group_n: int
    """Group number."""

    element_n: int
    """Element number."""

    tag_str: str
    """The tag in the canonical lower-case notation ``(0010,0010)``
    (:attr:`dicom_docs_mcp.domain.tags.Tag.as_str`), whatever the case the registry prints."""

    name: str
    """Element name."""

    keyword: str
    """Element keyword."""

    vr: str
    """Value Representation."""

    vm: str
    """Value Multiplicity."""

    registry: str
    """``data``, ``file_meta``, ``directory`` or ``rtp_payload``."""

    retired: bool
    """True for a retired data element."""

    part: str
    """Canonical part id of the registry."""

    section_id: str
    """``section_id`` of the chapter that holds the registry table."""

    anchor_id: str
    """First ``xml:id`` inside the row, else the ``table_id`` of the registry table."""


@dataclass(frozen=True, slots=True)
class PlaceholderElementRecord:
    """One registry row whose tag cell holds placeholder characters, e.g. ``(50xx,xxxx)``.

    The repeating groups of the registry print one row for a whole range of tags; the tag has no
    integer value, so the row is kept as printed (plan §5.4, table ``data_element_placeholders``).
    """

    part: str
    """Canonical part id of the registry."""

    section_id: str
    """``section_id`` of the chapter that holds the registry table."""

    anchor_id: str
    """First ``xml:id`` inside the row, else the ``table_id`` of the registry table."""

    tag_str: str
    """The tag text as printed, placeholder characters and case kept (``"(50xx,xxxx)"``)."""

    name: str
    """Element name of the row."""

    keyword: str
    """Element keyword of the row."""

    vr: str
    """Value Representation."""

    vm: str
    """Value Multiplicity."""

    registry: str
    """``data``, ``file_meta``, ``directory`` or ``rtp_payload``."""


@dataclass(frozen=True, slots=True)
class UsageRecord:
    """One row of an attribute table: one use of one data element (plan §5.4, table
    ``attribute_usages``)."""

    part: str
    """Canonical part id."""

    section_id: str
    """``section_id`` of the section that holds the table."""

    anchor_id: str
    """First ``xml:id`` inside the row, else the ``table_id`` of the attribute table."""

    table_id: str
    """``xml:id`` of the attribute table, else its ``auto_<n>`` id."""

    row_ord: int
    """0-based grid row within the table, header rows excluded."""

    owner_kind: str
    """``module``, ``macro`` or ``other``: what owns the table, read from its caption."""

    owner_name: str
    """Owner name from the caption (``"Image Plane Module"``, ``"Person Identification Macro"``);
    ``""`` for ``owner_kind == "other"``."""

    tag_int: int
    """Packed tag value ``(group << 16) | element`` of the row."""

    name: str
    """Name of the attribute: the cell of the column immediately before the tag column when the
    tag column is not the first column, else ``""``."""

    type_code: str
    """Cell of the ``Type`` column, else ``""``."""

    description_md: str
    """Markdown of the ``Description`` column cell, else the remaining cells joined by ``" · "``."""


@dataclass(frozen=True, slots=True)
class IncludeRecord:
    """One Include row of a macro or module attribute table (plan §5.4, table ``includes``).

    An Include row spans the whole grid, names another table and adds its attributes to the
    owner; it gives no :class:`UsageRecord`.
    """

    part: str
    """Canonical part id."""

    parent_kind: str
    """``module``, ``macro`` or ``other``: what owns the containing table."""

    parent_section_id: str
    """``section_id`` of the section that holds the containing table."""

    target_id: str
    """``linkend`` of the ``xref`` of the Include row: the included table or section."""


@dataclass(frozen=True, slots=True)
class IodRecord:
    """One Information Object Definition named by an ``iod_modules`` table (plan §5.4, table
    ``iods``)."""

    part: str
    """Canonical part id."""

    name: str
    """Caption of the table without the trailing ``" IOD Modules"`` (``"CT Image"``)."""

    title: str
    """Title of the section that owns the table."""

    section_id: str
    """``section_id`` of the section that owns the table."""


@dataclass(frozen=True, slots=True)
class IodModuleRecord:
    """One row of an ``iod_modules`` table: one module of one IOD (plan §5.4, table
    ``iod_modules``)."""

    part: str
    """Canonical part id."""

    iod_name: str
    """Name of the IOD (the :class:`IodRecord` ``name`` of the same table)."""

    ie: str
    """Information Element of the row; a ``rowspan``-covered IE cell repeats its text."""

    module_name: str
    """Module of the row."""

    usage: str
    """Usage cell of the row (``M``, ``U`` or the text the table prints)."""

    reference_id: str
    """``linkend`` of the ``xref`` of the Reference cell (a same-part ``sect_…`` id), else
    ``""``: an ``olink`` cell and a cell without a reference both leave it empty."""

    reference_targetdoc: str
    """``targetdoc`` of the ``olink`` of the Reference cell (a part id such as ``PS3.3``), else
    ``""``: a same-part ``xref`` and a cell without a reference both leave it empty."""


@dataclass(frozen=True, slots=True)
class SopClassRecord:
    """One row of a SOP Class table (plan §5.4, table ``sop_classes``)."""

    part: str
    """Canonical part id."""

    section_id: str
    """``section_id`` of the section that holds the table."""

    uid: str
    """SOP Class UID of the row, as printed."""

    name: str
    """SOP Class Name of the row."""

    iod_section_id: str
    """``targetptr`` of the ``olink`` of the IOD Specification cell (a PS3.3 section id),
    else ``""``."""


@dataclass(frozen=True, slots=True)
class UidRecord:
    """One row of a UID table (plan §5.4, table ``uids``)."""

    part: str
    """Canonical part id."""

    section_id: str
    """``section_id`` of the section that holds the table."""

    table_id: str
    """``xml:id`` of the UID table the row comes from."""

    anchor_id: str
    """First ``xml:id`` inside the row, else the ``table_id`` of the UID table."""

    uid: str
    """UID value of the row, as printed; validated with :func:`dicom_docs_mcp.domain.uids.is_uid`,
    so an empty or malformed value gives a :class:`WarningRecord` and no record."""

    name: str
    """``UID Name`` column cell, else the first other column, else ``""``."""

    uid_type: str
    """``UID Type`` column cell, else ``""``."""


@dataclass(frozen=True, slots=True)
class ContextGroupRecord:
    """One CID context group section (plan §5.4, table ``context_groups``)."""

    part: str
    """Canonical part id."""

    cid: str
    """``"CID <n>"`` of the section whose ``xml:id`` is ``sect_CID_<n>``."""

    title: str
    """Title of the section."""

    uid: str
    """UID of the group: plain text of the ``variablelist`` entry whose term is ``uid``."""

    keyword: str
    """Keyword of the group: plain text of the entry whose term is ``keyword``."""

    section_id: str
    """``section_id`` of the section (``sect_CID_<n>``)."""

    description_md: str
    """Own prose of the section as Markdown."""


@dataclass(frozen=True, slots=True)
class CodeRecord:
    """One row of a context group code table (plan §5.4, table ``codes``)."""

    part: str
    """Canonical part id."""

    cid: str
    """``"CID <n>"`` of the context group the table belongs to."""

    code_value: str
    """Text of the Code Value cell, read through ``<link>``."""

    scheme: str
    """Coding Scheme Designator cell of the row."""

    meaning: str
    """Code Meaning cell of the row."""

    retired: bool
    """True when the meaning cell holds ``(retired)`` or a further column cell is ``RET``."""


@dataclass(frozen=True, slots=True)
class WarningRecord:
    """A problem that did not stop the extraction: markup the extractor could not read.

    An element the renderer does not know is rendered as its text and gives no record.
    """

    part: str
    """Canonical part id."""

    section_id: str
    """``section_id`` of the section the problem belongs to; ``""`` for the part itself."""

    message: str
    """What was found and what was done instead; never quotes the text of the standard."""


Record = (
    PartRecord
    | AnchorRecord
    | SectionRecord
    | TableRecord
    | DataElementRecord
    | PlaceholderElementRecord
    | UsageRecord
    | IncludeRecord
    | IodRecord
    | IodModuleRecord
    | SopClassRecord
    | UidRecord
    | ContextGroupRecord
    | CodeRecord
    | WarningRecord
)
"""Union of the records :func:`dicom_docs_mcp.docbook.extract.extract_part` yields."""
