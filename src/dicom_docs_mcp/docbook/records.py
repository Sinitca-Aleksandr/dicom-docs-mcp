"""Typed records of the part extractor (plan §5.4 and §5.7; iteration It5).

Every record is a frozen slotted dataclass that mirrors the columns of one index table:
:class:`PartRecord` the part header, :class:`AnchorRecord` one ``xml:id``,
:class:`SectionRecord` one ``chapter`` / ``section`` / ``glossary`` / ``bibliography`` with its
own Markdown, :class:`TableRecord` a normalized table, :class:`DataElementRecord` a row of a
data element registry and :class:`WarningRecord` a problem that did not stop the extraction.
:func:`dicom_docs_mcp.docbook.extract.extract_part` yields them in one streaming pass;
:data:`Record` is their union.

:class:`SectionRecord.text_md` carries the own prose of a section only. A table with
structured rows (roles ``registry`` and ``attribute``) is replaced in the prose by a pointer
line built around :data:`TABLE_POINTER`; the table itself is stored as a :class:`TableRecord`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

__all__ = [
    "TABLE_POINTER",
    "AnchorRecord",
    "DataElementRecord",
    "PartRecord",
    "Record",
    "SectionRecord",
    "TableRecord",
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
    """Section role; always ``""`` in this iteration (assigned by the extractor of It6)."""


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
    """``registry``, ``attribute`` or ``generic``."""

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


Record = PartRecord | AnchorRecord | SectionRecord | TableRecord | DataElementRecord | WarningRecord
"""Union of the records :func:`dicom_docs_mcp.docbook.extract.extract_part` yields."""
