"""Part extractor: one DocBook part becomes typed records in one streaming pass (plan §5.7; It5).

:func:`extract_part` reads a part once with :func:`~dicom_docs_mcp.docbook.reader.iter_sections`
and yields the records of :mod:`dicom_docs_mcp.docbook.records`: first the :class:`PartRecord`,
then for every section-like element, in the order the reader completes it (nested sections before
their parents, the book last; ``ord`` carries the document position), its anchors, its
:class:`SectionRecord`, and a :class:`TableRecord` for every table of the section. Tables are
also found inside cells, list items, notes and paragraphs, never inside a nested section. A row of
a table gives the records of its role: a :class:`DataElementRecord` or
:class:`PlaceholderElementRecord` per registry row, :class:`UsageRecord` and :class:`IncludeRecord`
per attribute row, :class:`IodRecord` and :class:`IodModuleRecord` per IOD modules table,
:class:`SopClassRecord` per SOP class row, :class:`UidRecord` per UID row,
:class:`ContextGroupRecord` per CID section and :class:`CodeRecord` per code row; every problem
gives a :class:`WarningRecord`.

A section without ``xml:id`` gets the synthetic id ``auto_<index>``, and so do the anchors
inside it. An unlabelled ``section`` below a labelled parent gets the fallback number
``<parent label>.<n>``. ``text_md`` holds the own prose as Markdown
(:func:`~dicom_docs_mcp.docbook.render.render_blocks`) with every table that has structured rows
replaced by a pointer line (:func:`~dicom_docs_mcp.docbook.roles.table_pointer`); ``generic``
tables stay in the flow. A section whose only content is a structured table keeps the pointer line
as its ``text_md``. Its role (module, macro, iod, sop_class_group, context_group) is read from
the tables it holds (:func:`~dicom_docs_mcp.docbook.roles.section_role_of`).

The extractor never raises on what it reads. Elements the renderer does not know are rendered
as their text, without a record. What cannot be read becomes a :class:`WarningRecord` and a log
entry of ``dicom_docs_mcp.docbook.extract`` that never quotes the text of the standard: a CALS
table, a registry row without a parsable tag, a part header of an unknown form, and a table or a
section hit by an unexpected error. A resolver that raises costs the references and the links
only. Only ``OSError`` and the ``lxml.etree.XMLSyntaxError`` of the reader reach the caller.
"""

from __future__ import annotations

import logging
import os
import re
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, replace
from typing import Final, NamedTuple

import lxml.etree as etree

from dicom_docs_mcp.constants import RELEASE_NOTES_ID
from dicom_docs_mcp.docbook.anchors import canonical_part, part_link
from dicom_docs_mcp.docbook.links import LinkResolver
from dicom_docs_mcp.docbook.reader import (
    Block,
    NodeInfo,
    SectionContent,
    iter_sections,
    read_book_info,
)
from dicom_docs_mcp.docbook.records import (
    AnchorRecord,
    CodeRecord,
    ContextGroupRecord,
    DataElementRecord,
    IncludeRecord,
    IodModuleRecord,
    IodRecord,
    PartRecord,
    PlaceholderElementRecord,
    Record,
    SectionRecord,
    SopClassRecord,
    TableRecord,
    UidRecord,
    UsageRecord,
    WarningRecord,
)
from dicom_docs_mcp.docbook.render import render_blocks, render_cell, render_table_markdown
from dicom_docs_mcp.docbook.roles import (
    breadcrumb_of,
    cid_of,
    classify_table,
    embed_prose_of,
    first_header_row,
    is_placeholder_tag,
    is_retired_row,
    parse_part_header,
    registry_name,
    section_role_of,
    table_owner,
    table_pointer,
    tag_column,
    uid_column,
)
from dicom_docs_mcp.docbook.tables import (
    TABLE_ELEMENTS,
    Cell,
    Table,
    parse_table,
    row_texts,
)
from dicom_docs_mcp.docbook.xmlutil import (
    DOCBOOK_NS,
    XML_ID_ATTR,
    element_text,
    local_name,
    normalize_text,
)
from dicom_docs_mcp.domain.tags import Tag, TagParseError, find_tags, parse_tag
from dicom_docs_mcp.domain.uids import is_uid

__all__ = ["extract_part"]

logger: Final = logging.getLogger("dicom_docs_mcp.docbook.extract")
"""Receives one warning per :class:`WarningRecord`: ids and the kind of problem, never text."""

_POINTER_ROLES: Final[frozenset[str]] = frozenset(
    {"registry", "attribute", "iod_modules", "sop_class", "uid", "codes"}
)
"""Tables of these roles have structured rows and are replaced in the prose by a pointer line."""

_PARA_TAG: Final = f"{{{DOCBOOK_NS}}}para"
"""Tag of the paragraph that stands in for a replaced table."""

_REGISTRY_COLUMNS: Final = 4
"""Cells behind the tag of a registry row that are read: Name, Keyword, VR and VM."""

_INCLUDE_STARTS: Final[tuple[str, ...]] = (">", "include")
"""Starts of the text of the spanning cell that marks an Include row (lower-cased)."""

_CODE_RET: Final = re.compile(r"RET\b")
"""Retirement flag of a code row: ``RET`` in a cell behind the three known columns."""

_TAG_RANGE: Final[re.Pattern[str]] = re.compile(
    r"\(\s*(?:0[xX])?[0-9A-Fa-f]{4}\s*,\s*(?:0[xX])?[0-9A-Fa-f]{4}\s*\)"
    r"\s*[-\u2010\u2011\u2012\u2013\u2014]\s*"
    r"\(\s*(?:0[xX])?[0-9A-Fa-f]{4}\s*,\s*(?:0[xX])?[0-9A-Fa-f]{4}\s*\)"
)
"""A tag cell that holds exactly one range of two ``(gggg,eeee)`` tags joined by a dash; such a
cell gives one usage, the tag at the start of the range."""


def _warning(part: str, section_id: str, message: str) -> WarningRecord:
    """Return a :class:`WarningRecord` for ``message`` and log it."""
    logger.warning("part %s, section %s: %s", part, section_id or "<part>", message)
    return WarningRecord(part, section_id, message)


@dataclass
class _Frame:
    """An ancestor of the section being extracted: started, but not yet completed.

    The reader completes a section before its parent, so the parent's document position is
    reconstructed: every node completed before the first node of its subtree completed precedes
    it in the document, and so do its own ancestors.
    """

    node: NodeInfo
    depth: int
    completed_before: int
    numbered: int = 0
    """Children completed so far that have a label of their own or a fallback number."""
    label: str | None = None
    """Resolved label of the node, computed once and cached."""

    @property
    def index(self) -> int:
        """Position in the document, as :attr:`SectionContent.index` reports it for the node."""
        return self.depth + 1 + self.completed_before

    @property
    def section_id(self) -> str:
        """``xml:id`` of the node, else its synthetic id ``auto_<index>``."""
        return _section_id(self.node, self.index)


def _section_id(info: NodeInfo, index: int) -> str:
    """Return the ``section_id`` of a section-like element: its ``xml:id`` or ``auto_<index>``."""
    return info.xml_id or f"auto_{index}"


def _table_elements(blocks: Sequence[Block]) -> list[etree._Element]:
    """Return the table elements among ``blocks`` and their descendants, in document order."""
    found: list[etree._Element] = []
    for block in blocks:
        found.extend(
            node for node in block.element.iter() if local_name(node.tag) in TABLE_ELEMENTS
        )
    return found


def _replace_tables(
    blocks: Sequence[Block], pointers: Sequence[tuple[etree._Element, str]]
) -> list[Block]:
    """Return ``blocks`` with every table of ``pointers`` replaced by its pointer paragraph.

    A table that is a block of its own is swapped in the list; a nested table is swapped inside
    its parent and keeps the text that follows it. The paragraph takes over the ``xml:id`` of the
    table, so the anchor stays in the prose.
    """
    rendered = list(blocks)
    top = {id(block.element): index for index, block in enumerate(blocks)}
    for element, pointer in pointers:
        paragraph = etree.Element(_PARA_TAG)
        paragraph.text = pointer
        xml_id = element.get(XML_ID_ATTR)
        if xml_id:
            paragraph.set(XML_ID_ATTR, xml_id)
        index = top.get(id(element))
        if index is not None:
            rendered[index] = Block("para", paragraph)
            continue
        parent = element.getparent()
        if parent is not None:
            tail = element.tail
            parent.replace(element, paragraph)
            paragraph.tail = tail
    return rendered


def _first_id(row: Sequence[Cell]) -> str | None:
    """Return the first ``xml:id`` inside the cells of ``row`` (carried cells left out), if any."""
    for cell in row:
        if cell.is_covered:
            continue
        for block in cell.blocks:
            for node in block.element.iter():
                xml_id = node.get(XML_ID_ATTR)
                if xml_id:
                    return xml_id
    return None


def _lower_header(table: Table) -> tuple[str, ...]:
    """Return the texts of the first header row of ``table``, lower-cased and normalized."""
    return tuple(normalize_text(text).lower() for text in first_header_row(table))


def _column(header: Sequence[str], *names: str) -> int | None:
    """Return the index of the first header cell equal to one of ``names``, else ``None``."""
    for index, cell in enumerate(header):
        if cell in names:
            return index
    return None


def _column_containing(header: Sequence[str], token: str) -> int | None:
    """Return the index of the first header cell that holds ``token``, else ``None``."""
    for index, cell in enumerate(header):
        if token in cell:
            return index
    return None


def _body_rows(table: Table) -> list[tuple[Cell, ...]]:
    """Return the rows of ``table`` behind its header rows, in document order."""
    header = {id(row) for row in table.header or ()}
    return [row for row in table.rows if id(row) not in header]


def _reference_parts(cell: Cell) -> tuple[str, str, bool]:
    """Return the ``(reference_id, reference_targetdoc, linked)`` of a Reference cell.

    The ``linkend`` of the first ``xref`` that has one gives the id and an empty targetdoc; the
    ``targetdoc`` of the first ``olink`` gives an empty id and that targetdoc. ``linked`` is True
    when the cell holds an ``xref`` with a ``linkend`` or an ``olink``, so that the extractor can
    warn about a Reference cell that holds text but no link.
    """
    for block in cell.blocks:
        for node in block.element.iter():
            name = local_name(node.tag)
            if name == "xref":
                linkend = node.get("linkend")
                if linkend:
                    return linkend, "", True
            elif name == "olink":
                return "", node.get("targetdoc") or "", True
    return "", "", False


def _cell_tags(text: str) -> list[Tag]:
    """Return the distinct tags of an attribute tag cell, in order of first appearance.

    A cell that holds a tag plus words gives that tag; a cell that holds a range
    ``tag-dash-tag`` gives the tag at the start of the range; any other cell gives every tag it
    mentions (:func:`dicom_docs_mcp.domain.tags.find_tags`). A cell without a tag gives ``[]``.
    """
    tags = find_tags(text)
    if len(tags) > 1 and _TAG_RANGE.fullmatch(text.strip()) is not None:
        return tags[:1]
    return tags


def _first_targetptr(cell: Cell) -> str:
    """Return the ``targetptr`` of the first ``olink`` inside ``cell``, else ``""``."""
    for block in cell.blocks:
        for node in block.element.iter():
            if local_name(node.tag) == "olink":
                target = node.get("targetptr")
                if target:
                    return target
    return ""


def _term_name(term: etree._Element) -> str:
    """Return the lower-cased name of a ``varlistentry`` term without its trailing colon."""
    text = normalize_text(element_text(term))
    if text.endswith(":"):
        text = text[:-1].strip()
    return text.lower()


def _listitem_text(entry: etree._Element) -> str:
    """Return the normalized text of the first ``listitem`` of a ``varlistentry``, else ``""``."""
    for child in entry:
        if local_name(child.tag) == "listitem":
            return normalize_text(element_text(child))
    return ""


class _TableRead(NamedTuple):
    """One table read: its records, the pointer line that replaces it, and its role and caption."""

    records: list[Record]
    pointer: str | None
    role: str
    caption: str


@dataclass(frozen=True, slots=True)
class _PartLinkResolver:
    """Resolver for :func:`extract_part` without one: references stay unresolved, and a ``link``
    becomes a hyperlink into the HTML page of the part itself."""

    part: str
    html_base_url: str = ""

    def resolve_xref(self, linkend: str, xrefstyle: str | None) -> str | None:
        return None

    def resolve_olink(self, targetdoc: str, targetptr: str, xrefstyle: str | None) -> str | None:
        return None

    def resolve_link(self, linkend: str) -> str | None:
        return part_link(self.part, linkend, self.html_base_url)


class _PartExtractor:
    """State of one pass over a part: the resolver, the open ancestors and the counters."""

    __slots__ = (
        "_auto_tables",
        "_completed",
        "_frames",
        "_label",
        "_part",
        "_release_notes",
        "_resolver",
        "_seen_labelled_chapter",
    )

    def __init__(self, part: str, resolver: LinkResolver, release_notes: bool) -> None:
        self._part = part
        self._resolver = resolver
        self._release_notes = release_notes
        self._frames: list[_Frame] = []
        self._completed = 0
        self._auto_tables = 0
        self._seen_labelled_chapter = False
        self._label = ""

    def _warn(self, section_id: str, message: str) -> WarningRecord:
        return _warning(self._part, section_id, message)

    # --- one section ---------------------------------------------------------------------------

    def enter(self, section: SectionContent) -> None:
        """Register ``section`` before anything of it is read: ancestors, position and label.

        The reader completes a section before its parent, so the frames of the ancestors are
        opened here. The resolved label of the section is kept in ``_label`` for
        :meth:`process`. The section counts as completed and, when it has a label or a fallback
        number, as a numbered child of its parent, whatever happens afterwards: a section that
        :meth:`process` cannot finish leaves the synthetic ids and the fallback numbers of the
        sections that follow correct.
        """
        info = section.info
        depth = len(section.parents)
        del self._frames[depth:]
        while len(self._frames) < depth:
            position = len(self._frames)
            self._frames.append(_Frame(section.parents[position], position, self._completed))
        self._completed += 1
        self._label = info.label or (self._fallback(info.kind, depth - 1) if depth else "")
        if depth and self._label:
            self._frames[-1].numbered += 1
        if not depth and info.kind == "chapter" and info.label:
            self._seen_labelled_chapter = True

    def process(self, section: SectionContent, anchors: list[AnchorRecord]) -> list[Record]:
        """Return the records of ``section`` and of its anchors; ``anchors`` is emptied.

        The reader reports an anchor without a section id when its section-like element has no
        ``xml:id``; such an anchor gets the synthetic id of its section here. ``anchors`` is
        emptied last, so that the anchors survive when a later step fails.
        """
        info = section.info
        depth = len(section.parents)
        section_id = _section_id(info, section.index)
        out: list[Record] = [
            (
                anchor
                if anchor.section_id or info.kind == "book"
                else replace(anchor, section_id=section_id)
            )
            for anchor in anchors
        ]
        table_records, blocks, table_roles = self._tables(section, section_id, depth)
        if info.kind != "book":
            text_md, warnings = self._render(section_id, blocks)
            role = section_role_of(section_id, table_roles)
            out.append(self._section_record(section, section_id, depth, text_md, role))
            out.extend(warnings)
            out.extend(self._context_group(section, section_id, text_md))
        out.extend(table_records)
        anchors.clear()
        return out

    # --- sections ------------------------------------------------------------------------------

    def _label_of(self, position: int) -> str:
        """Return the resolved label of the open ancestor at ``position`` (0 is the chapter)."""
        frame = self._frames[position]
        if frame.label is None:
            frame.label = frame.node.label or self._fallback(frame.node.kind, position - 1)
        return frame.label

    def _fallback(self, kind: str, parent_position: int) -> str:
        """Return the fallback number of a node of ``kind`` below the ancestor ``parent_position``.

        Only a ``section`` below a labelled parent gets ``<parent label>.<n>``, where ``n`` is its
        position among the children that have a label of their own or a fallback number; anything
        else (a container without a label, a node without a parent) gets ``""``.
        """
        if kind != "section" or parent_position < 0:
            return ""
        parent_label = self._label_of(parent_position)
        if not parent_label:
            return ""
        return f"{parent_label}.{self._frames[parent_position].numbered + 1}"

    def _section_record(
        self, section: SectionContent, section_id: str, depth: int, text_md: str, role: str
    ) -> SectionRecord:
        """Return the :class:`SectionRecord` of ``section``.

        The label of the section was resolved by :meth:`enter`; its role was read from the
        tables it holds by :func:`~dicom_docs_mcp.docbook.roles.section_role_of`.
        """
        info = section.info
        label = self._label
        ancestors = [self._label_of(position) for position in range(depth)]
        return SectionRecord(
            self._part,
            section_id,
            info.kind,
            label,
            info.title,
            breadcrumb_of(self._part, label, info.title, ancestors),
            self._frames[-1].section_id if depth else "",
            depth,
            section.index,
            text_md,
            embed_prose_of(section, self._seen_labelled_chapter, release_notes=self._release_notes),
            role,
        )

    def _render(self, section_id: str, blocks: Sequence[Block]) -> tuple[str, list[WarningRecord]]:
        """Return the own Markdown of a section; a failing resolver costs the references only."""
        try:
            return render_blocks(blocks, self._resolver)[0], []
        except Exception as exc:
            first = self._warn(
                section_id,
                f"the prose could not be rendered with resolved references "
                f"({type(exc).__name__}); the references were left unresolved",
            )
            try:
                return render_blocks(blocks, None)[0], [first]
            except Exception as second:
                return "", [
                    first,
                    self._warn(
                        section_id,
                        f"the prose could not be rendered at all ({type(second).__name__}); "
                        "the section has no text",
                    ),
                ]

    # --- tables --------------------------------------------------------------------------------

    def _chapter(self, section: SectionContent, section_id: str, depth: int) -> tuple[str, str]:
        """Return the label and the section id of the top-level node around ``section``."""
        if depth == 0:
            return section.info.label, section_id
        return self._frames[0].node.label, self._frames[0].section_id

    def _tables(
        self, section: SectionContent, section_id: str, depth: int
    ) -> tuple[list[Record], list[Block], list[tuple[str, str]]]:
        """Return the table records of ``section``, the blocks to render as its prose and the
        ``(role, caption)`` pair of every table that was read, in document order."""
        elements = _table_elements(section.blocks)
        if not elements:
            return [], section.blocks, []
        chapter_label, chapter_id = self._chapter(section, section_id, depth)
        records: list[Record] = []
        pointers: list[tuple[etree._Element, str]] = []
        roles: list[tuple[str, str]] = []
        for element in elements:
            xml_id = element.get(XML_ID_ATTR)
            if xml_id:
                table_id = xml_id
            else:
                self._auto_tables += 1
                table_id = f"auto_{self._auto_tables}"
            try:
                read = self._read_table(
                    element, table_id, section_id, chapter_label, chapter_id, section.info.title
                )
            except Exception as exc:
                records.append(
                    self._warn(
                        section_id,
                        f"table {table_id}: unexpected error ({type(exc).__name__}) while "
                        "reading the table; the table has no record and stays in the prose",
                    )
                )
                continue
            records.extend(read.records)
            roles.append((read.role, read.caption))
            if read.pointer is not None:
                pointers.append((element, read.pointer))
        return records, _replace_tables(section.blocks, pointers), roles

    def _read_table(
        self,
        element: etree._Element,
        table_id: str,
        section_id: str,
        chapter_label: str,
        chapter_id: str,
        title: str,
    ) -> _TableRead:
        """Return the records of one table and the pointer line that replaces it, if any."""
        table = parse_table(element)
        role = classify_table(table, chapter_label, self._part, section_id)
        markdown, warnings = self._markdown(table, table_id, section_id)
        records: list[Record] = [
            TableRecord(
                self._part,
                table_id,
                section_id,
                table.label,
                table.caption,
                role,
                first_header_row(table),
                tuple(tuple(row_texts(row)) for row in table.rows),
                markdown,
            ),
            *warnings,
        ]
        if table.has_cals:
            records.append(
                self._warn(
                    section_id,
                    f"table {table_id}: CALS markup is not normalized; "
                    "the table is stored as plain text",
                )
            )
        if role == "registry":
            records.extend(self._registry_rows(table, table_id, chapter_id, chapter_label))
        elif role == "attribute":
            records.extend(self._attribute_rows(table, table_id, section_id))
        elif role == "iod_modules":
            records.extend(self._iod_rows(table, table_id, section_id, title))
        elif role == "sop_class":
            records.extend(self._sop_rows(table, table_id, section_id))
        elif role == "uid":
            records.extend(self._uid_rows(table, table_id, section_id))
        elif role == "codes":
            records.extend(self._code_rows(table, table_id, section_id))
        pointer = table_pointer(table.label, table.caption) if role in _POINTER_ROLES else None
        return _TableRead(records, pointer, role, table.caption)

    def _markdown(
        self, table: Table, table_id: str, section_id: str
    ) -> tuple[str, list[WarningRecord]]:
        """Return the Markdown of ``table``; a failing resolver costs the references only.

        Like :meth:`_render` for the prose: a first failure costs the resolved references, a
        second one leaves the table without its Markdown. The record and the rows of the table
        are kept in both cases.
        """
        try:
            return render_table_markdown(table, resolver=self._resolver), []
        except Exception as exc:
            first = self._warn(
                section_id,
                f"table {table_id}: the Markdown could not be rendered with resolved references "
                f"({type(exc).__name__}); the references were left unresolved",
            )
            try:
                return render_table_markdown(table), [first]
            except Exception as second:
                return "", [
                    first,
                    self._warn(
                        section_id,
                        f"table {table_id}: the Markdown could not be rendered at all "
                        f"({type(second).__name__}); the table is stored without its Markdown",
                    ),
                ]

    # --- the rows of the structured tables --------------------------------------------------------

    def _include_target(self, row: Sequence[Cell]) -> str | None:
        """Return the ``linkend`` of the ``xref`` of an Include row of ``row``, else ``None``.

        An Include row has a cell that spans at least two columns and is not carried into the
        row, whose text starts with ``>`` or ``include``, and the row carries an ``xref`` with a
        ``linkend``.
        """
        spanning = next((cell for cell in row if not cell.is_covered and cell.col_span >= 2), None)
        if spanning is None:
            return None
        if not normalize_text(spanning.text).lower().startswith(_INCLUDE_STARTS):
            return None
        for cell in row:
            for block in cell.blocks:
                for node in block.element.iter():
                    if local_name(node.tag) == "xref":
                        linkend = node.get("linkend")
                        if linkend:
                            return linkend
        return None

    def _attribute_rows(self, table: Table, table_id: str, section_id: str) -> list[Record]:
        """Return the :class:`UsageRecord` and :class:`IncludeRecord` of an attribute table.

        The tag column is named by the header or found by its share
        (:func:`~dicom_docs_mcp.docbook.roles.tag_column`); a row whose tag cell is carried into
        the row by a ``rowspan`` or holds no tag gives no record and no warning. A tag cell that
        mentions several tags gives one :class:`UsageRecord` per distinct tag
        (:func:`_cell_tags`), all sharing the owner, the description and ``row_ord``. An
        Include row gives an :class:`IncludeRecord` and no usage. ``row_ord`` counts the body
        rows from 0, skipped rows included.
        """
        owner_kind, owner_name = table_owner(table.caption)
        tag_col = tag_column(table)
        if tag_col is None:
            return []
        header = _lower_header(table)
        name_col = tag_col - 1 if tag_col > 0 else None
        type_col = _column(header, "type")
        description_col = _column_containing(header, "description")
        records: list[Record] = []
        for row_ord, row in enumerate(_body_rows(table)):
            anchor_id = _first_id(row) or table_id
            include = self._include_target(row)
            if include is not None:
                records.append(IncludeRecord(self._part, owner_kind, section_id, include))
                continue
            cell = row[tag_col]
            if cell.is_covered:
                continue
            tags = _cell_tags(cell.text)
            if not tags:
                continue
            name = row[name_col].text if name_col is not None else ""
            type_code = row[type_col].text if type_col is not None else ""
            description = self._description(row, tag_col, name_col, type_col, description_col)
            for tag in tags:
                records.append(
                    UsageRecord(
                        self._part,
                        section_id,
                        anchor_id,
                        table_id,
                        row_ord,
                        owner_kind,
                        owner_name,
                        tag.as_int,
                        name,
                        type_code,
                        description,
                    )
                )
        return records

    def _description(
        self,
        row: Sequence[Cell],
        tag_col: int,
        name_col: int | None,
        type_col: int | None,
        description_col: int | None,
    ) -> str:
        """Return the Markdown of the Description cell, else the remaining cells joined by
        ``" · "``; a failing resolver costs the resolved references of the cell only."""
        if description_col is not None:
            cell = row[description_col]
            try:
                return render_cell(cell, self._resolver)
            except Exception:
                try:
                    return render_cell(cell)
                except Exception:
                    return cell.text
        used = {tag_col}
        used.update(index for index in (name_col, type_col) if index is not None)
        remaining = [
            cell.text.strip()
            for index, cell in enumerate(row)
            if index not in used and not cell.is_covered and cell.text.strip()
        ]
        return " · ".join(remaining)

    def _iod_rows(self, table: Table, table_id: str, section_id: str, title: str) -> list[Record]:
        """Return the :class:`IodRecord` and :class:`IodModuleRecord` of an ``iod_modules``
        table.

        The columns are read from the header (IE, Module, Reference, Usage); further columns are
        ignored, and an IE cell carried down by a ``rowspan`` repeats its text. An Include row
        gives an :class:`IncludeRecord` and no module. A row whose IE or Module cell is empty
        gives a :class:`WarningRecord` and no module. The Reference cell gives the
        ``reference_id`` (the ``linkend`` of its ``xref``) or the ``reference_targetdoc`` (the
        ``targetdoc`` of its ``olink``); a cell that holds text but no link gives a
        :class:`WarningRecord` and leaves both empty.
        """
        caption = normalize_text(table.caption)
        iod_name = (
            caption[: -len(" IOD Modules")].strip() if caption.endswith(" IOD Modules") else caption
        )
        header = _lower_header(table)
        ie_col = _column(header, "ie")
        module_col = _column(header, "module")
        reference_col = _column(header, "reference")
        usage_col = _column(header, "usage")
        records: list[Record] = [IodRecord(self._part, iod_name, title, section_id)]
        header_ids = {id(row) for row in table.header or ()}
        for number, row in enumerate(table.rows, start=1):
            if id(row) in header_ids:
                continue
            include = self._include_target(row)
            if include is not None:
                records.append(IncludeRecord(self._part, "other", section_id, include))
                continue
            ie = row[ie_col].text.strip() if ie_col is not None else ""
            module = row[module_col].text.strip() if module_col is not None else ""
            if not ie or not module:
                records.append(
                    self._warn(
                        section_id,
                        f"iod_modules table {table_id}: grid row {number} has no information "
                        "element or no module; the row was skipped",
                    )
                )
                continue
            reference_id = ""
            reference_targetdoc = ""
            if reference_col is not None:
                ref_cell = row[reference_col]
                reference_id, reference_targetdoc, linked = _reference_parts(ref_cell)
                if not linked and ref_cell.text.strip():
                    records.append(
                        self._warn(
                            section_id,
                            f"iod_modules table {table_id}: grid row {number} has a Reference "
                            "cell that holds neither an xref nor an olink; the reference is "
                            "empty",
                        )
                    )
            usage = row[usage_col].text.strip() if usage_col is not None else ""
            records.append(
                IodModuleRecord(
                    self._part, iod_name, ie, module, usage, reference_id, reference_targetdoc
                )
            )
        return records

    def _sop_rows(self, table: Table, table_id: str, section_id: str) -> list[Record]:
        """Return one :class:`SopClassRecord` per row of a SOP Class table.

        The columns are read from the header (``"SOP Class Name"``, ``"SOP Class UID"``); the
        IOD Specification column is the first header cell that holds ``"iod"``, and its
        ``iod_section_id`` is the ``targetptr`` of the ``olink`` of that cell. A row whose UID
        and name cells are both empty gives no record.
        """
        header = _lower_header(table)
        name_col = _column(header, "sop class name")
        uid_col = _column(header, "sop class uid")
        iod_col = _column_containing(header, "iod")
        records: list[Record] = []
        for row in _body_rows(table):
            uid = row[uid_col].text.strip() if uid_col is not None else ""
            name = row[name_col].text.strip() if name_col is not None else ""
            if not uid and not name:
                continue
            iod_section_id = _first_targetptr(row[iod_col]) if iod_col is not None else ""
            records.append(SopClassRecord(self._part, section_id, uid, name, iod_section_id))
        return records

    def _uid_rows(self, table: Table, table_id: str, section_id: str) -> list[Record]:
        """Return one :class:`UidRecord` per row of a UID table.

        The UID column is named by the header (``"UID Value"``) or found by its share
        (:func:`~dicom_docs_mcp.docbook.roles.uid_column`); the name is the ``"UID Name"``
        column, else the first other column; the type is the ``"UID Type"`` column. A row whose
        cells are all empty gives no record. A UID value that is empty or that
        :func:`dicom_docs_mcp.domain.uids.is_uid` rejects gives a :class:`WarningRecord` that
        never quotes the value, and the row is dropped.
        """
        uid_col = uid_column(table)
        if uid_col is None:
            return []
        header = _lower_header(table)
        name_col = _column(header, "uid name")
        if name_col is None:
            name_col = next((index for index in range(table.n_cols) if index != uid_col), None)
        type_col = _column(header, "uid type")
        records: list[Record] = []
        header_ids = {id(row) for row in table.header or ()}
        for number, row in enumerate(table.rows, start=1):
            if id(row) in header_ids:
                continue
            if all(not cell.text.strip() for cell in row):
                continue
            uid = row[uid_col].text.strip()
            name = row[name_col].text.strip() if name_col is not None else ""
            uid_type = row[type_col].text.strip() if type_col is not None else ""
            if not is_uid(uid):
                records.append(
                    self._warn(
                        section_id,
                        f"uid table {table_id}: grid row {number} holds no valid UID in its "
                        "UID column; the row was skipped",
                    )
                )
                continue
            records.append(
                UidRecord(
                    self._part,
                    section_id,
                    table_id,
                    _first_id(row) or table_id,
                    uid,
                    name,
                    uid_type,
                )
            )
        return records

    def _code_rows(self, table: Table, table_id: str, section_id: str) -> list[Record]:
        """Return one :class:`CodeRecord` per row of a context group code table.

        The columns are read from the header (``"Coding Scheme Designator"``, ``"Code Value"``,
        ``"Code Meaning"``); the code value is read through a ``<link>``, whose text is the cell
        text. A row is retired when its meaning holds ``(retired)`` or a cell behind the three
        known columns is ``RET``. A row without a code value gives no record. An Include row
        gives an :class:`IncludeRecord` and no code.
        """
        cid = cid_of(section_id)
        header = _lower_header(table)
        scheme_col = _column_containing(header, "scheme")
        value_col = _column(header, "code value")
        meaning_col = _column_containing(header, "meaning")
        known = {index for index in (scheme_col, value_col, meaning_col) if index is not None}
        records: list[Record] = []
        for row in _body_rows(table):
            include = self._include_target(row)
            if include is not None:
                records.append(IncludeRecord(self._part, "other", section_id, include))
                continue
            code_value = row[value_col].text.strip() if value_col is not None else ""
            if not code_value:
                continue
            scheme = row[scheme_col].text.strip() if scheme_col is not None else ""
            meaning = row[meaning_col].text.strip() if meaning_col is not None else ""
            retired = "(retired)" in meaning.lower() or any(
                _CODE_RET.match(cell.text.strip().upper())
                for index, cell in enumerate(row)
                if index not in known
            )
            records.append(CodeRecord(self._part, cid, code_value, scheme, meaning, retired))
        return records

    def _context_group(
        self, section: SectionContent, section_id: str, text_md: str
    ) -> list[Record]:
        """Return the :class:`ContextGroupRecord` of a ``sect_CID_<n>`` section, else nothing.

        Every section whose id is ``sect_CID_<n>`` is a context group, even when it holds no
        ``codes`` table (a retired group or an external coding scheme); its UID and keyword come
        from the ``variablelist`` entry whose term is ``UID`` or ``Keyword`` (a trailing colon is
        ignored).
        """
        cid = cid_of(section_id)
        if not cid:
            return []
        uid = ""
        keyword = ""
        for block in section.blocks:
            for node in block.element.iter():
                if local_name(node.tag) != "varlistentry":
                    continue
                term = next((child for child in node if local_name(child.tag) == "term"), None)
                if term is None:
                    continue
                name = _term_name(term)
                if name == "uid" and not uid:
                    uid = _listitem_text(node)
                elif name == "keyword" and not keyword:
                    keyword = _listitem_text(node)
        return [
            ContextGroupRecord(
                self._part, cid, section.info.title, uid, keyword, section_id, text_md
            )
        ]

    def _registry_rows(
        self, table: Table, table_id: str, chapter_id: str, chapter_label: str
    ) -> list[Record]:
        """Return a :class:`DataElementRecord` per row of a registry table.

        The tag is read from the first non-empty cell that is not carried into the row by a
        ``rowspan``; Name, Keyword, VR and VM follow it. ``tag_str`` is the canonical lower-case
        form of the tag (:attr:`dicom_docs_mcp.domain.tags.Tag.as_str`), whatever the case the
        registry prints. A row whose tag cell holds placeholder characters gives a
        :class:`PlaceholderElementRecord`; any other row without a parsable tag gives a
        :class:`WarningRecord` and no record; an empty row gives nothing.
        """
        registry = registry_name(chapter_label)
        header = {id(row) for row in table.header or ()}
        records: list[Record] = []
        for number, row in enumerate(table.rows, start=1):
            if id(row) in header:
                continue
            texts = row_texts(row)
            tag_index = next(
                (index for index, cell in enumerate(row) if not cell.is_covered and texts[index]),
                None,
            )
            if tag_index is None:
                continue
            tag_text = texts[tag_index]
            rest = texts[tag_index + 1 : tag_index + 1 + _REGISTRY_COLUMNS]
            rest += [""] * (_REGISTRY_COLUMNS - len(rest))
            name, keyword, vr, vm = rest
            try:
                tag = parse_tag(tag_text)
            except TagParseError:
                if is_placeholder_tag(tag_text):
                    records.append(
                        PlaceholderElementRecord(
                            self._part,
                            chapter_id,
                            _first_id(row) or table_id,
                            tag_text,
                            name,
                            keyword,
                            vr,
                            vm,
                            registry,
                        )
                    )
                    continue
                records.append(
                    self._warn(
                        chapter_id,
                        f"registry table {table_id}: grid row {number} holds no parsable tag "
                        "in its first non-empty cell; the row was skipped",
                    )
                )
                continue
            records.append(
                DataElementRecord(
                    tag.as_int,
                    tag.group,
                    tag.element,
                    tag.as_str,
                    name,
                    keyword,
                    vr,
                    vm,
                    registry,
                    is_retired_row(row, tag_index),
                    self._part,
                    chapter_id,
                    _first_id(row) or table_id,
                )
            )
        return records


def extract_part(
    path: str | os.PathLike[str],
    part: str,
    resolver: LinkResolver | None = None,
    *,
    html_base_url: str = "",
) -> Iterator[Record]:
    """Stream ``path`` once and yield every record of the part; never raises on what it reads.

    The :class:`PartRecord` comes first. Then every section-like element, in the order the reader
    completes it, gives its anchors, its :class:`SectionRecord` (the root ``book`` gives none) and
    its tables with their data elements. ``part`` is stored in its canonical form. ``resolver``
    supplies the text of references and the URLs of links; without one, references render as
    ``[ref <id>]`` and, when ``html_base_url`` is given, a ``link`` still points into the HTML
    page of the part. Only ``OSError`` and ``lxml.etree.XMLSyntaxError`` of the reader escape.
    """
    part = canonical_part(part)
    book = read_book_info(path)
    header = parse_part_header(book.title, book.subtitle, part)
    yield PartRecord(part, header.edition, header.title, book.xml_id)
    if header.problem:
        yield _warning(part, "", f"part header: {header.problem}")
    active = resolver if resolver is not None else _PartLinkResolver(part, html_base_url)
    extractor = _PartExtractor(part, active, part == RELEASE_NOTES_ID)
    anchors: list[AnchorRecord] = []

    def on_anchor(
        reported_part: str, xml_id: str, kind: str, label: str, title: str, section_id: str
    ) -> None:
        anchors.append(AnchorRecord(reported_part, xml_id, kind, label, title, section_id))

    for section in iter_sections(path, on_anchor, part=part):
        try:
            extractor.enter(section)
            records = extractor.process(section, anchors)
        except Exception as exc:
            records = [
                _warning(
                    part,
                    _section_id(section.info, section.index),
                    f"section at position {section.index} ({section.info.kind}): unexpected "
                    f"error ({type(exc).__name__}); the section was skipped",
                ),
                *anchors,
            ]
            anchors.clear()
        yield from records
