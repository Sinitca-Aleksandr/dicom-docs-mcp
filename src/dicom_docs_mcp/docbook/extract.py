"""Part extractor: one DocBook part becomes typed records in one streaming pass (plan §5.7; It5).

:func:`extract_part` reads a part once with :func:`~dicom_docs_mcp.docbook.reader.iter_sections`
and yields the records of :mod:`dicom_docs_mcp.docbook.records`: first the :class:`PartRecord`,
then for every section-like element, in the order the reader completes it (nested sections before
their parents, the book last; ``ord`` carries the document position), its anchors, its
:class:`SectionRecord`, and a :class:`TableRecord` for every table of the section. Tables are
also found inside cells, list items, notes and paragraphs, never inside a nested section. A row of
a registry table gives a :class:`DataElementRecord`; every problem gives a :class:`WarningRecord`.

A section without ``xml:id`` gets the synthetic id ``auto_<index>``, and so do the anchors
inside it. An unlabelled ``section`` below a labelled parent gets the fallback number
``<parent label>.<n>``. ``text_md`` holds the own prose as Markdown
(:func:`~dicom_docs_mcp.docbook.render.render_blocks`) with every ``registry`` or ``attribute``
table replaced by a pointer line (:func:`~dicom_docs_mcp.docbook.roles.table_pointer`);
``generic`` tables stay in the flow. A section whose only content is a structured table keeps
the pointer line as its ``text_md``.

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
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, replace
from typing import Final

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
    DataElementRecord,
    PartRecord,
    Record,
    SectionRecord,
    TableRecord,
    WarningRecord,
)
from dicom_docs_mcp.docbook.render import render_blocks, render_table_markdown
from dicom_docs_mcp.docbook.roles import (
    breadcrumb_of,
    classify_table,
    embed_prose_of,
    is_retired_row,
    parse_part_header,
    registry_name,
    table_pointer,
)
from dicom_docs_mcp.docbook.tables import (
    TABLE_ELEMENTS,
    Cell,
    Table,
    parse_table,
    row_texts,
)
from dicom_docs_mcp.docbook.xmlutil import DOCBOOK_NS, XML_ID_ATTR, local_name
from dicom_docs_mcp.domain.tags import TagParseError, parse_tag

__all__ = ["extract_part"]

logger: Final = logging.getLogger("dicom_docs_mcp.docbook.extract")
"""Receives one warning per :class:`WarningRecord`: ids and the kind of problem, never text."""

_POINTER_ROLES: Final[frozenset[str]] = frozenset({"registry", "attribute"})
"""Tables of these roles are replaced in the prose by a pointer line."""

_PARA_TAG: Final = f"{{{DOCBOOK_NS}}}para"
"""Tag of the paragraph that stands in for a replaced table."""

_REGISTRY_COLUMNS: Final = 4
"""Cells behind the tag of a registry row that are read: Name, Keyword, VR and VM."""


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


def _first_header_row(table: Table) -> tuple[str, ...]:
    """Return the texts of the first header row of ``table``, one per grid column.

    Further header rows stay in ``rows`` together with the body; ``()`` without a header.
    """
    return tuple(cell.text for cell in table.header[0]) if table.header else ()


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
        table_records, blocks = self._tables(section, section_id, depth)
        if info.kind != "book":
            text_md, warnings = self._render(section_id, blocks)
            out.append(self._section_record(section, section_id, depth, text_md))
            out.extend(warnings)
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
        self, section: SectionContent, section_id: str, depth: int, text_md: str
    ) -> SectionRecord:
        """Return the :class:`SectionRecord` of ``section``.

        The label of the section was resolved by :meth:`enter`.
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
    ) -> tuple[list[Record], list[Block]]:
        """Return the table records of ``section`` and the blocks to render as its prose."""
        elements = _table_elements(section.blocks)
        if not elements:
            return [], section.blocks
        chapter_label, chapter_id = self._chapter(section, section_id, depth)
        records: list[Record] = []
        pointers: list[tuple[etree._Element, str]] = []
        for element in elements:
            xml_id = element.get(XML_ID_ATTR)
            if xml_id:
                table_id = xml_id
            else:
                self._auto_tables += 1
                table_id = f"auto_{self._auto_tables}"
            try:
                table_records, pointer = self._read_table(
                    element, table_id, section_id, chapter_label, chapter_id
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
            records.extend(table_records)
            if pointer is not None:
                pointers.append((element, pointer))
        return records, _replace_tables(section.blocks, pointers)

    def _read_table(
        self,
        element: etree._Element,
        table_id: str,
        section_id: str,
        chapter_label: str,
        chapter_id: str,
    ) -> tuple[list[Record], str | None]:
        """Return the records of one table and the pointer line that replaces it, if any."""
        table = parse_table(element)
        role = classify_table(table, chapter_label, self._part)
        markdown, warnings = self._markdown(table, table_id, section_id)
        records: list[Record] = [
            TableRecord(
                self._part,
                table_id,
                section_id,
                table.label,
                table.caption,
                role,
                _first_header_row(table),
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
        pointer = table_pointer(table.label, table.caption) if role in _POINTER_ROLES else None
        return records, pointer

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

    def _registry_rows(
        self, table: Table, table_id: str, chapter_id: str, chapter_label: str
    ) -> list[Record]:
        """Return a :class:`DataElementRecord` per row of a registry table.

        The tag is read from the first non-empty cell that is not carried into the row by a
        ``rowspan``; Name, Keyword, VR and VM follow it. A row whose first non-empty cell holds no
        tag gives a :class:`WarningRecord` and no record; an empty row gives nothing.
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
            try:
                tag = parse_tag(texts[tag_index])
            except TagParseError:
                records.append(
                    self._warn(
                        chapter_id,
                        f"registry table {table_id}: grid row {number} holds no parsable tag "
                        "in its first non-empty cell; the row was skipped",
                    )
                )
                continue
            rest = texts[tag_index + 1 : tag_index + 1 + _REGISTRY_COLUMNS]
            rest += [""] * (_REGISTRY_COLUMNS - len(rest))
            name, keyword, vr, vm = rest
            records.append(
                DataElementRecord(
                    tag.as_int,
                    tag.group,
                    tag.element,
                    texts[tag_index],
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
