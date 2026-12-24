"""Streaming reader of the DocBook parts (plan §5.7, "Reader and normalization").

:func:`iter_sections` parses a part once with ``lxml.etree.iterparse`` and yields one
:class:`SectionContent` per ``chapter`` and ``section`` (plus the containers ``glossary``
and ``bibliography``, whose entries need a parent) and finally the root ``book``. A
section is yielded at its end event, so nested sections come before their parents and the
book comes last; :attr:`SectionContent.index` gives the position in the document.

The blocks are moved out of the parsed tree, so they stay valid after the tree is released,
and nothing is kept longer than needed: a finished section leaves an empty shell in its
parent, and the shell disappears with the parent.

Every ``xml:id`` is reported through ``on_anchor`` exactly once: a section-like element at
its own end event, everything else in document order once its enclosing section is
complete. ``section_id`` is the ``xml:id`` of the enclosing section-like element or book:
a section-like element encloses itself, so its anchor carries its own id, and top-level
blocks get the book's id. When the enclosing element has no id it is ``""``. The anchor
``title`` of a ``table`` or ``informaltable`` without a ``title`` child is its ``caption``.

:class:`NodeInfo` carries the ``title`` and the ``subtitle`` of a section-like element
(the book's subtitle names the edition); both are excluded from the blocks.

Anchor kinds form the closed set :data:`ANCHOR_KINDS`: ``book``, ``chapter``, ``section``,
``table``, ``figure``, ``example``, ``glossentry``, ``biblioentry``, ``note``, ``equation``,
``para`` and ``other`` (everything else, including the ``glossary`` and ``bibliography``
containers).

Broken markup raises ``lxml.etree.XMLSyntaxError`` and the input file is closed on every
path; an unreadable path raises ``OSError``.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Final, NamedTuple

import lxml.etree as etree

from dicom_docs_mcp.docbook.xmlutil import (
    DOCBOOK_NS,
    XML_ID_ATTR,
    element_text,
    is_table_element,
    local_name,
    normalize_attribute,
    open_iterparse,
)

__all__ = [
    "ANCHOR_KINDS",
    "SECTION_ELEMENTS",
    "TITLE_ELEMENTS",
    "AnchorCallback",
    "Block",
    "NodeInfo",
    "SectionContent",
    "anchor_kind",
    "iter_sections",
    "read_book_info",
]

SECTION_ELEMENTS: Final = ("chapter", "section", "glossary", "bibliography")
"""Elements delivered as their own :class:`SectionContent`."""

TITLE_ELEMENTS: Final = ("title", "subtitle")
"""Children of a section that carry its heading; never blocks."""

ANCHOR_KINDS: Final[tuple[str, ...]] = (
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
"""Closed set of ``kind`` values passed to ``on_anchor``."""

AnchorCallback = Callable[[str, str, str, str, str, str], None]
"""Signature of ``on_anchor(part, xml_id, kind, label, title, section_id)``."""

_DOCBOOK_PREFIX: Final = f"{{{DOCBOOK_NS}}}"
_SECTION_TAGS: Final[frozenset[str]] = frozenset(
    _DOCBOOK_PREFIX + name for name in SECTION_ELEMENTS
)
_TITLE_TAGS: Final[frozenset[str]] = frozenset(_DOCBOOK_PREFIX + name for name in TITLE_ELEMENTS)
_TITLE_TAG: Final = _DOCBOOK_PREFIX + "title"
_TABLE_ELEMENT_NAMES: Final = ("table", "informaltable")
_KIND_BY_ELEMENT: Final[Mapping[str, str]] = MappingProxyType(
    {
        "biblioentry": "biblioentry",
        "book": "book",
        "caution": "note",
        "chapter": "chapter",
        "equation": "equation",
        "example": "example",
        "figure": "figure",
        "glossentry": "glossentry",
        "important": "note",
        "informalequation": "equation",
        "informalfigure": "figure",
        "informaltable": "table",
        "note": "note",
        "para": "para",
        "section": "section",
        "table": "table",
        "tip": "note",
        "warning": "note",
    }
)


@dataclass(frozen=True)
class NodeInfo:
    """Identity of a section-like element or of the book."""

    kind: str
    """Local name: ``book``, ``chapter``, ``section``, ``glossary`` or ``bibliography``."""

    label: str
    """Trimmed ``label`` attribute; ``""`` when absent or empty."""

    title: str
    """Normalized text of the element's ``title`` child; ``""`` when it has none."""

    xml_id: str
    """``xml:id``; ``""`` when the element has none."""

    subtitle: str = ""
    """Normalized text of the element's ``subtitle`` child; ``""`` when it has none."""


class Block(NamedTuple):
    """One content block of a section: its local name and an element detached from the tree."""

    local_name: str
    """DocBook local name such as ``para``, ``table`` or ``note``."""

    element: etree._Element
    """The element moved out of the parsed tree; it stays valid after the tree is released."""


@dataclass(frozen=True)
class SectionContent:
    """One section-like element or the book together with its own content."""

    info: NodeInfo
    """Kind, label, title, ``xml:id`` and subtitle of the element itself."""

    parents: list[NodeInfo]
    """Enclosing section-like elements from the chapter down to the direct parent."""

    blocks: list[Block]
    """Own content in document order: every direct child except the heading, the
    section-like elements and the shells of finished nested sections."""

    index: int
    """Position in the document: 0 for the root, then pre-order by start event."""


@dataclass
class _Frame:
    """A section-like element (or the root) that is still being parsed."""

    element: etree._Element
    kind: str
    label: str
    xml_id: str
    index: int
    title: str | None = None
    subtitle: str | None = None

    def info(self) -> NodeInfo:
        """Return the :class:`NodeInfo` of the element as known so far."""
        return NodeInfo(self.kind, self.label, self.title or "", self.xml_id, self.subtitle or "")


def anchor_kind(element: etree._Element) -> str:
    """Return the anchor kind of ``element``: one of :data:`ANCHOR_KINDS`.

    DocBook elements are matched namespace-aware (``table`` and ``informaltable`` also by
    local name in any other namespace); everything else is ``other``.
    """
    tag = element.tag
    if not isinstance(tag, str):
        return "other"
    if tag.startswith(_DOCBOOK_PREFIX):
        return _KIND_BY_ELEMENT.get(tag[len(_DOCBOOK_PREFIX) :], "other")
    return "table" if local_name(tag) in _TABLE_ELEMENT_NAMES else "other"


def _own_title(element: etree._Element) -> str:
    """Return the normalized text of the direct ``title`` child of ``element``, else ``""``."""
    for child in element:
        if isinstance(child.tag, str) and child.tag == _TITLE_TAG:
            return element_text(child)
    return ""


def _anchor_title(element: etree._Element) -> str:
    """Return the ``title`` passed to ``on_anchor`` for ``element``.

    It is the text of the direct ``title`` child; a table element without one takes its
    ``caption`` instead, so that references read "Table <label> <caption>".
    """
    title = _own_title(element)
    if title or anchor_kind(element) != "table":
        return title
    for child in element:
        if is_table_element(child, "caption"):
            return element_text(child)
    return ""


def _report(node: etree._Element, on_anchor: AnchorCallback, part: str, section_id: str) -> None:
    """Pass ``node`` to ``on_anchor`` when it carries an ``xml:id``."""
    if not isinstance(node.tag, str):
        return
    xml_id = node.get(XML_ID_ATTR)
    if not xml_id:
        return
    label = node.get("label")
    on_anchor(
        part,
        xml_id,
        anchor_kind(node),
        normalize_attribute(label) if label is not None else "",
        _anchor_title(node),
        section_id,
    )


def _capture_heading(frame: _Frame, tag: str, element: etree._Element) -> None:
    """Store the first ``title`` and the first ``subtitle`` that end below ``frame.element``."""
    if tag == _TITLE_TAG:
        if frame.title is None:
            frame.title = element_text(element)
    elif frame.subtitle is None:
        frame.subtitle = element_text(element)


def _is_heading_of(tag: object, element: etree._Element, parent: etree._Element) -> bool:
    """Return True when ``element`` is a direct ``title`` or ``subtitle`` child of ``parent``."""
    return isinstance(tag, str) and tag in _TITLE_TAGS and element.getparent() is parent


def _finish(
    frame: _Frame, parents: list[NodeInfo], on_anchor: AnchorCallback | None, part: str
) -> SectionContent:
    """Detach the content of a finished section, report its anchors and build the result.

    The element is left as an empty shell without attributes or text, so that its
    ``xml:id`` cannot be reported a second time; the shell keeps the document order in its
    parent and is dropped when the parent finishes.
    """
    element = frame.element
    children = list(element)
    blocks: list[Block] = []
    headings: list[etree._Element] = []
    for child in children:
        tag = child.tag
        if not isinstance(tag, str):
            continue
        if tag in _TITLE_TAGS:
            headings.append(child)
        elif tag not in _SECTION_TAGS:
            child.tail = None
            blocks.append(Block(local_name(tag), child))
    for child in children:
        element.remove(child)
    element.clear()
    if on_anchor is not None:
        section_id = frame.xml_id
        if section_id:
            on_anchor(
                part, section_id, anchor_kind(element), frame.label, frame.title or "", section_id
            )
        for node in [*headings, *(block.element for block in blocks)]:
            for descendant in node.iter():
                _report(descendant, on_anchor, part, section_id)
    return SectionContent(frame.info(), parents, blocks, frame.index)


def iter_sections(
    path: str | os.PathLike[str], on_anchor: AnchorCallback | None = None, *, part: str = ""
) -> Iterator[SectionContent]:
    """Stream ``path`` once and yield every section-like element and finally the book.

    Nested sections are yielded before their parents, the root last. ``on_anchor``, when
    given, receives every ``xml:id`` of the document exactly once as described in the
    module docstring; ``part`` is passed through to it unchanged. Consumers should handle
    each :class:`SectionContent` before advancing the iterator: keeping all of them keeps
    the whole document in memory.
    """
    frames: list[_Frame] = []
    next_index = 0
    with open(path, "rb") as handle:
        context = open_iterparse(handle, events=("start", "end"))
        try:
            for event, element in context:
                tag = element.tag
                if not isinstance(tag, str):
                    continue
                if event == "start":
                    if not frames or tag in _SECTION_TAGS:
                        frames.append(
                            _Frame(
                                element,
                                local_name(tag),
                                normalize_attribute(element.get("label") or ""),
                                element.get(XML_ID_ATTR) or "",
                                next_index,
                            )
                        )
                        next_index += 1
                    continue
                current = frames[-1] if frames else None
                if current is not None and _is_heading_of(tag, element, current.element):
                    _capture_heading(current, tag, element)
                elif current is not None and element is current.element:
                    yield _finish(
                        frames.pop(), [ancestor.info() for ancestor in frames[1:]], on_anchor, part
                    )
        finally:
            del context


def read_book_info(path: str | os.PathLike[str]) -> NodeInfo:
    """Return the :class:`NodeInfo` of the root element without parsing the body.

    The stream stops as soon as the root's ``title`` and ``subtitle`` have ended: right
    after the last heading when both are known, or when the first other child of the root
    begins. A head of a file that is cut right behind the subtitle is therefore enough.
    """
    frame: _Frame | None = None
    with open(path, "rb") as handle:
        context = open_iterparse(handle, events=("start", "end"))
        try:
            for event, element in context:
                if frame is None:
                    frame = _Frame(
                        element,
                        local_name(element.tag),
                        normalize_attribute(element.get("label") or ""),
                        element.get(XML_ID_ATTR) or "",
                        0,
                    )
                    continue
                tag = element.tag
                if not _is_heading_of(tag, element, frame.element):
                    if element.getparent() is frame.element:
                        break
                    continue
                if event == "end":
                    _capture_heading(frame, tag, element)
                    if frame.title is not None and frame.subtitle is not None:
                        break
        finally:
            del context
    if frame is None:
        return NodeInfo("book", "", "", "")
    return frame.info()
