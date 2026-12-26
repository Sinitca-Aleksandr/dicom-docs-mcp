"""Normalizer of the HTML-model tables of the DocBook source (plan §5.7, "Tables").

:func:`parse_table` turns a ``table`` or ``informaltable`` element into a :class:`Table`
whose :attr:`Table.rows` is a grid: every ``tr`` of ``thead``, ``tbody`` and ``tfoot`` (or
directly under the table) becomes one row in document order, ``rowspan`` and ``colspan``
are expanded, and the spanning :class:`Cell` is carried into every position it covers
(``is_covered=True``). Rows of unequal length are padded with empty cells. The header is
the list of ``thead`` rows, else the first row when all its cells are ``th``, else ``None``.
The cells hold detached deep copies, so a :class:`Table` stays usable after the source tree
has been released.

CALS markup (``tgroup`` below any number of ``tggroup`` wrappers; ``colspec``,
``spanspec``; or ``row`` / ``entry`` inside the row groups) is not normalized: the table
gets ``has_cals=True`` and a single cell with the plain text of the whole table, so that
the extractor can warn and store a fallback.
"""

from __future__ import annotations

from collections.abc import Sequence
from copy import deepcopy
from dataclasses import dataclass, replace
from typing import Final

import lxml.etree as etree

from dicom_docs_mcp.docbook.reader import Block
from dicom_docs_mcp.docbook.xmlutil import (
    XML_ID_ATTR,
    element_text,
    local_name,
    normalize_attribute,
)

__all__ = [
    "CALS_ELEMENTS",
    "CELL_ELEMENTS",
    "MAX_COL_SPAN",
    "ROW_GROUP_ELEMENTS",
    "TABLE_ELEMENTS",
    "Cell",
    "Table",
    "header_texts",
    "parse_table",
    "row_texts",
]

TABLE_ELEMENTS: Final = ("table", "informaltable")
"""Elements :func:`parse_table` accepts, matched by local name."""

ROW_GROUP_ELEMENTS: Final = ("thead", "tbody", "tfoot")
"""Containers of ``tr``; their rows form the grid in document order."""

CELL_ELEMENTS: Final = ("th", "td")
"""Cell elements; ``th`` cells are header cells."""

CALS_ELEMENTS: Final = frozenset({"tgroup", "colspec", "spanspec", "entrytbl", "row", "entry"})
"""CALS table elements: their presence triggers the plain-text fallback."""

MAX_COL_SPAN: Final = 1000
"""Upper bound for ``colspan`` (as in HTML); a larger value is clamped so that one bogus
attribute cannot turn a row into millions of covered positions."""


@dataclass(frozen=True)
class Cell:
    """One position of the normalized grid of a :class:`Table`."""

    text: str
    """Plain text of all descendants with single spaces (``<link>``-wrapped values included)."""

    blocks: tuple[Block, ...]
    """Detached copies of the child elements that carry content — text, an element child or a
    link attribute; empty for ``<para/>`` and for a bare child without any of them."""

    col_span: int
    """Value of ``colspan`` (1 when absent or invalid)."""

    row_span: int
    """Value of ``rowspan`` (1 when absent or invalid)."""

    is_header: bool
    """True for ``th`` cells."""

    is_covered: bool = False
    """True when a spanning cell of another position was carried into this one."""


@dataclass(frozen=True)
class Table:
    """A ``table`` or ``informaltable`` normalized to a span-expanded grid."""

    xml_id: str
    """``xml:id`` of the element; ``""`` when absent (the ``informaltable`` elements of the
    source never carry one)."""

    label: str
    """Trimmed ``label`` attribute."""

    caption: str
    """Normalized text of ``<caption>``, else ``""``."""

    header: tuple[tuple[Cell, ...], ...] | None
    """The ``thead`` rows, else the first row when all its cells are ``th``, else ``None``."""

    rows: tuple[tuple[Cell, ...], ...]
    """Grid rows in document order, header rows included, every row ``n_cols`` wide."""

    n_rows: int
    """Number of grid rows."""

    n_cols: int
    """Grid width."""

    has_cals: bool
    """True when CALS markup was found; ``rows`` is then the plain-text fallback."""


_EMPTY_CELL: Final = Cell(text="", blocks=(), col_span=1, row_span=1, is_header=False)
"""Pads rows that are shorter than the grid width."""


@dataclass(frozen=True)
class _SourceRow:
    """A ``tr`` element before span expansion."""

    cells: tuple[etree._Element, ...]
    in_thead: bool


def _span(value: str | None, limit: int | None = None) -> int:
    """Return a span attribute as an integer ≥ 1; missing, invalid or non-positive values are 1."""
    try:
        number = int(value) if value is not None else 1
    except ValueError:
        return 1
    if number < 1:
        return 1
    return min(number, limit) if limit is not None else number


class _Copier:
    """Makes the detached copies of the cell content of one table.

    Every copy is appended to one shared holder element and detached again. A copy that
    is left standalone costs about 13 KiB per element carrying an ``xml:id``, because
    libxml2 builds a fresh ID table for every new document; that adds up to hundreds of
    MiB for the large registry tables. Copies moved through the holder share one detached
    document and cost well under 1 KiB each.
    """

    __slots__ = ("_holder",)

    def __init__(self) -> None:
        self._holder = etree.Element("holder")

    def copy(self, child: etree._Element) -> Block:
        """Return ``child`` as a detached deep copy without its tail text."""
        copy = deepcopy(child)
        copy.tail = None
        self._holder.append(copy)
        self._holder.remove(copy)
        return Block(local_name(child.tag), copy)


def _carries_link(child: etree._Element) -> bool:
    """Return True when ``child`` is a link element that carries a link attribute.

    ``xref`` with ``linkend``, ``olink`` with ``targetdoc`` or ``targetptr``, ``link`` with
    ``linkend`` or ``href`` and ``ulink`` with ``href`` are references even without text, so
    :func:`_make_cell` keeps them as blocks for the extractor and the renderer.
    """
    name = local_name(child.tag)
    if name == "xref":
        return bool(child.get("linkend"))
    if name == "olink":
        return bool(child.get("targetdoc") or child.get("targetptr"))
    if name == "link":
        return bool(child.get("linkend") or child.get("href"))
    if name == "ulink":
        return bool(child.get("href"))
    return False


def _make_cell(element: etree._Element, copier: _Copier) -> Cell:
    """Build the :class:`Cell` of a ``th`` or ``td`` element with detached copies of its content.

    A child becomes a block when it has text, an element child or a link attribute
    (:func:`_carries_link`), so a bare ``<olink/>`` or ``<xref/>`` Reference cell stays readable.
    """
    blocks = []
    for child in element:
        if not isinstance(child.tag, str):
            continue
        text = element_text(child)
        has_content = bool(text) or any(isinstance(grandchild.tag, str) for grandchild in child)
        if has_content or _carries_link(child):
            blocks.append(copier.copy(child))
    return Cell(
        text=element_text(element),
        blocks=tuple(blocks),
        col_span=_span(element.get("colspan"), MAX_COL_SPAN),
        row_span=_span(element.get("rowspan")),
        is_header=local_name(element.tag) == "th",
    )


def _source_rows(element: etree._Element) -> list[_SourceRow]:
    """Return the ``tr`` rows of a table in document order with their cell elements."""
    rows: list[_SourceRow] = []
    for child in element:
        name = local_name(child.tag)
        if name == "tr":
            rows.append(_row(child, in_thead=False))
        elif name in ROW_GROUP_ELEMENTS:
            for grandchild in child:
                if local_name(grandchild.tag) == "tr":
                    rows.append(_row(grandchild, in_thead=name == "thead"))
    return rows


def _row(tr: etree._Element, in_thead: bool) -> _SourceRow:
    cells = tuple(cell for cell in tr if local_name(cell.tag) in CELL_ELEMENTS)
    return _SourceRow(cells=cells, in_thead=in_thead)


_HTML_ROW_ELEMENTS: Final[frozenset[str]] = frozenset({"tr", *CELL_ELEMENTS})
"""Rows and cells of the HTML model; the search for CALS markup does not enter them."""


def _has_cals(element: etree._Element) -> bool:
    """Return True when CALS markup sits in the structural part of the table.

    Wrappers such as ``tggroup`` are followed at any depth, so a ``tgroup`` (with its
    ``colspec`` and ``spanspec``) is found however deeply it is nested. The HTML row groups
    are checked for the ``row`` of the mixed model but not entered, and rows and cells are
    skipped: a CALS table nested in a cell belongs to its own :func:`parse_table` call.
    The walk is iterative and never touches the body rows, so its cost stays small for the
    large HTML-model tables.
    """
    pending = [element]
    while pending:
        for child in pending.pop():
            name = local_name(child.tag)
            if name in CALS_ELEMENTS:
                return True
            if name in ROW_GROUP_ELEMENTS:
                if any(local_name(node.tag) in CALS_ELEMENTS for node in child):
                    return True
            elif name not in _HTML_ROW_ELEMENTS:
                pending.append(child)
    return False


def _caption(element: etree._Element) -> str:
    for child in element:
        if isinstance(child.tag, str) and local_name(child.tag) == "caption":
            return element_text(child)
    return ""


def _expand(rows: Sequence[_SourceRow], copier: _Copier) -> tuple[list[list[Cell]], list[bool]]:
    """Expand ``rowspan`` and ``colspan`` into a grid; returns the rows and their ``thead`` flags.

    A spanning cell is carried into every position it covers as a copy with
    ``is_covered=True``. When two spans overlap, the cell that started earlier keeps the
    position. A row with fewer cells than the grid still receives the cells that a ``rowspan``
    carries into it, with empty cells in the free positions before them. The bookkeeping is
    per column, so its size is bounded by the grid width whatever the span values are.
    """
    grid: list[list[Cell]] = []
    flags: list[bool] = []
    covered_until: dict[int, int] = {}
    covered_cell: dict[int, Cell] = {}
    for row_index, row in enumerate(rows):
        line: list[Cell] = []
        col = 0
        for cell_element in row.cells:
            while covered_until.get(col, 0) > row_index:
                line.append(covered_cell[col])
                col += 1
            cell = _make_cell(cell_element, copier)
            line.append(cell)
            if cell.col_span > 1 or cell.row_span > 1:
                covered = replace(cell, is_covered=True)
                for offset in range(cell.col_span):
                    target = col + offset
                    if covered_until.get(target, 0) <= row_index:
                        covered_until[target] = row_index + cell.row_span
                        covered_cell[target] = covered
            col += 1
        last_registered = max(covered_until, default=-1)
        while col <= last_registered:
            if covered_until.get(col, 0) > row_index:
                line.append(covered_cell[col])
            else:
                line.append(_EMPTY_CELL)
            col += 1
        grid.append(line)
        flags.append(row.in_thead)
    return grid, flags


def parse_table(element: etree._Element) -> Table:
    """Normalize a ``table`` or ``informaltable`` element into a span-expanded :class:`Table`.

    Raises ``ValueError`` for any other kind of node. Nothing is read from the document
    around ``element``, and the result does not reference the source tree.
    """
    tag = element.tag
    if not isinstance(tag, str) or local_name(tag) not in TABLE_ELEMENTS:
        raise ValueError(f"parse_table expects a table or informaltable element, got {tag!r}")
    xml_id = element.get(XML_ID_ATTR) or ""
    label = normalize_attribute(element.get("label") or "")
    caption = _caption(element)
    if _has_cals(element):
        fallback = Cell(
            text=element_text(element), blocks=(), col_span=1, row_span=1, is_header=False
        )
        return Table(xml_id, label, caption, None, ((fallback,),), 1, 1, True)
    rows = _source_rows(element)
    grid, flags = _expand(rows, _Copier())
    width = max((len(line) for line in grid), default=0)
    rows_out = tuple(tuple(line) + (_EMPTY_CELL,) * (width - len(line)) for line in grid)
    first = rows[0].cells if rows else ()
    if any(flags):
        header = tuple(row for row, in_thead in zip(rows_out, flags, strict=True) if in_thead)
    elif first and all(local_name(cell.tag) == "th" for cell in first):
        header = rows_out[:1]
    else:
        header = None
    return Table(xml_id, label, caption, header, rows_out, len(rows_out), width, False)


def header_texts(table: Table) -> list[str] | None:
    """Return the texts of all header cells row by row, or ``None`` when the table has no header."""
    if table.header is None:
        return None
    return [cell.text for row in table.header for cell in row]


def row_texts(row: Sequence[Cell]) -> list[str]:
    """Return the texts of one grid row, covered and padded positions included."""
    return [cell.text for cell in row]
