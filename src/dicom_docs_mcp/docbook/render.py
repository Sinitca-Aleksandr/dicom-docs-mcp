"""DocBook → Markdown renderer (plan §5.7; iteration It4).

:func:`render_inline` gives the inline Markdown of the children of an element, :func:`render_block`
the Markdown of one block and :func:`render_blocks` the Markdown of a block list with a blank
line between the blocks plus the character offset of every ``xml:id`` inside them.
:func:`render_table_markdown` turns a normalized table into a GFM pipe table and
:func:`math_to_text` MathML into linear text.

Elements are dispatched by local name through the public tables :data:`RENDER_INLINE_ELEMENTS`
and :data:`RENDER_BLOCK_ELEMENTS`; anything else is rendered generically by recursing into its
children, so unknown or misplaced markup never raises. References (``xref``, ``olink``) take
their text from a :class:`~dicom_docs_mcp.docbook.links.LinkResolver`; an unresolved reference
renders as ``[ref <id>]``. Prose text is whitespace-collapsed and, unless ``RenderOptions.escape``
is off, ``*``, ``_``, ``|``, ``<`` and backslashes are escaped; the verbatim elements keep
their whitespace unescaped inside fenced code. A paragraph cannot open a Markdown block with
its first characters (``>``, ``- ``, ``1.``, ``#``, a fence), whatever ``escape`` says. A table
rendered as a block carries its caption line (``**Table <label>: <caption>**``) above the pipe
table.
"""

from __future__ import annotations

import html
import re
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from types import MappingProxyType
from typing import Final

import lxml.etree as etree

from dicom_docs_mcp.docbook.links import LinkResolver
from dicom_docs_mcp.docbook.reader import Block
from dicom_docs_mcp.docbook.tables import Cell, Table, parse_table
from dicom_docs_mcp.docbook.xmlutil import (
    MATHML_NS,
    XML_ID_ATTR,
    element_text,
    local_name,
    namespace,
    normalize_attribute,
)

__all__ = [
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


@dataclass(frozen=True)
class RenderOptions:
    """Options of one rendering call; the defaults render every element and escape prose."""

    link_urls: bool = True
    """Render ``link`` and ``ulink`` as ``[text](url)``; when off, only the text is rendered."""

    escape: bool = True
    """Escape ``*``, ``_``, ``|``, ``<`` and backslashes in prose text (never in fenced code)."""

    figure_url: Callable[[str], str | None] | None = None
    """Maps the ``fileref`` of a figure to its URL; ``None`` (or a ``None`` answer) leaves the
    URL out."""


_XLINK_HREF: Final = "{http://www.w3.org/1999/xlink}href"
"""The ``xl:href`` attribute of ``link`` and ``ulink``."""

_MAX_DEPTH: Final = 100
"""Nesting depth from which the renderer stops dispatching and renders plain text, so that
pathological markup cannot exhaust the interpreter stack. The real parts nest at most 16
levels; the deepest dispatch chain costs six interpreter frames per level, so the guard stops
at about 600 of the 1000 frames of the default recursion limit whatever sits below it."""

_MAX_MATH_DEPTH: Final = 32
"""Nesting depth of MathML from which :func:`math_to_text` stops converting and gives the
concatenated text of the subtree. The function recurses on its own, outside the engine, with
two interpreter frames per level; the real parts nest their formulas at most 16 levels
deep."""

_CONTROL: Final = re.compile("[\x00\x01]")
_MARKER: Final = re.compile("\x00([^\x00\x01]*)\x01")
_LEADING: Final = re.compile(r"^(?:\s|\x00[^\x00\x01]*\x01)+")
_TRAILING: Final = re.compile(r"(?:\s|\x00[^\x00\x01]*\x01)+$")
_RUN: Final = re.compile(r"(?:\s|\x00[^\x00\x01]*\x01)(?:\s|\x00[^\x00\x01]*\x01)+")
_ZERO_WIDTH: Final = re.compile("[\u200b\u200c\u200d\ufeff]")
_ESCAPED: Final = re.compile(r"([*_|<\\])")
_BACKTICKS: Final = re.compile(r"`+")
_BACKSLASH_PIPE: Final = re.compile(r"(\\*)\|")
"""A pipe together with the run of backslashes in front of it."""
_BREAKS: Final = re.compile(r"\n+")
_OWN_LINE_BLOCK: Final = re.compile(r"^(?:\x00[^\x00\x01]*\x01)*(?:[-+*] |\d{1,9}[.)] |>|\|)|\n")
"""Matches a rendered block that cannot follow other text on its Markdown line: a list item,
a table row, a quotation or anything that spans several lines (markers of ``xml:id`` values in
front are ignored)."""

_MARKER_PATTERN: Final = r"\x00[^\x00\x01]*\x01"
"""Regular expression of a marker (the brackets are part of the expression)."""

_BLOCK_START: Final = re.compile(
    "^(?P<marks>(?:" + _MARKER_PATTERN + ")*)"
    r"(?:\d{1,9}(?P<delim>[.)])(?=\s|$)"
    r"|(?P<fence>[`~]{3,})"
    r"|(?P<marker>>|[-+*](?=\s|$)|#{1,6}(?=\s|$)|[-*_](?:[ \t]*[-*_]){2,}(?=[ \t]*$)))"
)
"""The first characters of a paragraph when they would open a Markdown block: an ordered-list
marker with its delimiter, a run of three or more backticks or tildes, a quotation, a bullet,
a heading or a thematic break (markers of ``xml:id`` values may stand in front)."""

_ESCAPED_START: Final = re.compile(
    "^(?:(?:" + _MARKER_PATTERN + r")*)\\(?=(?:(?:" + _MARKER_PATTERN + r")*)[>`~#+-])"
)
"""A backslash in front of a paragraph that :func:`_escape_block_start` generated, before the
character it escapes; markers of ``xml:id`` values may stand between the two. Prose escapes
(``\\|``, ``\\*``, ``\\<`` …) do not match: they stay in front of the markers, glued to their
character, as the table code expects of ``\\|``."""

_Handler = Callable[["_Engine", etree._Element], str]


def _tag_of(node: object) -> str | None:
    """Return the string tag of ``node``, or ``None`` for anything that is not an element."""
    tag = getattr(node, "tag", None)
    return tag if isinstance(tag, str) else None


def _markers(text: str) -> str:
    """Return the markers of ``text`` without its other characters."""
    return "".join(match.group(0) for match in _MARKER.finditer(text))


def _has_space(text: str) -> bool:
    return any(character.isspace() for character in text)


def _keep_markers(match: re.Match[str]) -> str:
    return _markers(match.group(0))


def _lstrip(text: str) -> str:
    """Remove leading whitespace; markers stay in front of the first character."""
    return _LEADING.sub(_keep_markers, text)


def _rstrip(text: str) -> str:
    """Remove trailing whitespace and the markers of elements that contribute nothing after."""
    return _TRAILING.sub("", text)


def _trim(text: str) -> str:
    """Return ``text`` without leading and trailing whitespace (markers kept in place)."""
    return _lstrip(_rstrip(text))


def _squeeze_run(match: re.Match[str]) -> str:
    """Replace a run of whitespace and markers by one space in front of the markers."""
    return (" " if _has_space(match.group(0)) else "") + _markers(match.group(0))


def _squeeze(text: str) -> str:
    """Collapse the whitespace runs of an inline string to single spaces.

    Markers are transparent: a space on both sides of a marker collapses to one.
    """
    if "\x00" not in text and "  " not in text and not any(c in text for c in "\n\t\r\f\v"):
        return text
    return _RUN.sub(_squeeze_run, text)


def _tidy(text: str) -> str:
    """Return an inline string with collapsed whitespace, stripped at both ends."""
    return _trim(_squeeze(text))


def _leaf(text: str, escape: bool) -> str:
    """Return one text node of prose.

    Zero-width characters and the two control characters of the markers are removed, NBSP
    becomes a space and whitespace runs become one space (decision D16); a leading or
    trailing space is kept for the join with the neighbours. ``escape`` escapes the Markdown
    characters of the core.
    """
    clean = _CONTROL.sub("", _ZERO_WIDTH.sub("", text))
    core = " ".join(clean.split())
    if not core:
        return " " if clean else ""
    if escape:
        core = _ESCAPED.sub(r"\\\1", core)
    return (" " if clean[0].isspace() else "") + core + (" " if clean[-1].isspace() else "")


def _wrap(text: str, opening: str, closing: str) -> str:
    """Put ``opening`` and ``closing`` around the content of an inline string.

    Whitespace at the edges stays outside the markup. Markers at the edges stay inside, in
    front of the first and behind the last character, so that an offset never points at
    generated markup. Whitespace only gives ``""``.
    """
    lead = ""
    trail = ""
    match = _LEADING.match(text)
    if match:
        head = match.group(0)
        lead = " " if _has_space(head) else ""
        text = _markers(head) + text[match.end() :]
    match = _TRAILING.search(text)
    if match:
        tail = match.group(0)
        trail = " " if _has_space(tail) else ""
        text = text[: match.start()] + _markers(tail)
    if not _rstrip(text):
        return lead
    return lead + opening + text + closing + trail


def _code_span(code: str) -> str:
    """Return ``code`` as a code span whose delimiter is longer than any backtick run inside.

    Without content the result is ``""``: a pair of backticks alone is not a code span.
    """
    if not code:
        return ""
    longest = max((len(run) for run in _BACKTICKS.findall(code)), default=0)
    if code.startswith("`") or code.endswith("`"):
        code = f" {code} "
    return "`" * (longest + 1) + code + "`" * (longest + 1)


def _fence(code: str) -> str:
    """Return ``code`` verbatim in a fenced block whose fence is longer than any backtick run."""
    longest = max((len(run) for run in _BACKTICKS.findall(code)), default=0)
    fence = "`" * max(3, longest + 1)
    return f"{fence}\n{code}\n{fence}"


def _escape_pipe(match: re.Match[str]) -> str:
    """Escape the pipe of ``match`` unless an odd number of backslashes already does."""
    backslashes = match.group(1)
    return match.group(0) if len(backslashes) % 2 else f"{backslashes}\\|"


def _escape_pipes(text: str) -> str:
    """Return ``text`` with every pipe escaped that is not escaped yet (table cells)."""
    return _BACKSLASH_PIPE.sub(_escape_pipe, text)


def _escape_leading_fence(text: str, start: int, fence: str) -> str:
    """Return ``text`` without the fence that its run of backticks or tildes at ``start`` opens.

    A code span with such a delimiter becomes HTML (a backslash in front of it would break
    the span); anything else gets its first character escaped.
    """
    if fence[0] == "`":
        closing = re.compile(r"(?<!`)" + fence + r"(?!`)")
        end = closing.search(text, start + len(fence))
        if end is not None:
            content = text[start + len(fence) : end.start()]
            padded = len(content) > 1 and content[0] == " " and content[-1] == " "
            if padded and content.strip():
                content = content[1:-1]
            code = html.escape(content, quote=False)
            return f"{text[:start]}<code>{code}</code>{text[end.end() :]}"
    return f"{text[:start]}\\{text[start:]}"


def _escape_block_start(text: str) -> str:
    """Return a paragraph whose first characters cannot open a Markdown block.

    ``>``, ``-``, ``+``, ``#`` and a run of three or more tildes get a backslash in front; the
    delimiter of an ordered-list marker ("1." outside a list) is escaped; a code span with a
    delimiter of three or more backticks becomes HTML (:func:`_escape_leading_fence`). The
    escape stands in front of the markers of ``xml:id`` values. Anything that :func:`_leaf`
    escapes already (``*``, ``_``) needs nothing.
    """
    match = _BLOCK_START.match(text)
    if match is None:
        return text
    if match.group("delim") is not None:
        start = match.start("delim")
        return f"{text[:start]}\\{text[start:]}"
    if match.group("fence") is not None:
        return _escape_leading_fence(text, match.end("marks"), match.group("fence") or "")
    return "\\" + text


def _marked(marker: str, text: str) -> str:
    """Return ``marker`` in front of ``text``, behind the block-start escape of ``text``.

    Markers of ``xml:id`` values precede the first character an element contributes; the
    escape that keeps a paragraph from opening a Markdown block is generated markup, so the
    marker goes behind it and an offset never points at it.
    """
    if marker and _ESCAPED_START.match(text):
        return "\\" + marker + text[1:]
    return marker + text


def _quoted_lines(text: str) -> str:
    """Quote every line of ``text``; an empty line becomes ``">"`` so the quote stays one block."""
    return "\n".join("> " + line if line else ">" for line in text.split("\n"))


def _item(body: str, marker: str) -> str:
    """Return ``body`` as one list item: ``marker`` first, the other lines indented below it."""
    first, *rest = body.split("\n")
    pad = " " * len(marker)
    return "\n".join([marker + first, *(pad + line if line else "" for line in rest)])


def _external(text: object) -> str:
    """Return the answer of a resolver or option callable as clean text."""
    if text is None:
        return ""
    if isinstance(text, bytes):
        text = text.decode("utf-8", errors="replace")
    elif not isinstance(text, str):
        text = str(text)
    return _CONTROL.sub("", text).strip()


def _resolve(text: str) -> tuple[str, list[tuple[str, int]]]:
    """Remove the markers of a rendered string.

    Returns the text and its ``(xml_id, offset)`` pairs, the offset counted in the clean text.
    """
    marks: list[tuple[str, int]] = []
    clean: list[str] = []
    length = 0
    start = 0
    for match in _MARKER.finditer(text):
        piece = text[start : match.start()]
        clean.append(piece)
        length += len(piece)
        marks.append((match.group(1), length))
        start = match.end()
    clean.append(text[start:])
    return "".join(clean), marks


# --- MathML ----------------------------------------------------------------------------------

_MATH_NAMES: Final[frozenset[str]] = frozenset(
    {
        "math",
        "mi",
        "mn",
        "mo",
        "ms",
        "mtext",
        "mrow",
        "mfrac",
        "mroot",
        "msqrt",
        "msub",
        "msubsup",
        "msup",
        "mtable",
        "mtd",
        "mtr",
        "mlabeledtr",
        "maction",
        "maligngroup",
        "malignmark",
        "menclose",
        "merror",
        "mfenced",
        "mglyph",
        "mmultiscripts",
        "mover",
        "mpadded",
        "mphantom",
        "mprescripts",
        "msemantics",
        "mspace",
        "mstyle",
        "munder",
        "munderover",
        "semantics",
    }
)
_MATH_SKIPPED: Final[frozenset[str]] = frozenset({"annotation", "annotation-xml"})


def _is_math(element: object) -> bool:
    """Return True for a MathML element: namespace-aware, or by local name without a namespace."""
    tag = _tag_of(element)
    if tag is None:
        return False
    uri = namespace(tag)
    return uri == MATHML_NS or (uri == "" and local_name(tag) in _MATH_NAMES)


def _math_text(text: str | None) -> str:
    """Return a MathML text node: whitespace-only nodes are dropped, as presentation MathML does;
    the control characters of the markers are removed."""
    if not text:
        return ""
    return " ".join(_CONTROL.sub("", _ZERO_WIDTH.sub("", text)).split())


def _math_children(element: etree._Element) -> list[etree._Element]:
    return [
        child
        for child in element
        if isinstance(child.tag, str) and local_name(child.tag) not in _MATH_SKIPPED
    ]


def _math_join(
    element: etree._Element, children: list[etree._Element], converted: list[str]
) -> str:
    """Return the text of ``element``, its converted ``children`` and the tails in order."""
    parts = [_math_text(element.text)]
    index = 0
    for child in element:
        if index < len(children) and child is children[index]:
            parts.append(converted[index])
            index += 1
        parts.append(_math_text(child.tail))
    return "".join(parts)


def _math_flat(element: etree._Element) -> str:
    """Return the text of ``element`` and of every descendant in document order, without
    recursion and without structure (the fallback of the depth guard of :func:`math_to_text`)."""
    parts = [_math_text(element.text)]
    frames: list[tuple[Iterator[etree._Element], str]] = [(iter(element), "")]
    while frames:
        node = next(frames[-1][0], None)
        if node is None:
            parts.append(frames.pop()[1])
        elif isinstance(node.tag, str) and local_name(node.tag) not in _MATH_SKIPPED:
            parts.append(_math_text(node.text))
            frames.append((iter(node), _math_text(node.tail)))
        else:
            parts.append(_math_text(node.tail))
    return "".join(parts)


def math_to_text(element: etree._Element) -> str:
    """Return the linear text of a MathML element.

    ``msub`` gives "a_i", ``msup`` "x^2", ``msubsup`` "x_i^2", ``mfrac`` "(1)/(2)", ``msqrt``
    "sqrt(x+1)" and ``mtable`` its rows joined by "; " (cells by " & "); ``mrow``, ``mtext``,
    ``mi``, ``mn``, ``mo`` and every other element give the concatenated text of their
    descendants, so the DocBook element around an equation is accepted as well. Whitespace-only
    text nodes are dropped and ``annotation`` children are skipped; anything that is not an
    element gives ``""``. Nested deeper than :data:`_MAX_MATH_DEPTH` an element gives the
    concatenated text of its subtree, so that pathological markup cannot exhaust the
    interpreter stack.
    """
    return _math_to_text(element, 0)


def _math_to_text(element: etree._Element, depth: int) -> str:
    """Return :func:`math_to_text` of ``element`` nested ``depth`` levels below the root.

    The children are converted once, whatever shape the element turns out to have.
    """
    tag = _tag_of(element)
    if tag is None:
        return ""
    if depth >= _MAX_MATH_DEPTH:
        return _math_flat(element)
    name = local_name(tag) if _is_math(element) else ""
    if name == "mtable":
        rows = [
            child
            for child in element
            if isinstance(child.tag, str) and local_name(child.tag) in ("mtr", "mlabeledtr")
        ]
        if rows:
            return "; ".join(_math_row(row, depth) for row in rows)
    children = _math_children(element)
    converted = [_math_to_text(child, depth + 1) for child in children]
    count = len(children)
    if name == "mfrac" and count >= 2:
        return "(" + ")/(".join(converted) + ")"
    if name == "msub" and count >= 2:
        return f"{converted[0]}_{converted[1]}"
    if name == "msup" and count >= 2:
        return f"{converted[0]}^{converted[1]}"
    if name == "msubsup" and count >= 3:
        return f"{converted[0]}_{converted[1]}^{converted[2]}"
    if name == "msqrt":
        return f"sqrt({_math_join(element, children, converted)})"
    return _math_join(element, children, converted)


def _math_row(row: etree._Element, depth: int) -> str:
    """Return one ``mtr`` of an ``mtable``: its ``mtd`` cells joined by " & "."""
    cells = [
        child for child in row if isinstance(child.tag, str) and local_name(child.tag) == "mtd"
    ]
    if not cells:
        return _math_to_text(row, depth)
    return " & ".join(_math_to_text(cell, depth + 1) for cell in cells)


class _Engine:
    """One rendering job: the resolver, the options and the book-keeping of the markers.

    With ``track`` on, the rendered strings carry a marker (``\\x00<xml:id>\\x01``) in front of
    the first character of every element that has an ``xml:id``; :meth:`document` turns the
    markers into offsets. The two characters cannot occur in parsed XML (the parser rejects
    them) and are removed from every piece of content that enters the output (text nodes,
    code, MathML text, attributes, ``xml:id`` values, answers of callbacks), so a marker never
    collides with content.
    :attr:`_link_depth` counts the hyperlinks being rendered: Markdown has no nested links, so
    a ``link`` inside a hyperlink is rendered as text only. :attr:`_flat` counts the contexts
    whose blocks are flattened to one line (a table cell, a footnote, a block inside an inline
    element): a quotation marker would be literal text there, so admonitions are not quoted.
    """

    __slots__ = ("_depth", "_flat", "_link_depth", "_options", "_resolver", "_track")

    def __init__(self, resolver: LinkResolver | None, options: RenderOptions, track: bool) -> None:
        self._resolver = resolver
        self._options = options
        self._track = track
        self._depth = 0
        self._link_depth = 0
        self._flat = 0

    @contextmanager
    def _flattened(self) -> Iterator[None]:
        """Mark the rendering inside as flattened to one line (see :attr:`_flat`)."""
        self._flat += 1
        try:
            yield
        finally:
            self._flat -= 1

    def _quoted(self, text: str) -> str:
        """Return ``text`` as a quotation, or unquoted while its lines are being flattened."""
        return text if self._flat else _quoted_lines(text)

    def _marker(self, element: etree._Element) -> str:
        """Return the marker of ``element``: ``""`` without an ``xml:id`` or without tracking."""
        if not self._track:
            return ""
        xml_id = _CONTROL.sub("", element.get(XML_ID_ATTR) or "")
        return f"\x00{xml_id}\x01" if xml_id else ""

    def _leaf(self, text: str, escape: bool = True) -> str:
        return _leaf(text, self._options.escape and escape)

    def _prose(self, text: object) -> str:
        """Return external text as prose: the answer of a resolver, the plain text of a cell."""
        text = _external(text)
        return _tidy(self._leaf(text)) if text else ""

    def _flush(self, run: list[str]) -> list[str]:
        """Return the pending inline run as one paragraph when it has content, and empty it."""
        if not run:
            return []
        text = _tidy("".join(run))
        run.clear()
        return [self._block_start(text)] if text else []

    def _block_start(self, text: str) -> str:
        """Return ``text`` made safe as the first line of a block (:func:`_escape_block_start`).

        Where lines are flattened to one (:attr:`_flat`) nothing parses blocks, and the text
        stays as it is.
        """
        return text if self._flat else _escape_block_start(text)

    # --- inline content ----

    def _inline_children(self, element: etree._Element, plain: bool = False) -> str:
        """Return the inline content of ``element``: text and children joined, not stripped.

        With ``plain`` no child is dispatched and nothing is escaped (the content of a code
        span).
        """
        parts: list[str] = []
        if element.text:
            parts.append(self._leaf(element.text, not plain))
        for child in element:
            if isinstance(child.tag, str):
                parts.append(self._inline_element(child, plain))
            if child.tail:
                parts.append(self._leaf(child.tail, not plain))
        return _squeeze("".join(parts))

    def _inline(self, element: etree._Element, plain: bool = False) -> str:
        return _tidy(self._inline_children(element, plain))

    def _inline_of(self, element: etree._Element) -> str:
        """Return the inline content of ``element`` preceded by the marker of ``element`` itself."""
        text = self._inline(element)
        return self._marker(element) + text if text else ""

    def _inline_element(self, element: etree._Element, plain: bool = False) -> str:
        """Return ``element`` rendered in inline context, with its marker in front."""
        if not isinstance(element.tag, str):
            return ""
        self._depth += 1
        try:
            if self._depth > _MAX_DEPTH:
                out = self._leaf(element_text(element), not plain)
            elif plain:
                out = self._inline_children(element, plain=True)
            else:
                out = self._dispatch_inline(element)
        finally:
            self._depth -= 1
        if out:
            out = self._marker(element) + out
        return out

    def _dispatch_inline(self, element: etree._Element) -> str:
        if _is_math(element):
            return self._prose(math_to_text(element))
        name = local_name(element.tag)
        handler = _INLINE_HANDLERS.get(name)
        if handler is not None:
            return handler(self, element)
        if name in _BLOCK_HANDLERS:
            with self._flattened():
                return _squeeze(self._block(element).replace("\n", " "))
        return self._inline_children(element)

    # --- blocks ----

    def _block(self, block: Block | etree._Element) -> str:
        """Return ``block`` (a :class:`Block` or an element) as Markdown, marker included.

        An inline element in block position is rendered as one paragraph with its markup.
        """
        element = block.element if isinstance(block, Block) else block
        tag = _tag_of(element)
        if tag is None:
            return ""
        name = local_name(tag)
        self._depth += 1
        try:
            if self._depth > _MAX_DEPTH:
                out = self._prose(element_text(element))
            elif _is_math(element):
                out = self._prose(math_to_text(element))
            elif name in _BLOCK_HANDLERS:
                out = _BLOCK_HANDLERS[name](self, element)
            elif name in _INLINE_HANDLERS:
                out = _tidy(_INLINE_HANDLERS[name](self, element))
            else:
                out = self._container(element)
        finally:
            self._depth -= 1
        out = _trim(out)
        return _marked(self._marker(element), out) if out else ""

    def _place(self, run: list[str], blocks: list[str], child: etree._Element) -> None:
        """Put a block-level child after the pending inline run.

        A block that renders to nothing (dropped, or without content) leaves the run alone,
        so the text around it stays one paragraph.
        """
        text = self._block(child)
        if text:
            blocks.extend(self._flush(run))
            blocks.append(text)

    def _flow(self, element: etree._Element, skip: frozenset[str] = frozenset()) -> list[str]:
        """Return the content of ``element`` as blocks in document order.

        Runs of inline nodes (text, inline elements, unknown elements) become paragraphs;
        child blocks named in :data:`RENDER_BLOCK_ELEMENTS` become blocks of their own;
        children whose local name is in ``skip`` are left out (a parent handles them itself).
        """
        blocks: list[str] = []
        run: list[str] = []
        if element.text:
            run.append(self._leaf(element.text))
        for child in element:
            if isinstance(child.tag, str) and local_name(child.tag) not in skip:
                if local_name(child.tag) in _BLOCK_HANDLERS:
                    self._place(run, blocks, child)
                else:
                    run.append(self._inline_element(child))
            if child.tail:
                run.append(self._leaf(child.tail))
        blocks.extend(self._flush(run))
        return blocks

    def _flow_of(self, element: etree._Element, skip: frozenset[str] = frozenset()) -> list[str]:
        """Return :meth:`_flow` of ``element`` with the marker of ``element`` on the first block."""
        blocks = self._flow(element, skip)
        if blocks:
            blocks[0] = _marked(self._marker(element), blocks[0])
        return blocks

    def _container(self, element: etree._Element) -> str:
        """Return a generic container: its content as blocks separated by blank lines."""
        return "\n\n".join(self._flow_of(element))

    def _list(
        self,
        element: etree._Element,
        marker: Callable[[int], str],
        items: frozenset[str],
        separator: str = "\n",
    ) -> str:
        """Return a list: every child named in ``items`` becomes an item with ``marker(n)``.

        Consecutive items are joined by ``separator``; anything else in the element (a title,
        other blocks, loose inline content) becomes a block separated by a blank line.
        """
        pieces: list[tuple[str, bool]] = []
        run: list[str] = []
        number = 0
        if element.text:
            run.append(self._leaf(element.text))
        for child in element:
            if isinstance(child.tag, str):
                name = local_name(child.tag)
                if name in items:
                    pieces.extend((text, False) for text in self._flush(run))
                    body = self._block(child)
                    if body:
                        number += 1
                        pieces.append((_item(body, marker(number)), True))
                elif name in _BLOCK_HANDLERS:
                    text = self._block(child)
                    if text:
                        pieces.extend((loose, False) for loose in self._flush(run))
                        pieces.append((text, False))
                else:
                    run.append(self._inline_element(child))
            if child.tail:
                run.append(self._leaf(child.tail))
        pieces.extend((text, False) for text in self._flush(run))
        joined = ""
        previous_item = False
        for piece, is_item in pieces:
            if joined:
                joined += separator if is_item and previous_item else "\n\n"
            joined += piece
            previous_item = is_item
        return joined

    def _entry(self, element: etree._Element, term_name: str, definition_name: str) -> str:
        """Return a ``varlistentry`` or ``glossentry``: ``**term** — definition``."""
        terms: list[str] = []
        definitions: list[str] = []
        others: list[str] = []
        run: list[str] = []
        if element.text:
            run.append(self._leaf(element.text))
        for child in element:
            if isinstance(child.tag, str):
                name = local_name(child.tag)
                if name == term_name:
                    term = self._inline_of(child)
                    if term:
                        terms.append(term)
                elif name == definition_name:
                    blocks = self._flow(child)
                    if blocks:
                        blocks[0] = _marked(self._marker(child), blocks[0])
                    definitions.extend(blocks)
                elif name in _BLOCK_HANDLERS:
                    self._place(run, others, child)
                else:
                    run.append(self._inline_element(child))
            if child.tail:
                run.append(self._leaf(child.tail))
        others.extend(self._flush(run))
        if terms:
            head = f"**{' / '.join(terms)}**"
            if definitions:
                definitions[0] = f"{head} — {definitions[0]}"
            else:
                definitions = [head]
        return "\n\n".join([*definitions, *others])

    def _cell(self, cell: Cell) -> str:
        """Return the Markdown of one table cell: its blocks joined by blank lines."""
        if not cell.blocks:
            return self._prose(cell.text)
        with self._flattened():
            return "\n\n".join(text for text in (self._block(b) for b in cell.blocks) if text)

    def _cell_text(self, cell: Cell) -> str:
        """Return a table cell on one line: pipes escaped, line breaks as ``<br>``."""
        text = _escape_pipes(_trim(self._cell(cell)))
        return _BREAKS.sub("<br>", text)

    def _caption_line(self, table: Table) -> str:
        """Return the caption line of ``table``: ``**Table <label>: <caption>**``, without the
        ``Table <label>: `` part when there is no label; ``""`` without a caption."""
        caption = self._prose(table.caption)
        if not caption:
            return ""
        label = self._prose(table.label)
        return f"**{_labelled('Table', label, caption) if label else caption}**"

    def _table(
        self,
        table: Table,
        header: Sequence[Sequence[str]] | None,
        include_caption: bool = False,
    ) -> str:
        """Return ``table`` as a GFM pipe table; ``header`` replaces the header cells when given.

        With ``include_caption`` the caption line (:meth:`_caption_line`) stands above the pipe
        table. The plain text of a CALS fallback already contains the caption and gets no line.
        """
        if table.has_cals:
            return self._prose(table.rows[0][0].text) if table.rows else ""
        if not table.rows or table.n_cols == 0:
            return ""
        width = table.n_cols
        own = {id(row) for row in table.header or ()}
        body = [row for row in table.rows if id(row) not in own]
        head: list[list[str]] | None = None
        if header:
            head = [_fit([self._prose(cell) for cell in row], width) for row in header]
        elif table.header:
            head = [_fit([self._cell_text(cell) for cell in row], width) for row in table.header]
        elif body:
            head = [_fit([self._cell_text(cell) for cell in body[0]], width)]
            body = body[1:]
        if head is None:
            return ""
        lines = ["| " + " | ".join(_merged(head)) + " |", "| " + " | ".join(["---"] * width) + " |"]
        for row in body:
            cells = _fit([self._cell_text(cell) for cell in row], width)
            lines.append("| " + " | ".join(cells) + " |")
        caption = self._caption_line(table) if include_caption else ""
        text = "\n".join(lines)
        return f"{caption}\n\n{text}" if caption else text

    def document(self, blocks: Iterable[Block | etree._Element]) -> tuple[str, dict[str, int]]:
        """Return the Markdown of ``blocks`` and the offset of every ``xml:id`` inside them.

        Blocks are separated by one blank line; consecutive ``biblioentry`` blocks form a
        compact list with one entry per line.
        """
        chunks: list[str] = []
        offsets: dict[str, int] = {}
        length = 0
        previous = ""
        for block in blocks:
            clean, marks = _resolve(self._block(block))
            if not clean:
                continue
            name = block.local_name if isinstance(block, Block) else local_name(_tag_of(block))
            separator = "\n" if name == previous == "biblioentry" else "\n\n"
            start = length + (len(separator) if chunks else 0)
            for xml_id, offset in marks:
                offsets.setdefault(xml_id, start + offset)
            if chunks:
                chunks.append(separator)
            chunks.append(clean)
            length = start + len(clean)
            previous = name
        return "".join(chunks), offsets


def _fit(cells: list[str], width: int) -> list[str]:
    """Return ``cells`` with exactly ``width`` entries (padded with empty cells)."""
    return cells[:width] + [""] * (width - len(cells))


def _merged(rows: list[list[str]]) -> list[str]:
    """Return several header rows as one: the differing texts of a column are joined by spaces."""
    if len(rows) == 1:
        return rows[0]
    merged: list[str] = []
    for column in zip(*rows, strict=True):
        texts: list[str] = []
        for text in column:
            if text and (not texts or texts[-1] != text):
                texts.append(text)
        merged.append(" ".join(texts))
    return merged


# --- inline elements -------------------------------------------------------------------------


def _pass(engine: _Engine, element: etree._Element) -> str:
    return engine._inline_children(element)


def _emphasis(engine: _Engine, element: etree._Element) -> str:
    """Return an ``emphasis``: bold with ``role="bold"``, otherwise italic."""
    bold = "bold" in normalize_attribute(element.get("role") or "").split()
    mark = "**" if bold else "*"
    return _wrap(engine._inline_children(element), mark, mark)


def _code(engine: _Engine, element: etree._Element) -> str:
    """Return a code-like element as a code span.

    Without content the result is ``""``; whitespace alone gives one space, so that the words
    on both sides stay apart (as an empty ``emphasis`` does).
    """
    content = engine._inline_children(element, plain=True)
    text = _tidy(content)
    if text:
        return _code_span(text)
    return " " if _has_space(content) else ""


def _attribute(value: str | None) -> str:
    """Return an attribute value normalized and without the control characters of the markers
    (for attributes whose text reaches the output)."""
    return _CONTROL.sub("", normalize_attribute(value or ""))


def _xref(engine: _Engine, element: etree._Element) -> str:
    """Return an ``xref``: the resolver's text, else ``[ref <linkend>]``."""
    linkend = _attribute(element.get("linkend"))
    text = ""
    if engine._resolver is not None and linkend:
        text = engine._prose(engine._resolver.resolve_xref(linkend, element.get("xrefstyle")))
    return text or (f"[ref {linkend}]" if linkend else "[ref]")


def _olink(engine: _Engine, element: etree._Element) -> str:
    """Return an ``olink``: the resolver's text, else ``[ref <targetdoc>#<targetptr>]``."""
    targetdoc = _attribute(element.get("targetdoc"))
    targetptr = _attribute(element.get("targetptr"))
    text = ""
    if engine._resolver is not None:
        text = engine._prose(
            engine._resolver.resolve_olink(targetdoc, targetptr, element.get("xrefstyle"))
        )
    return text or f"[ref {targetdoc}#{targetptr}]"


def _url(engine: _Engine, element: etree._Element) -> str | None:
    """Return the URL of a ``link`` or ``ulink``.

    It comes from the resolver, else from ``xl:href`` or ``url``; ``None`` when the option
    ``link_urls`` is off.
    """
    if not engine._options.link_urls:
        return None
    url = ""
    linkend = _attribute(element.get("linkend"))
    if linkend and engine._resolver is not None:
        url = _external(engine._resolver.resolve_link(linkend))
    if not url:
        href = element.get(_XLINK_HREF) or element.get("url")
        url = _attribute(href) if href else ""
    return url or None


def _url_target(url: str) -> str:
    """Return the destination of a link; spaces or parentheses need the ``<url>`` form."""
    if any(character.isspace() or character in "()<>" for character in url):
        return f"<{url}>"
    return url


def _hyperlink(engine: _Engine, element: etree._Element, url: str | None) -> str:
    """Return a ``link``/``ulink`` as ``[text](url)``; without a URL only its text.

    While a hyperlink is being rendered, links inside it are text only: Markdown cannot nest
    links (``engine._link_depth``).
    """
    if url is not None:
        engine._link_depth += 1
    try:
        content = engine._inline_children(element)
        if url is None:
            return content
        text = engine._inline(element)
        if not text:
            return f"[{url}]({_url_target(url)})"
        return _wrap(content, "[", f"]({_url_target(url)})")
    finally:
        if url is not None:
            engine._link_depth -= 1


def _link(engine: _Engine, element: etree._Element) -> str:
    """Return a ``link`` or ``ulink``; inside another hyperlink only its text."""
    return _hyperlink(engine, element, None if engine._link_depth else _url(engine, element))


def _footnote(engine: _Engine, element: etree._Element) -> str:
    """Return a ``footnote`` inline: `` (Footnote: …)``, its blocks on one line."""
    with engine._flattened():
        text = " ".join(engine._flow_of(element))
    return f" (Footnote: {text})" if text else ""


def _superscript(engine: _Engine, element: etree._Element) -> str:
    return _wrap(engine._inline_children(element), "<sup>", "</sup>")


def _subscript(engine: _Engine, element: etree._Element) -> str:
    return _wrap(engine._inline_children(element), "<sub>", "</sub>")


def _quote(engine: _Engine, element: etree._Element) -> str:
    return _wrap(engine._inline_children(element), "\u201c", "\u201d")


_TRADEMARKS: Final[Mapping[str, str]] = MappingProxyType(
    {"copyright": "\u00a9", "registered": "\u00ae", "service": "\u2120", "trade": "\u2122"}
)


def _trademark(engine: _Engine, element: etree._Element) -> str:
    """Return a ``trademark``: its text followed by the symbol of its ``class``, when known."""
    symbol = _TRADEMARKS.get(normalize_attribute(element.get("class") or ""), "")
    content = engine._inline_children(element)
    if not symbol:
        return content
    return _wrap(content, "", symbol) if _rstrip(content) else symbol


def _email(engine: _Engine, element: etree._Element) -> str:
    """Return an ``email`` as a ``mailto:`` link, or as its text inside another hyperlink."""
    text = engine._inline(element, plain=True)
    if text and engine._options.link_urls and not engine._link_depth:
        return f"[{text}](mailto:{text})"
    return text


def _uri(engine: _Engine, element: etree._Element) -> str:
    return engine._inline(element)


def _image(engine: _Engine, element: etree._Element) -> str:
    return "[image]"


def _space(engine: _Engine, element: etree._Element) -> str:
    return " "


# --- blocks ----------------------------------------------------------------------------------


def _container(engine: _Engine, element: etree._Element) -> str:
    return engine._container(element)


def _bold_line(engine: _Engine, element: etree._Element) -> str:
    """Return a ``title``, ``term`` or ``glossterm`` in bold."""
    text = engine._inline_of(element)
    return f"**{text}**" if text else ""


def _dropped(engine: _Engine, element: etree._Element) -> str:
    return ""


def _verbatim(engine: _Engine, element: etree._Element) -> str:
    """Return a verbatim element as fenced code: whitespace kept, nothing escaped or rendered.

    Only the two control characters of the markers are removed.
    """
    code = _CONTROL.sub("", element_text(element, collapse=False)).strip("\n")
    return _fence(code.rstrip()) if code.strip() else ""


_LISTITEM: Final = frozenset({"listitem"})
_STEP: Final = frozenset({"step"})
_VARLISTENTRY: Final = frozenset({"varlistentry"})
_BIBLIOENTRY: Final = frozenset({"biblioentry"})
_SKIP_TITLE: Final = frozenset({"title"})
_SKIP_CAPTION: Final = frozenset({"caption"})
_SKIP_FIGURE: Final = frozenset(
    {"title", "imageobject", "videoobject", "audioobject", "textobject", "imageobjectco"}
)
"""Direct children of a figure that the flow leaves out: the ``title`` (it stands in the figure
line) and the media objects themselves, which carry an image instead of text. A ``caption``
below a ``mediaobject`` is text of the document and is rendered."""


def _bullet(number: int) -> str:
    return "- "


def _arabic(number: int) -> str:
    return f"{number}. "


def _none(number: int) -> str:
    return ""


def _alpha(number: int) -> str:
    letters = ""
    while number > 0:
        number, rest = divmod(number - 1, 26)
        letters = chr(97 + rest) + letters
    return letters


def _roman(number: int) -> str:
    """Return ``number`` (≥ 1) in lower-case Roman numerals."""
    values = (1000, 900, 500, 400, 100, 90, 50, 40, 10, 9, 5, 4, 1)
    numerals = ("m", "cm", "d", "cd", "c", "xc", "l", "xl", "x", "ix", "v", "iv", "i")
    text = ""
    for value, numeral in zip(values, numerals, strict=True):
        while number >= value:
            text += numeral
            number -= value
    return text


def _ordered(numeration: str) -> Callable[[int], str]:
    """Return the item marker of an ``orderedlist`` ``numeration``; unknown values give arabic."""
    if numeration == "loweralpha":
        return lambda number: f"{_alpha(number)}. "
    if numeration == "upperalpha":
        return lambda number: f"{_alpha(number).upper()}. "
    if numeration == "lowerroman":
        return lambda number: f"{_roman(number)}. "
    if numeration == "upperroman":
        return lambda number: f"{_roman(number).upper()}. "
    return _arabic


def _numeration(element: etree._Element) -> str:
    """Return the ``numeration`` of an ``orderedlist``: its own, else the nearest ancestor's."""
    node: etree._Element | None = element
    while node is not None:
        value = node.get("numeration")
        if value:
            return normalize_attribute(value).lower()
        node = node.getparent()
    return "arabic"


def _itemizedlist(engine: _Engine, element: etree._Element) -> str:
    return engine._list(element, _bullet, _LISTITEM)


def _orderedlist(engine: _Engine, element: etree._Element) -> str:
    """Return an ``orderedlist``: "1. " items in one Markdown list; lettered or roman numerations
    give one paragraph per item, since Markdown has no marker for them."""
    marker = _ordered(_numeration(element))
    return engine._list(element, marker, _LISTITEM, "\n" if marker is _arabic else "\n\n")


def _variablelist(engine: _Engine, element: etree._Element) -> str:
    return engine._list(element, _none, _VARLISTENTRY, "\n\n")


def _varlistentry(engine: _Engine, element: etree._Element) -> str:
    return engine._entry(element, "term", "listitem")


def _glossentry(engine: _Engine, element: etree._Element) -> str:
    return engine._entry(element, "glossterm", "glossdef")


def _procedure(engine: _Engine, element: etree._Element) -> str:
    return engine._list(element, _arabic, _STEP)


def _sentences(pieces: Iterable[str]) -> str:
    """Join the parts of a bibliographic entry.

    The parts are joined by ". " unless the previous one already ends with punctuation.
    """
    text = ""
    for piece in pieces:
        if not piece:
            continue
        if not text:
            text = piece
        elif text[-1] in ".,;:":
            text += " " + piece
        else:
            text += ". " + piece
    return text


def _biblioentry(engine: _Engine, element: etree._Element) -> str:
    """Return a ``biblioentry`` on one line: the text of its children joined as sentences."""
    pieces: list[str] = []
    if element.text:
        pieces.append(engine._prose(element.text))
    for child in element:
        if isinstance(child.tag, str) and local_name(child.tag) != "info":
            pieces.append(engine._inline_of(child))
    return engine._block_start(_sentences(pieces))


def _bibliography(engine: _Engine, element: etree._Element) -> str:
    """Return a ``bibliography`` or ``bibliodiv``: a title, then one entry per line."""
    return engine._list(element, _none, _BIBLIOENTRY)


def _admonition(engine: _Engine, element: etree._Element, kind: str) -> str:
    """Return an admonition as a quotation: ``> **<Kind>:** …`` with every line quoted.

    Where the lines are flattened to one (:meth:`_Engine._flattened`: a table cell) the heading
    ``**<Kind>:**`` stays and the quotation marker is left out. The first block follows the
    heading on the same line, unless it cannot share a Markdown line with it
    (:data:`_OWN_LINE_BLOCK`: a list, a table, fenced code); then it starts on a quoted line
    of its own.
    """
    title = _title(engine, element)
    heading = f"**{kind} ({title}):**" if title else f"**{kind}:**"
    blocks = engine._flow(element, _SKIP_TITLE)
    if blocks and not _OWN_LINE_BLOCK.search(blocks[0]):
        heading += " " + blocks[0]
        blocks = blocks[1:]
    return engine._quoted("\n\n".join([heading, *blocks]))


def _note(engine: _Engine, element: etree._Element) -> str:
    return _admonition(engine, element, "Note")


def _tip(engine: _Engine, element: etree._Element) -> str:
    return _admonition(engine, element, "Tip")


def _important(engine: _Engine, element: etree._Element) -> str:
    return _admonition(engine, element, "Important")


def _warning(engine: _Engine, element: etree._Element) -> str:
    return _admonition(engine, element, "Warning")


def _caution(engine: _Engine, element: etree._Element) -> str:
    return _admonition(engine, element, "Caution")


def _title(engine: _Engine, element: etree._Element) -> str:
    """Return the inline text of the first direct ``title`` child of ``element``, else ``""``."""
    for child in element:
        if isinstance(child.tag, str) and local_name(child.tag) == "title":
            return engine._inline(child)
    return ""


def _labelled(kind: str, label: str, title: str) -> str:
    """Return ``"<Kind> <label>: <title>"`` with the parts that exist."""
    caption = kind + (f" {label}" if label else "")
    return caption + (f": {title}" if title else "")


def _caption(engine: _Engine, element: etree._Element, kind: str) -> str:
    """Return ``"<Kind> <label>: <title>"`` with the parts that exist, else ``""``."""
    label = _attribute(element.get("label"))
    title = _title(engine, element)
    if not label and not title:
        return ""
    return _labelled(kind, label, title)


def _example(engine: _Engine, element: etree._Element) -> str:
    caption = _caption(engine, element, "Example")
    blocks = engine._flow(element, _SKIP_TITLE)
    if caption:
        blocks.insert(0, f"**{caption}**")
    return "\n\n".join(blocks)


def _fileref(element: etree._Element) -> str:
    """Return the ``fileref`` of the first ``imagedata`` below ``element``, else ``""``."""
    for node in element.iter():
        if isinstance(node.tag, str) and local_name(node.tag) == "imagedata":
            return normalize_attribute(node.get("fileref") or "")
    return ""


def _figure(engine: _Engine, element: etree._Element) -> str:
    """Return a figure: ``**Figure <label>: <title>** (<url>)`` (or ``[image] (<url>)`` without
    label and title), followed by the remaining content (a caption of the media object,
    descriptions)."""
    url = ""
    fileref = _fileref(element)
    if fileref and engine._options.figure_url is not None:
        url = _external(engine._options.figure_url(fileref))
    suffix = f" ({url})" if url else ""
    caption = _caption(engine, element, "Figure")
    if caption:
        line = f"**{caption}**{suffix}"
    elif url or fileref:
        line = f"[image]{suffix}"
    else:
        line = ""
    blocks = [line] if line else []
    blocks.extend(engine._flow(element, _SKIP_FIGURE))
    return "\n\n".join(blocks)


def _table(engine: _Engine, element: etree._Element) -> str:
    """Return a ``table`` or ``informaltable`` block: its caption line above the pipe table.

    A table without a single row has no grid to write; whatever else it holds is rendered as
    flowing content below the caption line, so that no text is lost.
    """
    table = parse_table(element)
    if table.rows:
        return engine._table(table, None, include_caption=True)
    caption = engine._caption_line(table)
    blocks = engine._flow(element, _SKIP_CAPTION)
    return "\n\n".join([caption, *blocks] if caption else blocks)


# --- dispatch tables -------------------------------------------------------------------------


_INLINE_HANDLERS: Final[Mapping[str, _Handler]] = MappingProxyType(
    {
        "emphasis": _emphasis,
        "literal": _code,
        "code": _code,
        "guilabel": _code,
        "replaceable": _code,
        "option": _code,
        "parameter": _code,
        "sgmltag": _code,
        "filename": _code,
        "command": _code,
        "computeroutput": _code,
        "xref": _xref,
        "olink": _olink,
        "link": _link,
        "ulink": _link,
        "footnote": _footnote,
        "superscript": _superscript,
        "subscript": _subscript,
        "phrase": _pass,
        "quote": _quote,
        "trademark": _trademark,
        "email": _email,
        "uri": _uri,
        "inlinemediaobject": _image,
        "abbrev": _pass,
        "acronym": _pass,
        "foreignphrase": _pass,
        "sp": _space,
    }
)

_BLOCK_HANDLERS: Final[Mapping[str, _Handler]] = MappingProxyType(
    {
        "para": _container,
        "itemizedlist": _itemizedlist,
        "orderedlist": _orderedlist,
        "listitem": _container,
        "variablelist": _variablelist,
        "varlistentry": _varlistentry,
        "term": _bold_line,
        "note": _note,
        "tip": _tip,
        "important": _important,
        "warning": _warning,
        "caution": _caution,
        "example": _example,
        "figure": _figure,
        "informalfigure": _figure,
        "programlisting": _verbatim,
        "screen": _verbatim,
        "literallayout": _verbatim,
        "synopsis": _verbatim,
        "glossentry": _glossentry,
        "glossdef": _container,
        "glossterm": _bold_line,
        "procedure": _procedure,
        "step": _container,
        "substeps": _procedure,
        "table": _table,
        "informaltable": _table,
        "bibliography": _bibliography,
        "bibliodiv": _bibliography,
        "biblioentry": _biblioentry,
        "sidebar": _container,
        "abstract": _container,
        "title": _bold_line,
        "titleabbrev": _dropped,
        "remark": _dropped,
        "comment": _dropped,
        "indexterm": _dropped,
        "anchor": _dropped,
    }
)

RENDER_INLINE_ELEMENTS: Final[frozenset[str]] = frozenset(_INLINE_HANDLERS)
"""Inline elements the renderer handles explicitly (dispatched by local name); everything else
is rendered as the concatenated text of its descendants."""

RENDER_BLOCK_ELEMENTS: Final[frozenset[str]] = frozenset(_BLOCK_HANDLERS)
"""Block elements the renderer handles explicitly (dispatched by local name), dropped ones
included; everything else is rendered as a generic container of its children. This is not the
block-level text set of :mod:`dicom_docs_mcp.docbook.xmlutil`
(:data:`dicom_docs_mcp.docbook.xmlutil.BLOCK_ELEMENTS`), which has another purpose."""


# --- public functions ------------------------------------------------------------------------


def _options(options: RenderOptions | None) -> RenderOptions:
    return RenderOptions() if options is None else options


def render_inline(
    element: etree._Element,
    resolver: LinkResolver | None = None,
    options: RenderOptions | None = None,
) -> str:
    """Return the inline Markdown of the children of ``element`` (collapsed, stripped).

    Inline children keep their markup, block children are flattened to text. ``resolver``
    supplies the text of references; without one, references render as ``[ref <id>]``.
    Anything that is not an element gives ``""``.
    """
    if _tag_of(element) is None:
        return ""
    return _Engine(resolver, _options(options), track=False)._inline(element)


def render_block(
    block: Block | etree._Element,
    resolver: LinkResolver | None = None,
    options: RenderOptions | None = None,
) -> str:
    """Return the Markdown of one block (a :class:`Block` or an element).

    An inline element in block position renders as a paragraph; a block inside an inline
    element is flattened. Anything that is neither a ``Block`` nor an element gives ``""``.
    """
    return _Engine(resolver, _options(options), track=False)._block(block)


def render_blocks(
    blocks: Iterable[Block | etree._Element],
    resolver: LinkResolver | None = None,
    options: RenderOptions | None = None,
) -> tuple[str, dict[str, int]]:
    """Return the Markdown of ``blocks`` (a blank line between them) and ``{xml_id: char_offset}``.

    The offset is that of the first character an element with an ``xml:id`` contributes to the
    Markdown, for every such element that starts a block or sits inside one; elements that
    contribute nothing (dropped or empty) have no entry and a repeated id keeps its first
    offset. Blocks that render to nothing are left out.
    """
    return _Engine(resolver, _options(options), track=True).document(blocks)


def render_table_markdown(
    table: Table,
    *,
    header: Sequence[Sequence[str]] | None = None,
    resolver: LinkResolver | None = None,
    options: RenderOptions | None = None,
    include_caption: bool = False,
) -> str:
    """Return ``table`` as a GFM pipe table.

    The header is ``header`` when given, else the table's own (several header rows are merged
    into one), else the first grid row. Pipes in cells are escaped as ``\\|``, line breaks
    become ``<br>``, and carried cells repeat their text. With ``include_caption`` the caption
    line ``**Table <label>: <caption>**`` stands above the pipe table (without ``Table <label>:
    `` when the table has no label; no line without a caption). A CALS fallback table gives its
    plain text; a table without rows or columns gives ``""``. ``resolver`` and ``options``
    reach the cell content (``render_cell``).
    """
    engine = _Engine(resolver, _options(options), track=False)
    return engine._table(table, header, include_caption)


def render_cell(
    cell: Cell,
    resolver: LinkResolver | None = None,
    options: RenderOptions | None = None,
) -> str:
    """Return the Markdown of one table cell: its blocks joined by blank lines (``description_md``
    of plan §5.7), or the plain text of a cell without blocks."""
    return _Engine(resolver, _options(options), track=False)._cell(cell)
