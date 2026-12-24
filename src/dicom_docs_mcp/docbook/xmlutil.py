"""XML utilities of the DocBook reader: namespaces, the hardened parser, text normalization.

:func:`make_parser` and :func:`open_iterparse` share the hardened options of plan §5.7:
``resolve_entities=False``, ``no_network=True``, ``load_dtd=False``, ``huge_tree=True`` and
``recover=False``. Entities are therefore never expanded (a ``DOCTYPE`` can pull in neither
an external file nor the network) and broken markup raises ``lxml.etree.XMLSyntaxError``.

Elements are matched namespace-aware for DocBook (:data:`DOCBOOK_NS`) and MathML
(:data:`MATHML_NS`) through :func:`is_docbook` and :func:`is_mathml`; table elements are
matched by local name only through :func:`is_table_element`.

Text normalization (decision D16): U+200B, U+200C, U+200D and U+FEFF are removed, NBSP
becomes a space, and whitespace runs are collapsed in prose (:func:`normalize_text`), while
the elements of :data:`VERBATIM_ELEMENTS` keep their whitespace verbatim
(``normalize_text(text, collapse=False)``). :func:`element_text` returns the text of a
subtree with single spaces between block-level children (:data:`BLOCK_ELEMENTS`) and none
between inline nodes.
"""

from __future__ import annotations

import os
import re
from collections.abc import Iterator, Mapping, Sequence
from types import MappingProxyType
from typing import BinaryIO, Final

import lxml.etree as etree

from dicom_docs_mcp.constants import DOCBOOK_NAMESPACE, XML_NAMESPACE
from dicom_docs_mcp.constants import XML_ID_ATTR as XML_ID_ATTR

__all__ = [
    "BLOCK_ELEMENTS",
    "DOCBOOK_NS",
    "MATHML_NS",
    "PARSER_OPTIONS",
    "VERBATIM_ELEMENTS",
    "XML_ID_ATTR",
    "XML_NS",
    "element_text",
    "is_docbook",
    "is_mathml",
    "is_table_element",
    "local_name",
    "make_parser",
    "namespace",
    "normalize_attribute",
    "normalize_text",
    "open_iterparse",
]

DOCBOOK_NS: Final = DOCBOOK_NAMESPACE
"""Alias of :data:`dicom_docs_mcp.constants.DOCBOOK_NAMESPACE`."""

XML_NS: Final = XML_NAMESPACE
"""The XML namespace, which holds ``xml:id``."""

MATHML_NS: Final = "http://www.w3.org/1998/Math/MathML"
"""Namespace of the MathML equations embedded in the DocBook source."""

PARSER_OPTIONS: Final[Mapping[str, bool]] = MappingProxyType(
    {
        "resolve_entities": False,
        "no_network": True,
        "load_dtd": False,
        "huge_tree": True,
        "recover": False,
    }
)
"""Hardened parser options of plan §5.7, shared by :func:`make_parser` and
:func:`open_iterparse`."""

VERBATIM_ELEMENTS: Final[frozenset[str]] = frozenset(
    {"programlisting", "screen", "literallayout", "synopsis"}
)
"""Elements whose whitespace is kept as written (code, screen dumps, layouts)."""

BLOCK_ELEMENTS: Final[frozenset[str]] = frozenset(
    {
        "abstract",
        "address",
        "answer",
        "biblioentry",
        "bibliography",
        "bibliomixed",
        "blockquote",
        "callout",
        "calloutlist",
        "caption",
        "caution",
        "classsynopsis",
        "col",
        "colgroup",
        "colspec",
        "epigraph",
        "entry",
        "entrytbl",
        "equation",
        "example",
        "fieldsynopsis",
        "figure",
        "formalpara",
        "glossary",
        "glossdef",
        "glossentry",
        "glosslist",
        "imageobject",
        "important",
        "informalequation",
        "informalexample",
        "informalfigure",
        "informaltable",
        "itemizedlist",
        "listitem",
        "literallayout",
        "mediaobject",
        "methodsynopsis",
        "note",
        "orderedlist",
        "para",
        "procedure",
        "programlisting",
        "qandadiv",
        "qandaentry",
        "qandaset",
        "question",
        "revhistory",
        "row",
        "screen",
        "sidebar",
        "simpara",
        "spanspec",
        "step",
        "substeps",
        "synopsis",
        "table",
        "task",
        "tbody",
        "td",
        "tfoot",
        "th",
        "thead",
        "title",
        "titleabbrev",
        "tip",
        "tgroup",
        "tr",
        "variablelist",
        "varlistentry",
        "warning",
    }
)
"""Block-level elements of both table models and of the prose: :func:`element_text` puts a
space before and after them."""

_ZERO_WIDTH: Final = re.compile("[\u200b\u200c\u200d\ufeff]")
"""Zero-width characters that are removed from every text node and attribute value."""

_NBSP: Final = "\u00a0"


def local_name(tag: object) -> str:
    """Return the local name of an lxml tag such as ``{uri}name``, or ``""`` for other nodes."""
    if isinstance(tag, str):
        return tag[1:].partition("}")[2] if tag.startswith("{") else tag
    return ""


def namespace(tag: object) -> str:
    """Return the namespace URI of an lxml tag (``""`` for none), or ``""`` for other nodes."""
    if isinstance(tag, str) and tag.startswith("{"):
        return tag[1:].partition("}")[0]
    return ""


def _tag_of(element: object) -> str | None:
    """Return the string tag of ``element``, or ``None`` for comments, PIs and entities."""
    tag = getattr(element, "tag", None)
    return tag if isinstance(tag, str) else None


def _is_in(element: object, ns_uri: str, name: str) -> bool:
    tag = _tag_of(element)
    return tag is not None and tag == f"{{{ns_uri}}}{name}"


def is_docbook(element: etree._Element, name: str) -> bool:
    """Return True when ``element`` is the DocBook element ``name`` (namespace-aware)."""
    return _is_in(element, DOCBOOK_NS, name)


def is_mathml(element: etree._Element, name: str) -> bool:
    """Return True when ``element`` is the MathML element ``name`` (namespace-aware)."""
    return _is_in(element, MATHML_NS, name)


def is_table_element(element: etree._Element, name: str) -> bool:
    """Return True when ``element`` has the local name ``name`` in any namespace.

    The tables of the source use the HTML model; their elements are matched by local name.
    """
    return local_name(_tag_of(element)) == name


def make_parser() -> etree.XMLParser:
    """Return a new hardened ``XMLParser`` (see :data:`PARSER_OPTIONS`).

    Parsers are not thread-safe: every caller creates its own through this factory.
    """
    return etree.XMLParser(**PARSER_OPTIONS)


class _OwnedFile:
    """A binary file that closes itself at end of input or when it is garbage collected."""

    __slots__ = ("_handle",)

    def __init__(self, handle: BinaryIO) -> None:
        self._handle: BinaryIO | None = handle

    def read(self, size: int = -1) -> bytes:
        handle = self._handle
        if handle is None:
            return b""
        data = handle.read(size)
        if not data:
            self.close()
        return data

    def close(self) -> None:
        handle, self._handle = self._handle, None
        if handle is not None:
            handle.close()

    def __del__(self) -> None:
        self.close()


def open_iterparse(
    source: str | os.PathLike[str] | BinaryIO, events: Sequence[str] = ("start", "end")
) -> etree.iterparse:
    """Return an ``lxml.etree.iterparse`` over ``source`` with the hardened options.

    ``source`` is a path or a binary file object. A path is opened in Python (non-ASCII
    paths work) and closed once the document has been read to its end or the iterator is
    dropped; a file object stays under the caller's control, as with ``lxml`` itself.
    Malformed markup raises ``lxml.etree.XMLSyntaxError`` while the events are consumed.
    """
    stream: object = source
    if isinstance(source, str | os.PathLike):
        stream = _OwnedFile(open(source, "rb"))
    return etree.iterparse(stream, events=tuple(events), **PARSER_OPTIONS)


def normalize_text(text: str, collapse: bool = True) -> str:
    """Normalize ``text``: drop zero-width characters, turn NBSP into a space.

    With ``collapse=True`` (prose) whitespace runs become one space and the text is
    stripped. With ``collapse=False`` (the elements of :data:`VERBATIM_ELEMENTS`) only the
    zero-width characters are removed and line endings are normalized to ``\\n``.
    """
    stripped = _ZERO_WIDTH.sub("", text.replace(_NBSP, " "))
    if collapse:
        return " ".join(stripped.split())
    return stripped.replace("\r\n", "\n").replace("\r", "\n")


def normalize_attribute(value: str) -> str:
    """Return ``value`` without zero-width characters, with collapsed and stripped whitespace."""
    return normalize_text(value, collapse=True)


def _is_block(element: etree._Element) -> bool:
    tag = _tag_of(element)
    return tag is not None and local_name(tag) in BLOCK_ELEMENTS


def _separate(parts: list[str]) -> None:
    """Make sure the text collected so far ends with whitespace."""
    if parts and not parts[-1][-1:].isspace():
        parts.append(" ")


def _raw_text(root: etree._Element, separate: bool) -> str:
    """Return the un-normalized text of ``root`` and all its descendants in document order.

    Comments, processing instructions and unresolved entity references contribute nothing
    but their tail text. With ``separate=True`` a space is put before and after every
    block-level child (:data:`BLOCK_ELEMENTS`). The walk is iterative, so arbitrarily deep
    nesting cannot exhaust the interpreter stack.
    """
    parts: list[str] = []
    text = root.text
    if text:
        parts.append(text)
    frames: list[tuple[Iterator[etree._Element], etree._Element | None]] = [(iter(root), None)]
    while frames:
        node = next(frames[-1][0], None)
        if node is None:
            _, owner = frames.pop()
            if owner is not None:
                if separate and _is_block(owner):
                    _separate(parts)
                if owner.tail:
                    parts.append(owner.tail)
            continue
        if isinstance(node.tag, str):
            if separate and _is_block(node):
                _separate(parts)
            if node.text:
                parts.append(node.text)
            frames.append((iter(node), node))
        elif node.tail:
            parts.append(node.tail)
    return "".join(parts)


def element_text(element: etree._Element, collapse: bool = True) -> str:
    """Return the normalized text of ``element`` and every descendant in document order.

    No space is inserted between inline nodes (``Specific<ZWSP>Character<ZWSP>Set`` stays
    one word), block-level children are separated by single spaces. ``collapse=False``
    keeps the whitespace of verbatim elements.
    """
    if not len(element):
        return normalize_text(element.text or "", collapse=collapse)
    return normalize_text(_raw_text(element, separate=collapse), collapse=collapse)
