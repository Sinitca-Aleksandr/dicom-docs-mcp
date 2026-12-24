"""Reference formatting of the DocBook source (plan §5.7, "Rendered references").

``xref`` and ``olink`` elements carry no text of their own: the renderer asks a
:class:`LinkResolver` for the text of the target. :func:`parse_xrefstyle`, :func:`format_xref`
and :func:`format_olink` are the pure rules that turn the kind, label and title of a target
into that text; the resolver of the extractor reuses them. :class:`StaticLinkResolver` answers
from fixed mappings (tests, throw-away runs).

``label`` and ``labelnumber`` alone give "Section C.7.6.2", "Table C.7-10", "Figure 10-1"
(:data:`KIND_PREFIXES` and the label; ``nopage`` means the same); ``title`` gives the target
title; ``label quotedtitle`` gives "Table 8.8-1 “<title>”"; ``labelnumber quotedtitle`` gives
"8.8-1 “<title>”" without the prefix; ``label title`` gives "Table C.7-10 <title>" and
``labelnumber title`` "8.8-1 <title>". ``nopage`` and ``docname`` only modify a style and are
dropped, ``template:`` styles are treated as ``label``, unknown parts are ignored. An ``olink``
puts its ``targetdoc`` first: "PS3.3 Section A.3" (``labelnumber``) or "PS3.3 A.3 <title>"
(``title``, without the kind prefix). A target without label and title (the ``note_*``,
``biblio_*`` and ``glossentry_*`` ids of the source) is named by its kind: "note",
"bibliography entry", "glossary entry", else "reference".
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Final, Protocol, runtime_checkable

from dicom_docs_mcp.docbook.xmlutil import normalize_text

__all__ = [
    "KIND_PREFIXES",
    "LinkResolver",
    "StaticLinkResolver",
    "format_olink",
    "format_xref",
    "parse_xrefstyle",
]

KIND_PREFIXES: Final[Mapping[str, str]] = MappingProxyType(
    {
        "chapter": "Chapter",
        "equation": "Equation",
        "example": "Example",
        "figure": "Figure",
        "section": "Section",
        "table": "Table",
    }
)
"""Words put before the label of the known kinds; every other kind has ``""`` (label only)."""

_LABEL: Final = "label"
_LABELNUMBER: Final = "labelnumber"
_TITLE: Final = "title"
_QUOTEDTITLE: Final = "quotedtitle"
_CONTENT_PARTS: Final[frozenset[str]] = frozenset({_LABEL, _LABELNUMBER, _TITLE, _QUOTEDTITLE})
"""Parts of an ``xrefstyle`` that contribute text; ``nopage`` and ``docname`` only modify."""

_KIND_WORDS: Final[Mapping[str, str]] = MappingProxyType(
    {"biblioentry": "bibliography entry", "glossentry": "glossary entry", "note": "note"}
)
"""Names for targets of which neither a label nor a title is known, by anchor kind."""

_REFERENCE: Final = "reference"
"""Names a target without label, title and entry in :data:`_KIND_WORDS`."""

_ALIASES: Final[Mapping[str, str]] = MappingProxyType({"labelnum": _LABELNUMBER})
"""Spellings of the source that mean the same as the official part name."""

_STYLE_KEYWORDS: Final[frozenset[str]] = frozenset({"select", "template"})
_DEFAULT_PARTS: Final[tuple[str, ...]] = (_LABEL,)
_STYLE_SEPARATORS: Final = re.compile(r"[\s,]+")
_QUOTES: Final = "\u201c\u201d"


def parse_xrefstyle(style: str | None) -> tuple[str, ...]:
    """Return the content parts of an ``xrefstyle``: ``label``, ``labelnumber``, ``title``
    and ``quotedtitle`` in the order of the style.

    ``None``, an empty value and ``template:`` styles mean ``("label",)``. The style is read
    case-insensitively, with or without the ``select:`` prefix and with or without spaces
    around the colon; ``labelnum`` is ``labelnumber``. The modifiers ``nopage`` (no page
    number) and ``docname`` (the document name, which an ``olink`` already carries as its
    ``targetdoc``) and unknown parts are dropped; a style without a content part is
    ``("label",)`` as well.
    """
    text = style.strip() if style else ""
    keyword, colon, rest = text.partition(":")
    keyword = keyword.strip().lower()
    if colon and keyword in _STYLE_KEYWORDS:
        if keyword == "template":
            return _DEFAULT_PARTS
    else:
        rest = text
    parts: list[str] = []
    for part in _STYLE_SEPARATORS.split(rest.lower()):
        part = _ALIASES.get(part, part)
        if part in _CONTENT_PARTS and part not in parts:
            parts.append(part)
    return tuple(parts) or _DEFAULT_PARTS


def _with_prefix(kind: str, label: str) -> str:
    prefix = KIND_PREFIXES.get(kind, "")
    return f"{prefix} {label}" if prefix and label else label


def _kind_word(kind: str) -> str:
    """Return the word that names a target of kind ``kind`` when nothing else is known."""
    return _KIND_WORDS.get(kind, _REFERENCE)


def _same_text(previous: str, piece: str) -> bool:
    """Return True when ``piece`` repeats ``previous``, with or without the quotes of a title."""
    return previous.strip(_QUOTES) == piece.strip(_QUOTES)


def format_xref(kind: str, label: str, title: str, xrefstyle: str | None) -> str:
    """Return the text of an ``xref`` to a target with ``kind``, ``label`` and ``title``.

    The parts of :func:`parse_xrefstyle` are joined by one space. ``label`` always carries the
    kind prefix; ``labelnumber`` carries it only when it stands alone. A part whose label or
    title is empty contributes nothing, except that ``label`` falls back to the title; a piece
    is never repeated twice in a row, quoted or not. When no part contributes anything the
    result is the labelled form (label with prefix, else title), or the word of
    :func:`_kind_word` when nothing is known about the target. Labels and titles are normalized
    (decision D16).
    """
    parts = parse_xrefstyle(xrefstyle)
    label = normalize_text(label)
    title = normalize_text(title)
    alone = len(parts) == 1
    pieces: list[str] = []
    for part in parts:
        if part == _LABEL:
            pieces.append(_with_prefix(kind, label) or title)
        elif part == _LABELNUMBER:
            pieces.append((_with_prefix(kind, label) if alone else label) if label else "")
        elif part == _TITLE:
            pieces.append(title)
        elif title:
            pieces.append(f"\u201c{title}\u201d")
    unique: list[str] = []
    for piece in pieces:
        if piece and (not unique or not _same_text(unique[-1], piece)):
            unique.append(piece)
    return " ".join(unique) or _with_prefix(kind, label) or title or _kind_word(kind)


def format_olink(targetdoc: str, kind: str, label: str, title: str, xrefstyle: str | None) -> str:
    """Return the text of an ``olink``: ``targetdoc``, then the ``xref`` form of the target.

    With the ``title`` style the form is the label without its kind prefix followed by the
    title ("PS3.3 A.3 Computed Tomography Image IOD"); every other style is formatted by
    :func:`format_xref`, which names a target without label and title by its kind. The result
    has no document prefix when ``targetdoc`` is empty.
    """
    if parse_xrefstyle(xrefstyle) == (_TITLE,):
        text = format_xref(kind, label, title, "select: labelnumber title")
    else:
        text = format_xref(kind, label, title, xrefstyle)
    targetdoc = normalize_text(targetdoc)
    return f"{targetdoc} {text}" if targetdoc else text


@runtime_checkable
class LinkResolver(Protocol):
    """Source of the rendered text of references; ``None`` marks an unknown target."""

    def resolve_xref(self, linkend: str, xrefstyle: str | None) -> str | None:
        """Return the text of a reference to the ``xml:id`` ``linkend``."""

    def resolve_olink(self, targetdoc: str, targetptr: str, xrefstyle: str | None) -> str | None:
        """Return the text of a reference to ``targetptr`` of the document ``targetdoc``."""

    def resolve_link(self, linkend: str) -> str | None:
        """Return the URL of ``linkend`` when a DocBook ``link`` should become a hyperlink."""


@dataclass(frozen=True)
class StaticLinkResolver:
    """Resolver over fixed mappings.

    ``targets`` is ``xml:id → (kind, label, title)`` for ``xref`` and ``olink`` (an ``olink`` is
    looked up by ``targetptr``); ``links`` is ``xml:id → URL`` for ``link`` elements and
    ``None`` when no URL is known. Unknown targets give ``None``.
    """

    targets: Mapping[str, tuple[str, str, str]]
    links: Mapping[str, str] | None = None

    def resolve_xref(self, linkend: str, xrefstyle: str | None) -> str | None:
        target = self.targets.get(linkend)
        return None if target is None else format_xref(*target, xrefstyle)

    def resolve_olink(self, targetdoc: str, targetptr: str, xrefstyle: str | None) -> str | None:
        target = self.targets.get(targetptr)
        return None if target is None else format_olink(targetdoc, *target, xrefstyle)

    def resolve_link(self, linkend: str) -> str | None:
        return None if self.links is None else self.links.get(linkend)
