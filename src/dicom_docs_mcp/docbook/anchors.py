"""Anchor registry of all parts and the link resolver over it (plan §5.7; iteration It5).

An :class:`Anchor` is one ``xml:id`` of a part with its kind, label, title and the id of the
section-like element that encloses it. :func:`collect_anchors` streams a part through
:func:`~dicom_docs_mcp.docbook.reader.iter_sections` and adds every anchor to an
:class:`AnchorRegistry` (pass 1 of a build, no rendering); :class:`AnchorLinkResolver` then
answers the references of a second pass (pass 2,
:func:`~dicom_docs_mcp.docbook.extract.extract_part`) from the registry: an ``xref`` from the
current part, else from the only part that has the id; an ``olink`` from the part its
``targetdoc`` names; a ``link`` as a deep link into the published HTML.

The real data has about 485,000 anchors (216,000 in PS3.16 alone), so an anchor is a frozen
slotted object whose kind and label strings are shared through :func:`sys.intern`, and the
registry holds one dictionary per part. The measured size is documented at
:class:`AnchorRegistry`.

Part ids are canonical: a part reference in any notation
:func:`~dicom_docs_mcp.domain.parts.parse_part` accepts (``6``, ``ps3.06``) is stored as
``PS3.06``; an unknown id such as a test id is stored as given. Nothing in this module raises
on input values: an unknown id or anchor gives ``None``.
"""

from __future__ import annotations

import os
import sys
import threading
from dataclasses import dataclass
from typing import Final

from dicom_docs_mcp.constants import PART_BY_ID
from dicom_docs_mcp.docbook.links import format_olink, format_xref
from dicom_docs_mcp.docbook.reader import iter_sections
from dicom_docs_mcp.domain.parts import is_part_id, parse_part

__all__ = [
    "Anchor",
    "AnchorLinkResolver",
    "AnchorRegistry",
    "canonical_part",
    "collect_anchors",
    "part_link",
]

_RELEASE_NOTES_PAGE: Final = "releasenotes.html"
"""Page of the published release notes; every other part is ``partNN.html``."""

_CANONICAL_IDS: Final[frozenset[str]] = frozenset(PART_BY_ID)
"""The canonical part ids. An anchor whose part is already one of them keeps it as it is, so
the common case costs one set lookup; anything else goes through :func:`canonical_part`."""


def canonical_part(part: str) -> str:
    """Return the canonical id of ``part`` when it is a known part, else ``part`` unchanged.

    ``"6"``, ``"ps3.06"`` and ``"PS3.06"`` all give ``PS3.06``; ``"PS3.99"`` stays as it is.
    Never raises.
    """
    return parse_part(part) if is_part_id(part) else part


def _page_of(part: str) -> str | None:
    """Return the HTML page of ``part`` in the published standard; ``None`` for an unknown id."""
    if not is_part_id(part):
        return None
    number = PART_BY_ID[parse_part(part)].number
    return _RELEASE_NOTES_PAGE if number is None else f"part{number:02d}.html"


def part_link(part: str, xml_id: str, html_base_url: str) -> str | None:
    """Return the deep link of ``xml_id`` in ``part`` below ``html_base_url`` (plan §5.1).

    The link is ``<html_base_url>/partNN.html#<xml:id>`` and ``releasenotes.html`` for the release
    notes; a trailing slash of the base URL is dropped. ``None`` without a base URL and for an id
    that is no part.
    """
    base = html_base_url.strip()
    page = _page_of(part) if base else None
    return None if page is None else f"{base.rstrip('/')}/{page}#{xml_id}"


@dataclass(frozen=True, slots=True)
class Anchor:
    """One ``xml:id`` of a part with the section-like element that encloses it."""

    part: str
    """Canonical part id: any notation is stored as ``PS3.06`` or ``RN``, an unknown id as given."""

    xml_id: str
    """The ``xml:id`` value."""

    kind: str
    """Anchor kind of :data:`dicom_docs_mcp.docbook.reader.ANCHOR_KINDS`; interned."""

    label: str
    """Trimmed ``label`` attribute; ``""`` when absent. Non-empty labels are interned."""

    title: str
    """Title of the element (the caption of a table); ``""`` when it has none."""

    section_id: str
    """``xml:id`` of the enclosing section-like element; ``""`` when that has none."""

    def __post_init__(self) -> None:
        """Store the part in canonical form and share the strings that repeat."""
        part = self.part
        if not isinstance(part, str) or part not in _CANONICAL_IDS:
            object.__setattr__(self, "part", canonical_part(part))
        object.__setattr__(self, "kind", sys.intern(self.kind))
        if self.label:
            object.__setattr__(self, "label", sys.intern(self.label))


class AnchorRegistry:
    """Every anchor of every part, looked up by ``(part, xml_id)`` in constant time.

    ``xml:id`` values repeat across parts (every part has a ``chapter_1``), so they are stored per
    part; :meth:`find_unique` finds an id in any part when exactly one part has it. Every access
    holds one lock, so the registry can be shared between threads.

    Memory, measured on edition 2026e (20 parts and the release notes): 484,661 anchors take
    92 MiB of Python heap (``tracemalloc``), about 105 MiB resident, so about 200 bytes per
    anchor. Each costs its 64-byte object plus the 16-byte collector header, about 45 bytes of
    dictionary and its own ``xml_id`` (mostly 41-character ``para_<uuid>`` values) and ``title``
    strings; kinds, labels and part ids are shared. PS3.16 alone holds 216,214 anchors.
    """

    __slots__ = ("_anchors", "_count", "_lock")

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._anchors: dict[str, dict[str, Anchor]] = {}
        self._count = 0

    def add(self, anchor: Anchor) -> None:
        """Add ``anchor``; an anchor of the same part with the same ``xml:id`` is replaced."""
        with self._lock:
            anchors = self._anchors.get(anchor.part)
            if anchors is None:
                anchors = self._anchors[anchor.part] = {}
            if anchor.xml_id not in anchors:
                self._count += 1
            anchors[anchor.xml_id] = anchor

    def get(self, part: str, xml_id: str) -> Anchor | None:
        """Return the anchor ``xml_id`` of ``part`` (the id as stored), else ``None``."""
        with self._lock:
            anchors = self._anchors.get(part)
            return None if anchors is None else anchors.get(xml_id)

    def find_unique(self, xml_id: str) -> Anchor | None:
        """Return the anchor ``xml_id`` when exactly one part has it; ``None`` otherwise."""
        with self._lock:
            found = [anchors[xml_id] for anchors in self._anchors.values() if xml_id in anchors]
        return found[0] if len(found) == 1 else None

    def parts(self) -> tuple[str, ...]:
        """Return the parts that have anchors, in the order they were added."""
        with self._lock:
            return tuple(self._anchors)

    def __len__(self) -> int:
        with self._lock:
            return self._count

    def __repr__(self) -> str:
        with self._lock:
            return f"AnchorRegistry({self._count} anchors in {len(self._anchors)} parts)"


def collect_anchors(path: str | os.PathLike[str], part: str, registry: AnchorRegistry) -> int:
    """Stream ``path``, add every ``xml:id`` of the part to ``registry`` and return their count.

    ``part`` is stored in its canonical form. Nothing is rendered: the sections the reader yields
    are dropped. An anchor the registry already holds is replaced. An unreadable path raises
    ``OSError`` and broken markup ``lxml.etree.XMLSyntaxError``, as everywhere in the reader.
    """
    part = canonical_part(part)
    add = registry.add
    count = 0

    def on_anchor(
        reported_part: str, xml_id: str, kind: str, label: str, title: str, section_id: str
    ) -> None:
        nonlocal count
        count += 1
        add(Anchor(reported_part, xml_id, kind, label, title, section_id))

    for _section in iter_sections(path, on_anchor, part=part):
        pass
    return count


@dataclass(frozen=True, slots=True)
class AnchorLinkResolver:
    """The :class:`~dicom_docs_mcp.docbook.links.LinkResolver` over an :class:`AnchorRegistry`.

    ``resolve_xref`` takes its target from ``current_part`` (stored in canonical form), else
    from the only part that has the id; ``resolve_olink`` from the part its ``targetdoc`` names,
    in any notation, or to the ``targetdoc`` text itself when its ``targetptr`` is empty. Both
    format it with :func:`~dicom_docs_mcp.docbook.links.format_xref` and
    :func:`~dicom_docs_mcp.docbook.links.format_olink`. ``resolve_link`` gives the deep link of the
    anchor below ``html_base_url`` (``<html_base_url>/partNN.html#<xml:id>``, the release notes
    ``releasenotes.html``) and ``None`` without a base URL or for an unknown part or id. An unknown
    target always gives ``None``.
    """

    registry: AnchorRegistry
    current_part: str
    html_base_url: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "current_part", canonical_part(self.current_part))

    def _anchor(self, xml_id: str) -> Anchor | None:
        anchor = self.registry.get(self.current_part, xml_id)
        return anchor if anchor is not None else self.registry.find_unique(xml_id)

    def resolve_xref(self, linkend: str, xrefstyle: str | None) -> str | None:
        anchor = self._anchor(linkend)
        if anchor is None:
            return None
        return format_xref(anchor.kind, anchor.label, anchor.title, xrefstyle)

    def resolve_olink(self, targetdoc: str, targetptr: str, xrefstyle: str | None) -> str | None:
        if not is_part_id(targetdoc):
            return None
        if not targetptr.strip():
            return targetdoc
        anchor = self.registry.get(parse_part(targetdoc), targetptr)
        if anchor is None:
            return None
        return format_olink(targetdoc, anchor.kind, anchor.label, anchor.title, xrefstyle)

    def resolve_link(self, linkend: str) -> str | None:
        anchor = self._anchor(linkend) if self.html_base_url.strip() else None
        if anchor is None:
            return None
        return part_link(anchor.part, linkend, self.html_base_url)
