"""Census of the DocBook XML source of the DICOM Standard (plan §2.2, checks C1 to C5).

Run from the project root::

    uv run python tools/census.py [--skip-model] [--render-only]

The tool downloads the 20 parts and the release notes into ``.cache/census/<edition>/``,
counts elements by namespace and local name, flags CALS or XHTML table markup, records
the header rows of the tables named in the It0 brief, and runs checks C1 (FTS5, pyright),
C4 (fastembed model, throughput) and C5 (gzip transfer). It writes a JSON summary to
``.cache/census/summary.json`` and the human-readable results to
``docs/source-structure-notes.md``.

The DICOM Standard is (c) NEMA: the XML never leaves ``.cache/``; only counts, element
names, ids, captions and header labels are written into the repository.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import platform
import re
import shutil
import sqlite3
import statistics
import subprocess
import sys
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import Any, Final

import httpx
import lxml.etree as etree

from dicom_docs_mcp.constants import (
    DEFAULT_LOCAL_EMBEDDING_MODEL,
    DEFAULT_SOURCE_BASE_URL,
    DOCBOOK_NAMESPACE,
    PARTS,
    RELEASE_NOTES_ID,
    XHTML_NAMESPACE,
    XML_ID_ATTR,
    PartSpec,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CENSUS_DIR = PROJECT_ROOT / ".cache" / "census"
SUMMARY_PATH = CENSUS_DIR / "summary.json"
NOTES_PATH = PROJECT_ROOT / "docs" / "source-structure-notes.md"
MODEL_CACHE_DIR = PROJECT_ROOT / ".cache" / "models"

PARSER_OPTIONS: Final[dict[str, Any]] = {
    "resolve_entities": False,
    "no_network": True,
    "load_dtd": False,
    "huge_tree": True,
}
"""Hardened parser settings of plan §5.7; ``iterparse`` takes them as keyword arguments."""

TABLE_LIKE: Final = ("table", "informaltable")
SECTIONING: Final = ("chapter", "section")
TEXT_HOLDERS: Final = ("title", "subtitle")
ROW_GROUPS: Final = ("thead", "tbody", "tfoot")
CELLS: Final = ("th", "td")
CALS_ONLY: Final = frozenset({"tgroup", "colspec", "spanspec", "row", "entry", "entrytbl"})
CALS_CONTAINERS: Final = frozenset({"tgroup", "entrytbl"})
XHTML_TABLE_ELEMENTS: Final = frozenset(
    {"table", "caption", "colgroup", "col", "thead", "tbody", "tfoot", "tr", "td", "th"}
)
ZWSP: Final = "\u200b"

TAG_COLUMN: Final = re.compile(r"\btag\b", re.IGNORECASE)
RELEASE_NOTES_FILE: Final = re.compile(
    r'href="(?:[^"/]*/)*(releasenotes_[0-9a-z]+)\.xml"', re.IGNORECASE
)
EDITION: Final = re.compile(r"(\d{4}[a-z])")
SUBTITLE: Final = re.compile(r"^DICOM\s+PS3\.(\d+)\s+(\d{4}[a-z])\s+-\s+(.*)$")
DATE_PARA: Final = re.compile(r"^\d{4}/\d{2}/\d{2}$")

WANTED_TABLES: Final[dict[str, tuple[str, ...]]] = {
    "PS3.06": ("table_6-1", "table_A-1"),
    "PS3.03": ("table_C.7-10", "table_A.3-1", "table_10-1"),
    "PS3.04": ("table_B.5-1",),
    "PS3.16": ("table_CID_29",),
}
REGISTRY_CHAPTERS: Final[dict[str, tuple[str, ...]]] = {"PS3.06": ("7", "8")}
TAG_COLUMN_LIMIT: Final[dict[str, int]] = {
    "PS3.05": 2,
    "PS3.07": 2,
    "PS3.10": 2,
    "PS3.18": 2,
    "PS3.17": 1,
}
GZIP_PROBE_PART: Final = "PS3.05"
C4_ROUNDS: Final = 5
C4_TEXTS: Final = 256
FOCUS_PARTS: Final = ("PS3.03", "PS3.06", "PS3.16")

PLAN_SIZES_MB: Final[dict[str, float]] = {
    "PS3.01": 0.1,
    "PS3.02": 4.8,
    "PS3.03": 25.5,
    "PS3.04": 4.7,
    "PS3.05": 1.0,
    "PS3.06": 9.7,
    "PS3.07": 0.8,
    "PS3.08": 0.4,
    "PS3.10": 0.2,
    "PS3.11": 0.5,
    "PS3.12": 0.2,
    "PS3.14": 0.95,
    "PS3.15": 3.6,
    "PS3.16": 57.0,
    "PS3.17": 15.5,
    "PS3.18": 2.1,
    "PS3.19": 0.35,
    "PS3.20": 1.7,
    "PS3.21": 1.1,
    "PS3.22": 0.05,
}
NAMESPACE_LABELS: Final[dict[str, str]] = {
    DOCBOOK_NAMESPACE: "docbook",
    "http://www.w3.org/1999/xlink": "xlink",
    XHTML_NAMESPACE: "xhtml",
    "http://www.w3.org/1998/Math/MathML": "mml",
    "http://www.w3.org/2000/svg": "svg",
    "": "(no namespace)",
}
VERSION_DISTS: Final[tuple[tuple[str, str], ...]] = (
    ("fastmcp", "fastmcp"),
    ("mcp", "mcp"),
    ("lxml", "lxml"),
    ("httpx", "httpx"),
    ("fastembed", "fastembed"),
    ("onnxruntime", "onnxruntime"),
    ("numpy", "numpy"),
    ("pydantic-settings", "pydantic-settings"),
    ("pydantic", "pydantic"),
    ("typer", "typer"),
    ("click", "click"),
    ("rich", "rich"),
    ("huggingface-hub", "huggingface-hub"),
    ("tokenizers", "tokenizers"),
    ("pytest", "pytest"),
    ("ruff", "ruff"),
    ("pyright", "pyright"),
)
RETRY_STATUS: Final = frozenset({429, 500, 502, 503, 504})
CHUNK_BYTES: Final = 1 << 20
CAPTION_MAX: Final = 200
"""Longest caption written into the notes (characters); longer ones are cut with ``...``."""
CELL_MAX: Final = 80
"""Longest header cell written into the notes (characters); longer ones are cut with ``...``."""


class CensusError(Exception):
    """A fatal problem of the census tool with an actionable message."""


def log(message: str) -> None:
    """Write a progress line to stderr."""
    print(message, file=sys.stderr, flush=True)


def split_name(tag: str) -> tuple[str, str]:
    """Split an lxml tag into ``(namespace uri or "", local name)``."""
    if tag.startswith("{"):
        uri, _, local = tag[1:].partition("}")
        return uri, local
    return "", tag


def local_name(element: Any) -> str:
    """Return the local name of an element, or ``""`` for comments and processing instructions."""
    tag = element.tag
    return split_name(tag)[1] if isinstance(tag, str) else ""


def normalize(text: str) -> str:
    """Strip U+200B and collapse whitespace (text normalization D16, plain-text form)."""
    return " ".join(text.replace(ZWSP, "").split())


def text_of(element: Any) -> str:
    """Return all descendant text of an element, normalized."""
    return normalize("".join(element.itertext()))


def tag_key(namespace: str, local: str) -> str:
    """Return the lxml tag form used as a JSON key."""
    return f"{{{namespace}}}{local}" if namespace else local


def ns_label(namespace: str) -> str:
    """Return a short label for a namespace uri."""
    return NAMESPACE_LABELS.get(namespace, namespace)


def clip(text: str, limit: int) -> str:
    """Cut ``text`` to at most ``limit`` characters, marking a cut with ``...``."""
    if len(text) <= limit:
        return text
    return text[: limit - 3].rstrip() + "..."


def format_header(header: list[list[str]], limit: int | None = None) -> str:
    """Header rows with cells joined by ``|``; empty cells are shown as ``(empty)``.

    ``limit`` cuts every cell to that many characters (see :func:`clip`).
    """
    if not header:
        return "(no header row)"

    def cell_text(cell: str) -> str:
        return (clip(cell, limit) if limit is not None else cell) or "(empty)"

    return "  ||  ".join(" | ".join(cell_text(cell) for cell in row) for row in header)


def display_path(path: Path | str) -> str:
    """Return ``path`` relative to the project root, with forward slashes.

    No machine-specific prefix reaches the notes: a relative ``path`` is taken as relative to
    the project root, and a path outside the project is returned as an absolute posix path.
    """
    given = Path(path)
    resolved = (given if given.is_absolute() else PROJECT_ROOT / given).resolve()
    if resolved.is_relative_to(PROJECT_ROOT):
        return resolved.relative_to(PROJECT_ROOT).as_posix()
    return resolved.as_posix()


def with_retries[T](
    action: Callable[..., T], *args: Any, attempts: int = 4, base_delay: float = 2.0, **kwargs: Any
) -> T:
    """Call ``action`` again on transport errors and transient HTTP statuses."""
    last: Exception | None = None
    for attempt in range(1, attempts + 1):
        try:
            return action(*args, **kwargs)
        except httpx.TransportError as exc:
            last = exc
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code not in RETRY_STATUS:
                raise
            last = exc
        if attempt < attempts:
            delay = base_delay * 2 ** (attempt - 1)
            log(f"  attempt {attempt} failed ({last!r}); retrying in {delay:.0f}s")
            time.sleep(delay)
    raise CensusError(f"giving up after {attempts} attempts: {last!r}") from last


# --------------------------------------------------------------------------- scanning


@dataclass
class NodeInfo:
    """An open ``chapter`` or ``section`` ancestor of the current element."""

    kind: str
    label: str | None
    xml_id: str | None
    status: str | None
    title: str | None = None


@dataclass
class TableInfo:
    """Plain-data description of one ``table`` or ``informaltable``."""

    kind: str
    xml_id: str | None
    label: str | None
    caption: str | None
    header: list[list[str]]
    n_rows: int
    n_cols: int
    ret_rows: int
    section_label: str | None
    section_title: str | None
    chapter_label: str | None
    cals: dict[str, int]
    max_rowspan: int
    max_colspan: int

    @property
    def has_tag_column(self) -> bool:
        """True when any header cell is a Tag column (Tag, Attribute Tag, Data Element Tag)."""
        return any(TAG_COLUMN.search(cell) for row in self.header for cell in row)

    @property
    def header_text(self) -> str:
        """Header rows with cells joined by ``|``; empty cells are shown as ``(empty)``."""
        return format_header(self.header)

    def to_json(self) -> dict[str, Any]:
        """Return the JSON-ready representation."""
        return {
            "kind": self.kind,
            "xml_id": self.xml_id,
            "label": self.label,
            "caption": self.caption,
            "header": self.header,
            "header_text": self.header_text,
            "n_rows": self.n_rows,
            "n_cols": self.n_cols,
            "ret_rows": self.ret_rows,
            "section_label": self.section_label,
            "section_title": self.section_title,
            "chapter_label": self.chapter_label,
            "cals": self.cals,
            "max_rowspan": self.max_rowspan,
            "max_colspan": self.max_colspan,
            "has_tag_column": self.has_tag_column,
        }


@dataclass
class PartScan:
    """Everything one streaming pass over one source file collects."""

    part: str
    rel_path: str
    bytes: int
    seconds: float = 0.0
    title: str | None = None
    subtitle: str | None = None
    book_label: str | None = None
    date_para: str | None = None
    counts: Counter[tuple[str, str]] = field(default_factory=Counter)
    special: Counter[str] = field(default_factory=Counter)
    commented_out: Counter[str] = field(default_factory=Counter)
    xhtml: Counter[str] = field(default_factory=Counter)
    cals: Counter[str] = field(default_factory=Counter)
    row_groups: Counter[str] = field(default_factory=Counter)
    zwsp_text_nodes: int = 0
    tables: int = 0
    tables_without_id: int = 0
    tables_without_caption: int = 0
    informal: int = 0
    informal_without_id: int = 0
    tables_without_header: int = 0
    tables_tag_column: int = 0
    max_rowspan: int = 1
    max_colspan: int = 1
    chapters: int = 0
    sections: int = 0
    empty_label: int = 0
    empty_label_examples: list[str] = field(default_factory=list)
    untrimmed_labels: int = 0
    status_numeric: int = 0
    status_match: Counter[int] = field(default_factory=Counter)
    status_mismatch_examples: list[str] = field(default_factory=list)
    paras: int = 0
    paras_without_id: int = 0
    tag_header_signatures: Counter[tuple[str, ...]] = field(default_factory=Counter)
    picks: dict[str, TableInfo] = field(default_factory=dict)
    first_table: TableInfo | None = None
    registry_tables: dict[str, TableInfo] = field(default_factory=dict)
    tag_tables: list[TableInfo] = field(default_factory=list)
    error: str | None = None


def count_special(node: Any, scan: PartScan) -> None:
    """Count a comment or processing instruction and the markup written inside a comment.

    ``iterparse`` reports no events for them, so they are counted where they are dropped.
    """
    if isinstance(node.tag, str):
        return
    if node.tag is not etree.Comment:
        scan.special["#processing-instruction"] += 1
        return
    scan.special["#comment"] += 1
    for name in re.findall(r"<([A-Za-z][\w.-]*)", node.text or ""):
        scan.commented_out[name] += 1


def release(element: Any, scan: PartScan, subtree_counted: bool = False) -> None:
    """Free a finished element and its already-finished older siblings (lxml idiom).

    ``subtree_counted`` is True for tables, whose complete subtree ``read_table`` walked.
    """
    if not subtree_counted:
        for node in element.iter():
            count_special(node, scan)
            if isinstance(node.tag, str) and (
                ZWSP in (node.text or "") or ZWSP in (node.tail or "")
            ):
                scan.zwsp_text_nodes += 1
    element.clear()
    parent = element.getparent()
    if parent is None:
        return
    while element.getprevious() is not None:
        count_special(parent[0], scan)
        del parent[0]


def read_table(
    element: Any, kind: str, ancestors: list[NodeInfo], scan: PartScan, *, count_nodes: bool
) -> tuple[TableInfo, Counter[str], int]:
    """Describe one table-like element while its subtree is still complete.

    Returns the table info, the ``thead`` / ``tbody`` / ``tfoot`` counts by parent name and
    the number of text nodes containing U+200B; comments are counted on ``scan``. Only the
    outermost table of a nesting counts nodes: its walk covers the nested tables as well.
    """
    cals: Counter[str] = Counter()
    row_groups: Counter[str] = Counter()
    max_rowspan = 1
    max_colspan = 1
    zwsp = 0
    for node in element.iter():
        if count_nodes:
            count_special(node, scan)
        if not isinstance(node.tag, str):
            continue
        namespace, local = split_name(node.tag)
        if count_nodes and (ZWSP in (node.text or "") or ZWSP in (node.tail or "")):
            zwsp += 1
        if namespace != DOCBOOK_NAMESPACE:
            continue
        if local in CALS_ONLY:
            cals[local] += 1
        elif local in ROW_GROUPS:
            parent = node.getparent()
            row_groups[f"{local}<{local_name(parent) or '?'}"] += 1
        value = node.get("rowspan")
        if value is not None and value.isdigit():
            max_rowspan = max(max_rowspan, int(value))
        value = node.get("colspan")
        if value is not None and value.isdigit():
            max_colspan = max(max_colspan, int(value))

    parsed: list[tuple[str, list[str], bool]] = []
    for container in element:
        container_name = local_name(container)
        if container_name == "tr":
            rows = [container]
        elif container_name in ROW_GROUPS:
            rows = [row for row in container if local_name(row) == "tr"]
        else:
            continue
        for row in rows:
            cells = [cell for cell in row if local_name(cell) in CELLS]
            texts = [text_of(cell) for cell in cells]
            parsed.append(
                (container_name, texts, bool(cells) and all(local_name(c) == "th" for c in cells))
            )

    header = [cells for group, cells, _ in parsed if group == "thead" and cells]
    if not header and parsed and parsed[0][2]:
        header = [parsed[0][1]]
    enclosing = ancestors[-1] if ancestors else None
    chapter = ancestors[0] if ancestors and ancestors[0].kind == "chapter" else None
    caption_node = next((child for child in element if local_name(child) == "caption"), None)
    info = TableInfo(
        kind=kind,
        xml_id=element.get(XML_ID_ATTR),
        label=element.get("label"),
        caption=text_of(caption_node) if caption_node is not None else None,
        header=header,
        n_rows=len(parsed),
        n_cols=max((len(cells) for _, cells, _ in parsed), default=0),
        ret_rows=sum(1 for _, cells, _ in parsed if any(cell == "RET" for cell in cells)),
        section_label=enclosing.label if enclosing else None,
        section_title=enclosing.title if enclosing else None,
        chapter_label=chapter.label if chapter else None,
        cals=dict(cals),
        max_rowspan=max_rowspan,
        max_colspan=max_colspan,
    )
    return info, row_groups, zwsp


def scan_part(path: Path, part_id: str) -> PartScan:
    """Stream one DocBook file once and count its elements; the file is never loaded whole."""
    scan = PartScan(part=part_id, rel_path="", bytes=path.stat().st_size)
    wanted: dict[str, TableInfo | None] = {name: None for name in WANTED_TABLES.get(part_id, ())}
    registry_chapters = REGISTRY_CHAPTERS.get(part_id, ())
    tag_limit = TAG_COLUMN_LIMIT.get(part_id, 0)
    ancestors: list[NodeInfo] = []
    table_depth = 0
    text_depth = 0
    started = time.perf_counter()
    context = etree.iterparse(str(path), events=("start", "end"), **PARSER_OPTIONS)
    try:
        for event, element in context:
            tag = element.tag
            if not isinstance(tag, str):
                continue
            namespace, local = split_name(tag)
            if event == "start":
                if namespace == DOCBOOK_NAMESPACE:
                    if local in TABLE_LIKE:
                        table_depth += 1
                    elif local in TEXT_HOLDERS and table_depth == 0:
                        text_depth += 1
                    elif local in SECTIONING:
                        ancestors.append(
                            NodeInfo(
                                kind=local,
                                label=element.get("label"),
                                xml_id=element.get(XML_ID_ATTR),
                                status=element.get("status"),
                            )
                        )
                continue

            scan.counts[(namespace, local)] += 1
            if namespace == XHTML_NAMESPACE:
                scan.xhtml[local] += 1
            elif namespace == DOCBOOK_NAMESPACE:
                if local in TABLE_LIKE:
                    table_depth -= 1
                    outermost = table_depth == 0
                    info, row_groups, zwsp = read_table(
                        element, local, ancestors, scan, count_nodes=outermost
                    )
                    _record_table(scan, info, wanted, registry_chapters, tag_limit)
                    scan.max_rowspan = max(scan.max_rowspan, info.max_rowspan)
                    scan.max_colspan = max(scan.max_colspan, info.max_colspan)
                    if outermost:
                        scan.cals.update(info.cals)
                        scan.row_groups.update(row_groups)
                        scan.zwsp_text_nodes += zwsp
                        release(element, scan, subtree_counted=True)
                        continue
                elif local in TEXT_HOLDERS and text_depth > 0:
                    text_depth -= 1
                    text = text_of(element)
                    parent_name = local_name(element.getparent())
                    if parent_name == "book":
                        if local == "title" and scan.title is None:
                            scan.title = text
                        elif local == "subtitle" and scan.subtitle is None:
                            scan.subtitle = text
                    elif local == "title" and ancestors and ancestors[-1].title is None:
                        ancestors[-1].title = text
                elif local in SECTIONING:
                    _record_section(scan, ancestors.pop(), len(ancestors) + 1)
                elif local == "book":
                    scan.book_label = element.get("label")
                elif local == "para":
                    scan.paras += 1
                    if element.get(XML_ID_ATTR) is None:
                        scan.paras_without_id += 1
                    if scan.date_para is None:
                        text = normalize(element.text or "")
                        if DATE_PARA.match(text):
                            scan.date_para = text
            if table_depth == 0 and text_depth == 0:
                release(element, scan)
    except etree.XMLSyntaxError as exc:
        scan.error = f"XMLSyntaxError: {exc}"
    scan.seconds = time.perf_counter() - started
    return scan


def _record_table(
    scan: PartScan,
    info: TableInfo,
    wanted: dict[str, TableInfo | None],
    registry_chapters: tuple[str, ...],
    tag_limit: int,
) -> None:
    if info.kind == "table":
        scan.tables += 1
        scan.tables_without_id += info.xml_id is None
        scan.tables_without_caption += not info.caption
    else:
        scan.informal += 1
        scan.informal_without_id += info.xml_id is None
    scan.tables_without_header += not info.header
    if scan.first_table is None:
        scan.first_table = info
    if info.xml_id in wanted and wanted[info.xml_id] is None:
        wanted[info.xml_id] = info
        scan.picks[info.xml_id] = info
    if info.chapter_label in registry_chapters and info.chapter_label not in scan.registry_tables:
        scan.registry_tables[info.chapter_label] = info
    if info.has_tag_column:
        scan.tables_tag_column += 1
        scan.tag_header_signatures[tuple(cell for row in info.header for cell in row)] += 1
        if len(scan.tag_tables) < tag_limit:
            scan.tag_tables.append(info)


def _record_section(scan: PartScan, node: NodeInfo, level: int) -> None:
    """Count one finished chapter or section; ``level`` is its nesting depth (chapter = 1)."""
    if node.kind == "chapter":
        scan.chapters += 1
    else:
        scan.sections += 1
    label = node.label or ""
    if not label.strip():
        scan.empty_label += 1
        if len(scan.empty_label_examples) < 8:
            scan.empty_label_examples.append(
                f"{node.kind} {node.xml_id or '(no xml:id)'}: {node.title or '(no title)'}"
            )
    elif label != label.strip():
        scan.untrimmed_labels += 1
    if node.status is not None and node.status.isdigit():
        scan.status_numeric += 1
        status = int(node.status)
        for offset in (-1, 0, 1):
            if status == level + offset:
                scan.status_match[offset] += 1
        if status != level and len(scan.status_mismatch_examples) < 8:
            scan.status_mismatch_examples.append(
                f"{node.kind} {node.xml_id or '(no xml:id)'} label={label.strip()!r} "
                f"status={status} depth={level}"
            )


# --------------------------------------------------------------------------- downloads


@dataclass
class DownloadInfo:
    """Outcome of one file transfer."""

    status: str
    bytes: int
    sha256: str
    wire_bytes: int | None = None
    seconds: float = 0.0


@dataclass
class Discovery:
    """Edition and release-notes file name taken from the source server."""

    edition: str
    release_notes_file: str
    listing_names: list[str]
    source: str


def sha256_of(path: Path) -> str:
    """Return the hex SHA-256 of a file, read in chunks."""
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(CHUNK_BYTES), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def content_length(client: httpx.Client, url: str) -> int | None:
    """Return the un-compressed ``Content-Length`` of a URL (``None`` when it is not sent)."""

    def head() -> int | None:
        response = client.head(url, headers={"Accept-Encoding": "identity"})
        response.raise_for_status()
        value = response.headers.get("content-length")
        return int(value) if value is not None else None

    return with_retries(head)


def download(client: httpx.Client, url: str, dest: Path) -> DownloadInfo:
    """Stream ``url`` to ``dest`` (gzip on the wire, decoded by httpx); resumable by size.

    A local file whose size equals the server's un-compressed ``Content-Length`` is reused.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    expected = content_length(client, url)
    if expected is not None and dest.is_file() and dest.stat().st_size == expected:
        return DownloadInfo("reused", expected, sha256_of(dest))

    partial = dest.with_name(dest.name + ".partial")

    def fetch() -> tuple[int, str, int]:
        hasher = hashlib.sha256()
        size = 0
        with client.stream("GET", url, headers={"Accept-Encoding": "gzip"}) as response:
            response.raise_for_status()
            with partial.open("wb") as handle:
                for chunk in response.iter_bytes(CHUNK_BYTES):
                    handle.write(chunk)
                    hasher.update(chunk)
                    size += len(chunk)
            wire = response.num_bytes_downloaded
        if expected is not None and size != expected:
            raise CensusError(f"{url}: received {size} bytes but Content-Length is {expected}")
        return size, hasher.hexdigest(), wire

    started = time.perf_counter()
    size, digest, wire = with_retries(fetch)
    os.replace(partial, dest)
    return DownloadInfo("downloaded", size, digest, wire, time.perf_counter() - started)


def get_text(client: httpx.Client, url: str) -> str:
    """GET a small text resource such as the directory listing."""
    response = client.get(url, headers={"Accept-Encoding": "gzip"})
    response.raise_for_status()
    return response.text


def parse_subtitle(subtitle: str) -> tuple[str, str, str] | None:
    """``DICOM PS3.6 2026e - Data Dictionary`` -> ``("6", "2026e", "Data Dictionary")``."""
    match = SUBTITLE.match(subtitle.strip())
    return (match.group(1), match.group(2), match.group(3)) if match else None


def release_notes_names(listing: str) -> list[str]:
    """Return the sorted ``releasenotes_<edition>`` names linked in a directory listing.

    Absolute links (``/medical/dicom/.../releasenotes_2026e.xml``) and bare file names
    (``releasenotes_2026e.xml``) are both accepted.
    """
    return sorted(set(RELEASE_NOTES_FILE.findall(listing)))


def source_rel(spec: PartSpec, release_notes_file: str) -> str:
    """Return the path of a component below the source base URL."""
    if spec.number is None:
        return f"{spec.folder}/{release_notes_file}"
    return f"{spec.folder}/{spec.folder}.xml"


def discover(client: httpx.Client, base_url: str) -> Discovery:
    """Take the edition and the release-notes file name from the directory listing.

    Without a usable listing or link, the edition comes from the subtitle of part01 and the
    file name is derived from it.
    """
    listing_url = f"{base_url}/releasenotes/"
    try:
        text = with_retries(get_text, client, listing_url)
    except (CensusError, httpx.HTTPError) as exc:
        log(f"  listing unavailable ({exc!r}); deriving the edition from part01.xml")
    else:
        names = release_notes_names(text)
        if names:
            name = max(names, key=edition_key)
            edition = name.removeprefix("releasenotes_")
            return Discovery(edition, f"{name}.xml", names, "directory listing")
        log("  no releasenotes_<edition>.xml link in the listing; using the part01 subtitle")
    edition = _edition_from_part01(client, base_url)
    return Discovery(edition, f"releasenotes_{edition}.xml", [], "part01 subtitle")


def edition_key(file_name: str) -> tuple[int, str]:
    """Sort key for ``releasenotes_<year><letter>.xml`` names."""
    match = EDITION.search(file_name)
    year, letter = (match.group(1)[:-1], match.group(1)[-1]) if match else ("0000", "")
    return int(year), letter


def _edition_from_part01(client: httpx.Client, base_url: str) -> str:
    """Fallback when the listing is unavailable: read the edition from the part01 subtitle."""
    pending = CENSUS_DIR / "_pending" / "part01" / "part01.xml"
    download(client, f"{base_url}/part01/part01.xml", pending)
    parsed = parse_subtitle(scan_part(pending, "PS3.01").subtitle or "")
    if parsed is None:
        raise CensusError("cannot determine the edition: listing and part01 subtitle unusable")
    final = CENSUS_DIR / parsed[1] / "part01" / "part01.xml"
    final.parent.mkdir(parents=True, exist_ok=True)
    os.replace(pending, final)
    return parsed[1]


# --------------------------------------------------------------------------- checks C1, C4, C5


def check_c1() -> dict[str, Any]:
    """FTS5 under the running interpreter and ``pyright`` from the project environment."""
    result: dict[str, Any] = {}
    connection = sqlite3.connect(":memory:")
    try:
        connection.execute("CREATE VIRTUAL TABLE t USING fts5(x)")
        connection.execute("INSERT INTO t(x) VALUES ('alpha beta')")
        hit = connection.execute("SELECT count(*) FROM t WHERE t MATCH 'alpha'").fetchone()[0]
        options = [row[0] for row in connection.execute("PRAGMA compile_options")]
    finally:
        connection.close()
    result["fts5"] = {
        "available": hit == 1,
        "sqlite_library_version": sqlite3.sqlite_version,
        "fts5_compile_option": any("ENABLE_FTS5" in option for option in options),
        "has_enable_load_extension": hasattr(sqlite3.Connection, "enable_load_extension"),
        "interpreter": display_path(sys.executable),
    }

    pyright = Path(sys.executable).with_name("pyright.exe" if os.name == "nt" else "pyright")
    if not pyright.is_file():
        pyright = Path(shutil.which("pyright") or pyright)
    started = time.perf_counter()
    try:
        proc = subprocess.run(
            [str(pyright), "--outputjson"],
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=600,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        result["pyright"] = {"ran": False, "reason": f"{type(exc).__name__}: {exc}"}
        return result
    try:
        report = json.loads(proc.stdout)
    except ValueError:
        result["pyright"] = {
            "ran": False,
            "reason": (
                f"exit code {proc.returncode}; stdout {proc.stdout[:200]!r}; "
                f"stderr {proc.stderr[:200]!r}"
            ),
        }
        return result
    summary = report.get("summary") or {}
    diagnostics = []
    for item in report.get("generalDiagnostics") or []:
        start = (item.get("range") or {}).get("start") or {}
        diagnostics.append(
            {
                "file": display_path(str(item.get("file") or ".")),
                "line": int(start.get("line", 0)) + 1,
                "severity": item.get("severity"),
                "rule": item.get("rule"),
                "message": item.get("message"),
            }
        )
    result["pyright"] = {
        "ran": True,
        "executable": display_path(pyright),
        "version": report.get("version"),
        "exit_code": proc.returncode,
        "error_count": summary.get("errorCount"),
        "warning_count": summary.get("warningCount"),
        "files_analyzed": summary.get("filesAnalyzed"),
        "seconds": round(time.perf_counter() - started, 1),
        "diagnostics": diagnostics,
    }
    return result


_SAMPLE_ADJECTIVES: Final = (
    "relative",
    "primary",
    "secondary",
    "nominal",
    "actual",
    "derived",
    "coded",
    "textual",
    "numeric",
    "binary",
    "sequential",
    "optional",
)
_SAMPLE_NOUNS: Final = (
    "position",
    "orientation",
    "spacing",
    "thickness",
    "window",
    "resolution",
    "duration",
    "offset",
    "scale",
    "index",
    "priority",
    "channel",
)


def sample_texts(count: int) -> list[str]:
    """Deterministic short synthetic sentences (about 24 words each); no standard text."""
    adjectives = _SAMPLE_ADJECTIVES
    nouns = _SAMPLE_NOUNS
    return [
        f"The {adjectives[i % 12]} {nouns[(i // 12) % 12]} of item {i} is stored in field "
        f"{i:04d} and must be verified by the receiver before it is used."
        for i in range(count)
    ]


def check_c4(model_name: str, cache_dir: Path, count: int = C4_TEXTS) -> dict[str, Any]:
    """Load the local embedding model from ``cache_dir`` and measure texts/second on this CPU."""
    result: dict[str, Any] = {
        "model": model_name,
        "cache_dir": display_path(cache_dir),
        "status": "pending",
        "device": "cpu",
        "cpu_count": os.cpu_count(),
    }
    cache_dir.mkdir(parents=True, exist_ok=True)
    entries_before = sorted(path.name for path in cache_dir.iterdir())
    try:
        from fastembed import TextEmbedding

        started = time.perf_counter()
        model = TextEmbedding(model_name=model_name, cache_dir=str(cache_dir), cuda=False)
        load_seconds = time.perf_counter() - started
        texts = sample_texts(count)
        vectors = list(model.embed(texts[:8], batch_size=8))
        rounds: list[float] = []
        for _ in range(C4_ROUNDS):
            started = time.perf_counter()
            vectors = list(model.embed(texts, batch_size=64))
            rounds.append(count / (time.perf_counter() - started))
    except Exception as exc:  # a failed check is recorded, it does not abort the census
        result["status"] = "failed"
        result["reason"] = f"{type(exc).__name__}: {str(exc)[:400]}"
        result["cache_entries"] = sorted(path.name for path in cache_dir.iterdir())
        return result
    rounds.sort()
    mean_words = round(sum(len(text.split()) for text in texts) / len(texts), 1)
    real = [path for path in cache_dir.rglob("*") if path.is_file() and not path.is_symlink()]
    size_mb = round(sum(path.stat().st_size for path in real) / 1e6, 1)
    named = [path for path in cache_dir.rglob("*") if path.is_file() and "snapshots" in path.parts]
    largest = sorted(named, key=lambda path: -path.stat().st_size)[:3]
    entries_after = sorted(path.name for path in cache_dir.iterdir())
    result.update(
        status="ok",
        load_seconds=round(load_seconds, 2),
        texts=count,
        mean_words_per_text=mean_words,
        rounds=C4_ROUNDS,
        throughput_texts_per_second=round(statistics.median(rounds), 1),
        throughput_min_texts_per_second=round(rounds[0], 1),
        throughput_max_texts_per_second=round(rounds[-1], 1),
        dim=int(vectors[0].shape[0]),
        model_downloaded_now=not any(name.startswith("models--") for name in entries_before),
        cache_entries_before=entries_before,
        cache_entries_after=entries_after,
        cache_size_mb=size_mb,
        largest_files=[f"{path.name} ({path.stat().st_size / 1e6:.1f} MB)" for path in largest],
    )
    return result


def transfer(client: httpx.Client, url: str, encoding: str) -> dict[str, Any]:
    """GET ``url`` once and report status, encodings, wire bytes and decoded bytes."""
    hasher = hashlib.sha256()
    decoded = 0
    started = time.perf_counter()
    with client.stream("GET", url, headers={"Accept-Encoding": encoding}) as response:
        response.raise_for_status()
        info: dict[str, Any] = {
            "status": response.status_code,
            "content_encoding": response.headers.get("content-encoding"),
            "content_length": response.headers.get("content-length"),
            "vary": response.headers.get("vary"),
        }
        for chunk in response.iter_bytes(CHUNK_BYTES):
            hasher.update(chunk)
            decoded += len(chunk)
        info["wire_bytes"] = response.num_bytes_downloaded
    info.update(
        decoded_bytes=decoded,
        decoded_sha256=hasher.hexdigest(),
        seconds=round(time.perf_counter() - started, 2),
    )
    return info


def check_c5(client: httpx.Client, url: str) -> dict[str, Any]:
    """Transfer one part with and without ``Accept-Encoding: gzip`` and compare the bytes."""
    result: dict[str, Any] = {"url": url}
    for label, encoding in (("identity", "identity"), ("gzip", "gzip")):
        try:
            result[label] = with_retries(transfer, client, url, encoding)
        except (CensusError, httpx.HTTPError) as exc:
            result[label] = {"error": f"{type(exc).__name__}: {exc}"}
    identity, gzip = result["identity"], result["gzip"]
    if identity.get("wire_bytes") and gzip.get("wire_bytes"):
        result["wire_ratio"] = round(gzip["wire_bytes"] / identity["wire_bytes"], 3)
        result["same_content"] = identity.get("decoded_sha256") == gzip.get("decoded_sha256")
    return result


def installed_versions() -> dict[str, str]:
    """Return the versions of the interpreter and the relevant installed distributions."""
    versions: dict[str, str] = {"python": platform.python_version()}
    for label, dist in VERSION_DISTS:
        try:
            versions[label] = metadata.version(dist)
        except metadata.PackageNotFoundError:
            versions[label] = "not installed"
    versions["sqlite"] = sqlite3.sqlite_version
    return versions


# --------------------------------------------------------------------------- summary


def run_census(base_url: str, skip_model: bool) -> dict[str, Any]:
    """Download, scan, run the checks and return the JSON-ready summary."""
    CENSUS_DIR.mkdir(parents=True, exist_ok=True)
    timeout = httpx.Timeout(connect=30.0, read=180.0, write=120.0, pool=120.0)
    try:
        own_version = metadata.version("dicom-docs-mcp")
    except metadata.PackageNotFoundError:
        own_version = "0"
    headers = {"Cache-Control": "no-cache", "User-Agent": f"dicom-docs-mcp-census/{own_version}"}
    downloads: list[dict[str, Any]] = []
    scans: list[PartScan] = []
    c5: dict[str, Any] = {"status": "pending", "reason": "not run"}
    with httpx.Client(timeout=timeout, headers=headers, follow_redirects=True) as client:
        discovery = discover(client, base_url)
        log(f"edition {discovery.edition}; release notes file {discovery.release_notes_file}")
        for spec in PARTS:
            rel = source_rel(spec, discovery.release_notes_file)
            url = f"{base_url}/{rel}"
            log(f"[download] {spec.id} {rel}")
            info = download(client, url, CENSUS_DIR / discovery.edition / rel)
            downloads.append(
                {
                    "part": spec.id,
                    "path": rel,
                    "url": url,
                    "status": info.status,
                    "bytes": info.bytes,
                    "wire_bytes": info.wire_bytes,
                    "sha256": info.sha256,
                    "seconds": round(info.seconds, 1),
                }
            )
            log(f"[scan] {spec.id} {info.bytes / 1e6:.1f} MB")
            scan = scan_part(CENSUS_DIR / discovery.edition / rel, spec.id)
            scan.rel_path = rel
            scans.append(scan)
            log(
                f"  {sum(scan.counts.values()) + sum(scan.special.values()):,} elements in "
                f"{scan.seconds:.1f}s; subtitle: {scan.subtitle or scan.title}"
                + (f"; ERROR {scan.error}" if scan.error else "")
            )
            if spec.id == GZIP_PROBE_PART:
                log("[check] C5 gzip transfer")
                c5 = check_c5(client, url)
    failed = [f"{scan.part} ({scan.rel_path}): {scan.error}" for scan in scans if scan.error]
    if failed:
        raise CensusError("XML scan failed: " + "; ".join(failed))
    log("[check] C1 FTS5 and pyright")
    c1 = check_c1()
    if skip_model:
        c4: dict[str, Any] = {"status": "pending", "reason": "skipped with --skip-model"}
    else:
        log("[check] C4 fastembed model load and throughput")
        c4 = check_c4(DEFAULT_LOCAL_EMBEDDING_MODEL, MODEL_CACHE_DIR)
    return build_summary(base_url, discovery, downloads, scans, c1, c4, c5)


def build_summary(
    base_url: str,
    discovery: Discovery,
    downloads: list[dict[str, Any]],
    scans: list[PartScan],
    c1: dict[str, Any],
    c4: dict[str, Any],
    c5: dict[str, Any],
) -> dict[str, Any]:
    """Combine the per-part scans and the checks into one JSON-ready dictionary."""
    catalog = {part.id: part for part in PARTS}
    parts_json: list[dict[str, Any]] = []
    for scan in scans:
        spec = catalog[scan.part]
        parsed = parse_subtitle(scan.subtitle or "") if spec.number is not None else None
        title_match = EDITION.search(scan.title or "") if spec.number is None else None
        ns_totals: Counter[str] = Counter()
        for (namespace, _local), count in scan.counts.items():
            ns_totals[namespace] += count
        parts_json.append(
            {
                "part": scan.part,
                "folder": spec.folder,
                "catalog_title": spec.title,
                "path": scan.rel_path,
                "bytes": scan.bytes,
                "seconds": round(scan.seconds, 1),
                "title": scan.title,
                "subtitle": scan.subtitle,
                "book_label": scan.book_label,
                "date_para": scan.date_para,
                "edition": parsed[1] if parsed else (title_match.group(1) if title_match else None),
                "subtitle_number": parsed[0].lstrip("0") if parsed else None,
                "subtitle_title": parsed[2] if parsed else scan.subtitle,
                "elements": sum(scan.counts.values()) + sum(scan.special.values()),
                "namespaces": dict(sorted(ns_totals.items())),
                "counts": {tag_key(ns, local): n for (ns, local), n in sorted(scan.counts.items())},
                "special": dict(scan.special),
                "commented_out": dict(scan.commented_out.most_common()),
                "xhtml": dict(scan.xhtml),
                "cals_only": dict(scan.cals),
                "row_groups": dict(sorted(scan.row_groups.items())),
                "zwsp_text_nodes": scan.zwsp_text_nodes,
                "tables": {
                    "table": scan.tables,
                    "table_without_xml_id": scan.tables_without_id,
                    "table_without_caption": scan.tables_without_caption,
                    "informaltable": scan.informal,
                    "informaltable_without_xml_id": scan.informal_without_id,
                    "without_header_row": scan.tables_without_header,
                    "with_tag_column": scan.tables_tag_column,
                    "max_rowspan": scan.max_rowspan,
                    "max_colspan": scan.max_colspan,
                },
                "sections": {
                    "chapter": scan.chapters,
                    "section": scan.sections,
                    "empty_label": scan.empty_label,
                    "empty_label_examples": scan.empty_label_examples,
                    "untrimmed_labels": scan.untrimmed_labels,
                    "status_numeric": scan.status_numeric,
                    "status_match_by_offset": {
                        str(k): v for k, v in sorted(scan.status_match.items())
                    },
                    "status_mismatch_examples": scan.status_mismatch_examples,
                },
                "paras": scan.paras,
                "paras_without_xml_id": scan.paras_without_id,
                "tag_header_signatures": [
                    {"header": list(signature), "count": count}
                    for signature, count in scan.tag_header_signatures.most_common()
                ],
                "picks": {key: value.to_json() for key, value in scan.picks.items()},
                "first_table": scan.first_table.to_json() if scan.first_table else None,
                "registry_tables": {
                    key: value.to_json() for key, value in scan.registry_tables.items()
                },
                "tag_tables": [value.to_json() for value in scan.tag_tables],
                "error": scan.error,
            }
        )

    namespaces: dict[str, dict[str, int]] = {}
    element_totals: Counter[str] = Counter()
    element_parts: dict[str, set[str]] = {}
    for part in parts_json:
        for namespace, count in part["namespaces"].items():
            namespaces.setdefault(namespace, {})[part["part"]] = count
        for key, count in part["counts"].items():
            element_totals[key] += count
            element_parts.setdefault(key, set()).add(part["part"])
    by_element: dict[str, dict[str, Any]] = {}
    for key, total in element_totals.most_common():
        by_element[key] = {"total": total, "parts": len(element_parts[key])}
    for part in parts_json:
        for key, count in part["counts"].items():
            by_element[key][part["part"]] = count

    cals_total = Counter()
    row_groups_total = Counter()
    xhtml_total = Counter()
    for part in parts_json:
        cals_total.update(part["cals_only"])
        row_groups_total.update(part["row_groups"])
        xhtml_total.update(part["xhtml"])
    cals_groups = {
        group: count
        for group, count in sorted(row_groups_total.items())
        if group.partition("<")[2] in CALS_CONTAINERS
    }
    xhtml_table_elements = {
        name: xhtml_total[name] for name in sorted(XHTML_TABLE_ELEMENTS & xhtml_total.keys())
    }

    editions = Counter(part["edition"] for part in parts_json)
    title_mismatches = [
        {"part": part["part"], "catalog": part["catalog_title"], "subtitle": part["subtitle_title"]}
        for part in parts_json
        if part["subtitle_title"] != part["catalog_title"]
    ]
    number_mismatches = [
        {"part": part["part"], "subtitle_number": part["subtitle_number"]}
        for part in parts_json
        if part["subtitle_number"] is not None
        and part["subtitle_number"] != part["part"].removeprefix("PS3.").lstrip("0")
    ]
    sizes = []
    for item in downloads:
        plan_mb = PLAN_SIZES_MB.get(item["part"])
        mb = item["bytes"] / 1e6
        sizes.append(
            {
                "part": item["part"],
                "bytes": item["bytes"],
                "mb": round(mb, 2),
                "plan_mb": plan_mb,
                "delta_pct": round(100 * (mb - plan_mb) / plan_mb, 1) if plan_mb else None,
            }
        )
    total_bytes = sum(item["bytes"] for item in downloads)
    return {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "tool": "tools/census.py",
        "base_url": base_url,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor() or platform.machine(),
        "cpu_count": os.cpu_count(),
        "edition": discovery.edition,
        "release_notes_file": discovery.release_notes_file,
        "release_notes_listing": discovery.listing_names,
        "edition_source": discovery.source,
        "downloads": downloads,
        "sizes": sizes,
        "total_bytes": total_bytes,
        "total_mb": round(total_bytes / 1e6, 1),
        "parts": parts_json,
        "totals": {
            "elements": sum(part["elements"] for part in parts_json),
            "by_namespace": {ns: sum(per_part.values()) for ns, per_part in namespaces.items()},
            "by_element": by_element,
        },
        "namespaces_per_part": namespaces,
        "cals_verdict": {
            "cals_only_elements": dict(sorted(cals_total.items())),
            "row_groups_total": dict(sorted(row_groups_total.items())),
            "cals_row_groups": cals_groups,
            "xhtml_elements": dict(sorted(xhtml_total.items())),
            "xhtml_table_elements": xhtml_table_elements,
            "cals_found": bool(cals_total) or bool(cals_groups),
            "xhtml_tables_found": bool(xhtml_table_elements),
        },
        "editions": {
            "counts": dict(editions),
            "mixed": len(editions) > 1,
            "title_mismatches": title_mismatches,
            "number_mismatches": number_mismatches,
        },
        "checks": {"c1": c1, "c4": c4, "c5": c5},
        "versions": installed_versions(),
    }


# --------------------------------------------------------------------------- rendering


def fmt_int(value: Any) -> str:
    """Format an integer with thousands separators; anything else becomes an empty string."""
    return f"{value:,}" if isinstance(value, int) else ""


def md_cell(value: Any) -> str:
    """Escape one Markdown table cell."""
    return str("" if value is None else value).replace("|", "\\|").replace("\n", " ")


def md_table(headers: list[str], rows: list[list[Any]]) -> str:
    """Render a Markdown table."""
    head = "| " + " | ".join(md_cell(h) for h in headers) + " |"
    rule = "|" + "|".join("---" for _ in headers) + "|"
    body = ["| " + " | ".join(md_cell(c) for c in row) + " |" for row in rows]
    return "\n".join([head, rule, *body])


def table_line(part: str, info: dict[str, Any]) -> str:
    """One line per table: part, xml:id, label, section, caption, size and header cells.

    The caption is cut at ``CAPTION_MAX`` and every header cell at ``CELL_MAX`` characters.
    """
    ident = f"`{info['xml_id']}`" if info.get("xml_id") else "(no xml:id)"
    kind = "" if info.get("kind") == "table" else f" ({info['kind']})"
    label = f", label {info['label']}" if info.get("label") else ""
    section = f", section {info['section_label']}" if info.get("section_label") else ""
    caption = clip(info.get("caption") or "(no caption)", CAPTION_MAX)
    ret = f", {info['ret_rows']} rows with RET" if info.get("ret_rows") else ""
    return (
        f'- {part} {ident}{kind}{label}{section} - caption: "{caption}" - '
        f"{info['n_rows']} rows x {info['n_cols']} cols{ret} - "
        f"header: {format_header(info['header'], CELL_MAX)}"
    )


def render_header(summary: dict[str, Any]) -> list[str]:
    """Title and provenance."""
    versions = summary["versions"]
    return [
        "# DICOM Standard source structure - census notes",
        "",
        f"Generated by `tools/census.py` on {summary['generated_at']} "
        f"for edition **{summary['edition']}** from `{summary['base_url']}/`.",
        "",
        f"Environment: {summary['platform']}, {summary['cpu_count']} logical CPUs, "
        f"Python {versions['python']}, SQLite {versions['sqlite']}. Reference for §2.1, §2.2 and "
        "§5.7 of `.kilo/plans/1798061266275-dicom-docs-mcp-server.md`.",
        "",
        "Only counts, element names, ids, captions and header-row labels live here; DICOM Standard "
        "text (c) NEMA is never copied into the repository and the XML stays in `.cache/`. "
        "Re-run: `uv run python tools/census.py` (network required).",
        "",
    ]


def render_downloads(summary: dict[str, Any]) -> list[str]:
    """Section 1: file sizes against §2.1."""
    downloads = {item["part"]: item for item in summary["downloads"]}
    rows = []
    for size in summary["sizes"]:
        item = downloads[size["part"]]
        plan = size["plan_mb"] if size["plan_mb"] is not None else ""
        delta = f"{size['delta_pct']:+.1f} %" if size["delta_pct"] is not None else ""
        rows.append(
            [
                size["part"],
                f"`{item['path']}`",
                fmt_int(size["bytes"]),
                f"{size['mb']:.2f}",
                plan,
                delta,
                item["sha256"][:12],
                item["status"],
            ]
        )
    headers = ["Part", "File", "Bytes", "MB", "§2.1 (MB)", "Delta", "SHA-256 (12)", "Status"]
    return [
        "## 1. Downloads",
        "",
        md_table(headers, rows),
        "",
        f"Total {fmt_int(summary['total_bytes'])} bytes = {summary['total_mb']} MB (§2.1: about "
        f"131 MB). Edition `{summary['edition']}`; release notes file "
        f"`{summary['release_notes_file']}` taken from the {summary['edition_source']}.",
        "",
    ]


def render_elements(summary: dict[str, Any]) -> list[str]:
    """Section 2: elements per namespace and part, then per element."""
    parts = [part["part"] for part in summary["parts"]]
    rows = []
    per_namespace = sorted(
        summary["namespaces_per_part"].items(), key=lambda item: -sum(item[1].values())
    )
    for namespace, per_part in per_namespace:
        rows.append(
            [f"`{ns_label(namespace)}`"]
            + [fmt_int(per_part.get(part, 0)) or "." for part in parts]
            + [fmt_int(sum(per_part.values()))]
        )
    special = {part["part"]: sum(part["special"].values()) for part in summary["parts"]}
    rows.append(
        ["comments / PIs"]
        + [fmt_int(special.get(part, 0)) or "." for part in parts]
        + [fmt_int(sum(special.values()))]
    )
    totals = [part["elements"] for part in summary["parts"]]
    rows.append(
        ["**Total**"] + [f"**{fmt_int(t)}**" for t in totals] + [f"**{fmt_int(sum(totals))}**"]
    )

    element_rows = []
    for key, entry in summary["totals"]["by_element"].items():
        namespace, local = split_name(key)
        element_rows.append(
            [f"`{local}`", ns_label(namespace), fmt_int(entry["total"]), str(entry["parts"])]
            + [fmt_int(entry.get(focus, 0)) or "." for focus in FOCUS_PARTS]
        )
    out = [
        "## 2. Element census (check C2)",
        "",
        "### 2.1 Elements per namespace and part",
        "",
        md_table(["Namespace", *parts, "Total"], rows),
        "",
    ]
    unknown = [ns for ns in summary["namespaces_per_part"] if ns not in NAMESPACE_LABELS]
    if unknown:
        out += [
            "Namespace uris without a short label: " + ", ".join(f"`{u}`" for u in unknown) + "."
        ]
        out.append("")
    out += [
        "### 2.2 Elements by local name, all parts",
        "",
        "Total count, number of components containing the element, and the counts of PS3.03, "
        "PS3.06 and PS3.16 (full per-part detail: `.cache/census/summary.json`).",
        "",
        md_table(["Element", "Namespace", "Total", "Parts", *FOCUS_PARTS], element_rows),
        "",
    ]
    return out


def render_cals(summary: dict[str, Any]) -> list[str]:
    """Section 3: CALS and XHTML verdict."""
    verdict = summary["cals_verdict"]
    cals = "**CALS table markup FOUND**" if verdict["cals_found"] else "no CALS table markup"
    if verdict["xhtml_tables_found"]:
        found = ", ".join(f"`{k}`={v}" for k, v in verdict["xhtml_table_elements"].items())
        xhtml = f"**table elements in the XHTML namespace FOUND: {found}**"
    else:
        xhtml = "no table elements in the XHTML namespace"
    groups = ", ".join(f"`{k}`={v}" for k, v in verdict["row_groups_total"].items())
    return [
        "## 3. CALS and XHTML verdict (check C2)",
        "",
        "- CALS-only elements (`tgroup`, `colspec`, `spanspec`, `row`, `entry`, `entrytbl`): "
        f"{verdict['cals_only_elements'] or 'none'}.",
        f"- `thead` / `tbody` / `tfoot` by parent element: {groups}.",
        "- `thead` / `tbody` / `tfoot` below a CALS parent (`tgroup`, `entrytbl`): "
        f"{verdict['cals_row_groups'] or 'none'}.",
        f"- Elements in the XHTML namespace (`{XHTML_NAMESPACE}`): "
        f"{verdict['xhtml_elements'] or 'none'}.",
        f"- **Verdict: {cals}; {xhtml}.** The tables use the HTML model only; decision D15 "
        "needs no CALS branch.",
        "",
    ]


def render_editions(summary: dict[str, Any]) -> list[str]:
    """Section 4: edition and subtitle of every component."""
    rows = [
        [
            part["part"],
            part["catalog_title"],
            part["book_label"] or "",
            part["edition"] or "",
            part["subtitle"] or part["title"] or "",
            "yes" if part["subtitle_title"] == part["catalog_title"] else "**NO**",
        ]
        for part in summary["parts"]
    ]
    editions = summary["editions"]
    if editions["mixed"]:
        verdict = f"**MIXED EDITIONS: {editions['counts']}**"
    else:
        verdict = f"no mixed editions: every component reports `{summary['edition']}`."
    headers = ["Part", "Catalog title", "Book label", "Edition", "Subtitle", "Title = catalog"]
    out = [
        "## 4. Edition and subtitle of every component",
        "",
        md_table(headers, rows),
        "",
        f"- {verdict}",
    ]
    for mismatch in editions["number_mismatches"]:
        number = mismatch["subtitle_number"]
        out.append(f"- Subtitle number mismatch: {mismatch['part']} reports PS3.{number}.")
    return out + [""]


def render_tables(summary: dict[str, Any]) -> list[str]:
    """Section 5: header rows (check C3)."""
    by_id = {part["part"]: part for part in summary["parts"]}
    out = [
        "## 5. Header rows (check C3)",
        "",
        "One line per table: part, xml:id, label, enclosing section, caption, size, header cells "
        "joined by ` | ` (empty cell shown as `(empty)`; several `thead` rows split by ` || `). "
        f"Captions are cut at {CAPTION_MAX} and header cells at {CELL_MAX} characters "
        "(marked with `...`).",
        "",
        "### 5.1 Tables named in the It0 brief",
        "",
    ]
    for part_id, ids in WANTED_TABLES.items():
        for table_id in ids:
            info = by_id[part_id]["picks"].get(table_id)
            out.append(
                table_line(part_id, info) if info else f"- {part_id} `{table_id}` - not found"
            )
    out += ["", "### 5.2 First registry table of PS3.6 chapters 7 and 8", ""]
    registry = by_id["PS3.06"]["registry_tables"]
    if registry:
        out.extend(table_line("PS3.06", info) for info in registry.values())
    else:
        out.append("- none found")
    out += ["", "### 5.3 Attribute-style tables: header row with a Tag column", ""]
    for part_id in TAG_COLUMN_LIMIT:
        found = by_id[part_id]["tag_tables"]
        if found:
            out.extend(table_line(part_id, info) for info in found)
        else:
            out.append(f"- {part_id}: no table with a Tag column in its header row")
    out += ["", "### 5.4 First table of every part", ""]
    for part in summary["parts"]:
        info = part["first_table"]
        out.append(table_line(part["part"], info) if info else f"- {part['part']}: no table")
    out += [
        "",
        "### 5.5 Header signatures of every table with a Tag column",
        "",
        "Distinct header rows and how often each occurs, most frequent first (8 per part); "
        f"cells are cut at {CELL_MAX} characters.",
        "",
    ]
    for part in summary["parts"]:
        signatures = part["tag_header_signatures"]
        if not signatures:
            continue
        count = part["tables"]["with_tag_column"]
        out.append(f"- **{part['part']}** - {count} table{'' if count == 1 else 's'}:")
        for signature in signatures[:8]:
            cells = " | ".join(clip(cell, CELL_MAX) or "(empty)" for cell in signature["header"])
            out.append(f"  - {signature['count']} x {cells}")
        if len(signatures) > 8:
            out.append(f"  - ... {len(signatures) - 8} more distinct header rows")
    return out + [""]


STRUCTURE_HEADERS: Final = (
    "Part",
    "table",
    "no id",
    "no caption",
    "informal",
    "no id",
    "no header",
    "Tag col.",
    "max span r/c",
    "chapter",
    "section",
    "empty label",
    "untrimmed label",
    "para no id / all",
    "U+200B nodes",
)


def render_structure(summary: dict[str, Any]) -> list[str]:
    """Section 6: per-part structure counts."""
    rows = []
    for part in summary["parts"]:
        tables, sections = part["tables"], part["sections"]
        rows.append(
            [
                part["part"],
                fmt_int(tables["table"]),
                str(tables["table_without_xml_id"]),
                str(tables["table_without_caption"]),
                fmt_int(tables["informaltable"]),
                str(tables["informaltable_without_xml_id"]),
                str(tables["without_header_row"]),
                str(tables["with_tag_column"]),
                f"{tables['max_rowspan']} / {tables['max_colspan']}",
                fmt_int(sections["chapter"]),
                fmt_int(sections["section"]),
                str(sections["empty_label"]),
                str(sections["untrimmed_labels"]),
                f"{part['paras_without_xml_id']} / {fmt_int(part['paras'])}",
                fmt_int(part["zwsp_text_nodes"]),
            ]
        )
    out = [
        "## 6. Per-part structure counts",
        "",
        md_table(list(STRUCTURE_HEADERS), rows),
        "",
        "`no header`: table-like elements without a `thead` whose first row is not all `th`. "
        "`empty label`: `chapter` and `section` elements with a missing or blank `label`. "
        "`U+200B nodes`: text nodes containing a zero-width space. Empty labels, grouped:",
        "",
    ]
    numbered = [part["part"] for part in summary["parts"] if part["part"] != RELEASE_NOTES_ID]
    examples: dict[str, list[str]] = {}
    for part in summary["parts"]:
        shown = part["sections"]["empty_label_examples"]
        for example in shown:
            examples.setdefault(example, []).append(part["part"])
        if part["sections"]["empty_label"] > len(shown):
            total = part["sections"]["empty_label"]
            out.append(f"- {part['part']}: {total} in total, {len(shown)} shown")
    for example, parts in examples.items():
        where = "all 20 parts" if parts == numbered else ", ".join(parts)
        out.append(f"- {where}: {clip(example, CAPTION_MAX)}")
    hidden = []
    for part in summary["parts"]:
        names = [f"`{name}` {count}" for name, count in (part.get("commented_out") or {}).items()]
        if names:
            hidden.append(f"{part['part']}: " + ", ".join(names[:5]))
    if hidden:
        out += ["", "Markup written inside XML comments (not part of the document):", ""]
        out.extend(f"- {line}" for line in hidden)
    return out + [""]


def render_checks(summary: dict[str, Any]) -> list[str]:
    """Section 7: checks C1, C4 and C5."""
    c1, c4, c5 = (summary["checks"][key] for key in ("c1", "c4", "c5"))
    fts5, pyright = c1["fts5"], c1["pyright"]
    yes = "yes" if fts5["available"] else "NO"
    option = "present" if fts5["fts5_compile_option"] else "absent"
    loader = "present but unused" if fts5["has_enable_load_extension"] else "absent"
    out = [
        "## 7. Checks",
        "",
        "### C1 - SQLite FTS5 and pyright under the uv-managed interpreter",
        "",
        f"- FTS5: **{yes}** - `CREATE VIRTUAL TABLE t USING fts5(x)` and a `MATCH` query succeed "
        f"under `{display_path(fts5['interpreter'])}`; SQLite library "
        f"{fts5['sqlite_library_version']}, compile option `ENABLE_FTS5` {option}.",
        f"- FTS5 is a hard requirement of the design (§2.2); `Connection.enable_load_extension` "
        f"is {loader} - nothing may depend on it.",
    ]
    if pyright.get("ran"):
        out.append(
            f"- `uv run pyright`: **ran** - pyright {pyright['version']}, {pyright['error_count']} "
            f"errors, {pyright['warning_count']} warnings, {pyright['files_analyzed']} files "
            f"analyzed, {pyright['seconds']} s, exit code {pyright['exit_code']}."
        )
        out.extend(
            f"  - {display_path(item['file'])}:{item['line']} [{item['rule']}] {item['message']}"
            for item in pyright["diagnostics"]
        )
    else:
        out.append(f"- `uv run pyright`: **not run** - {pyright.get('reason')}")
    out += ["", "### C4 - fastembed default model", ""]
    if c4["status"] == "ok":
        repos = [
            entry.removeprefix("models--").replace("--", "/")
            for entry in c4["cache_entries_after"]
            if entry.startswith("models--")
        ]
        variant = repos[0] if repos else "unknown"
        if c4.get("model_downloaded_now"):
            fetched = "model files downloaded during this run, included in that time"
        else:
            fetched = "model files were already cached"
        largest = ", ".join(c4.get("largest_files", []))
        low = c4.get("throughput_min_texts_per_second")
        high = c4.get("throughput_max_texts_per_second")
        out += [
            f"- **Loaded** `{c4['model']}` with `cache_dir={display_path(c4['cache_dir'])}` in "
            f"{c4['load_seconds']} s ({fetched}); fastembed resolved the name to the "
            f"repository `{variant}`.",
            f"- Cache on disk: {c4['cache_size_mb']} MB, symlinks not counted "
            f"(largest files: {largest}).",
            f"- Throughput on this CPU ({c4['cpu_count']} logical CPUs, device {c4['device']}): "
            f"**{c4['throughput_texts_per_second']} texts/s** (median of {c4.get('rounds')} "
            f"rounds, range {low} to {high}) - {c4['texts']} texts of about "
            f"{c4['mean_words_per_text']} words each per round, batch size 64, one warm-up "
            "batch before measuring; "
            f"vector dimension {c4['dim']}.",
        ]
    else:
        out.append(f"- **{c4['status']}** - {c4.get('reason')}")
    out += ["", "### C5 - gzip transfer", ""]
    for label in ("identity", "gzip"):
        entry = c5.get(label) or {}
        if "error" in entry:
            out.append(f"- `Accept-Encoding: {label}`: failed - {entry['error']}")
            continue
        encoding = entry["content_encoding"] or "none"
        out.append(
            f"- `Accept-Encoding: {label}`: status {entry['status']}, "
            f"`Content-Encoding: {encoding}`, `Content-Length: {entry['content_length']}`, "
            f"{fmt_int(entry['wire_bytes'])} bytes on the wire, "
            f"{fmt_int(entry['decoded_bytes'])} bytes decoded, {entry['seconds']} s."
        )
    if c5.get("wire_ratio") is not None:
        same = "yes" if c5["same_content"] else "NO"
        out.append(
            f"- gzip saves {100 - c5['wire_ratio'] * 100:.1f} % of the transfer; "
            f"the decoded content is identical: {same}."
        )
    out += [
        "",
        "Note for the downloader (It10): httpx sends `Accept-Encoding: gzip, deflate` by default, "
        "so `Content-Length` is then the compressed size. Compare the decoded byte count with an "
        "`identity` HEAD (as this census does) or request `identity` explicitly.",
        "",
    ]
    return out


def render_versions(summary: dict[str, Any]) -> list[str]:
    """Section 8: installed versions."""
    versions = summary["versions"]
    rows = [[label, f"`{versions.get(label, '')}`"] for label, _dist in VERSION_DISTS]
    rows.append(["sqlite", f"`{versions['sqlite']}`"])
    return [
        "## 8. Installed versions",
        "",
        f"Python `{versions['python']}`; the distributions below are resolved by `uv.lock`:",
        "",
        md_table(["Component", "Version"], rows),
        "",
    ]


def render_differences(summary: dict[str, Any]) -> list[str]:
    """Section 9: what the real data says against §2.1."""
    items = []
    big = [
        f"{size['part']} {size['mb']} MB vs {size['plan_mb']} MB ({size['delta_pct']:+.1f} %)"
        for size in summary["sizes"]
        if size["delta_pct"] is not None and abs(size["delta_pct"]) >= 15
    ]
    if big:
        items.append("File sizes differ from §2.1 by 15 % or more: " + "; ".join(big) + ".")
    else:
        items.append(
            f"File sizes agree with §2.1 within 15 % for every part ({summary['total_mb']} MB)."
        )
    verdict = summary["cals_verdict"]
    if verdict["cals_found"] or verdict["xhtml_tables_found"]:
        items.append("CALS or XHTML-namespace table elements exist (section 3): revisit D15.")
    else:
        items.append("No CALS and no XHTML-namespace table element: the HTML model is confirmed.")
    editions = summary["editions"]
    if editions["mixed"]:
        items.append(f"Mixed editions: {editions['counts']}.")
    else:
        items.append(f"No mixed editions: every component reports {summary['edition']}.")
    if editions["title_mismatches"]:
        pairs = ", ".join(
            f"{m['part']} catalog '{m['catalog']}' vs subtitle '{m['subtitle']}'"
            for m in editions["title_mismatches"]
        )
        items.append("Titles in the subtitles differ from the catalog: " + pairs + ".")
    else:
        items.append("The catalog titles in `constants.py` equal the titles in every subtitle.")
    by_id = {part["part"]: part for part in summary["parts"]}
    part03 = by_id["PS3.03"]
    t3 = part03["tables"]
    items.append(
        f"PS3.03 has {t3['table']} `table`, {t3['informaltable']} `informaltable` and "
        f"{part03['paras_without_xml_id']} of {fmt_int(part03['paras'])} `para` without xml:id "
        "(§2.1: 1133, 68 and 45)."
    )
    hidden = part03.get("commented_out") or {}
    if hidden:
        preferred = ["informaltable", "table", "tr", "td", "para"]
        order = [name for name in preferred if name in hidden]
        order += [name for name in hidden if name not in preferred]
        listed = ", ".join(f"`{name}` {hidden[name]}" for name in order[:6])
        items.append(
            "Markup inside XML comments of PS3.03 (a text search counts it, a parser does not): "
            f"{listed}."
        )
    for part_id in ("PS3.03", "PS3.06"):
        sections = by_id[part_id]["sections"]
        matches = sections["status_match_by_offset"]
        numeric = sections["status_numeric"]
        total = sections["chapter"] + sections["section"]
        if not matches:
            continue
        best = max(matches, key=lambda offset: matches[offset])
        described = ", ".join(
            f"offset {int(offset):+d}: {count}"
            for offset, count in sorted(matches.items(), key=str)
        )
        items.append(
            f"{part_id} `status` attribute against nesting depth (chapter = 1), "
            f"{numeric} of {total} chapters/sections with a numeric status - "
            f"matching at {described}; the best offset ({int(best):+d}) leaves "
            f"{numeric - matches[best]} mismatches."
        )
    empty = sum(part["sections"]["empty_label"] for part in summary["parts"])
    blank = sum(part["tables"]["informaltable_without_xml_id"] for part in summary["parts"])
    informal = sum(part["tables"]["informaltable"] for part in summary["parts"])
    unlabelled = sum(part["tables"]["table_without_xml_id"] for part in summary["parts"])
    zwsp = sum(part["zwsp_text_nodes"] for part in summary["parts"])
    items.append(
        f"Totals over all components: {empty} chapters/sections with an empty label, {blank} "
        f"of {informal} informal tables and {unlabelled} `table` elements without xml:id, "
        f"{zwsp} text nodes containing U+200B."
    )
    spans = [
        (part["tables"]["max_rowspan"], part["tables"]["max_colspan"], part["part"])
        for part in summary["parts"]
    ]
    widest_row = max(spans)
    widest_col = max(spans, key=lambda span: span[1])
    items.append(
        f"Spans: largest rowspan {widest_row[0]} ({widest_row[2]}), largest colspan "
        f"{widest_col[1]} ({widest_col[2]}); PS3.03 reaches {part03['tables']['max_rowspan']} and "
        f"{part03['tables']['max_colspan']} (§2.1 names rowspan 26 and colspan 3)."
    )
    for namespace, per_part in summary["namespaces_per_part"].items():
        if namespace == DOCBOOK_NAMESPACE:
            continue
        present = ", ".join(f"{part} {count:,}" for part, count in per_part.items() if count)
        items.append(
            f"Elements outside the DocBook namespace - `{namespace}` ({ns_label(namespace)}): "
            f"{present}; match elements namespace-aware."
        )
    return ["## 9. Differences from plan §2.1", "", *(f"- {item}" for item in items), ""]


def render_notes(summary: dict[str, Any]) -> list[str]:
    """Return the complete notes document."""
    lines = render_header(summary)
    for section in (
        render_downloads,
        render_elements,
        render_cals,
        render_editions,
        render_tables,
        render_structure,
        render_checks,
        render_versions,
        render_differences,
    ):
        lines.extend(section(summary))
    return lines


def render_console(summary: dict[str, Any]) -> list[str]:
    """Return the compact report printed to stdout (the notes without the element tables)."""
    lines = [
        f"Edition {summary['edition']} - {summary['total_mb']} MB, "
        f"{fmt_int(summary['totals']['elements'])} elements in {len(summary['parts'])} components.",
        "",
    ]
    for section in (render_cals, render_editions, render_tables, render_checks):
        lines.extend(section(summary))
    lines.extend(render_differences(summary))
    return lines


# --------------------------------------------------------------------------- entry point


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    """Parse the command line."""
    parser = argparse.ArgumentParser(
        description="Census of the DocBook XML source of the DICOM Standard (checks C1-C5)."
    )
    parser.add_argument(
        "--base-url", default=DEFAULT_SOURCE_BASE_URL, help="source base URL (default: %(default)s)"
    )
    parser.add_argument(
        "--skip-model",
        action="store_true",
        help="do not run check C4 (model download and throughput)",
    )
    parser.add_argument(
        "--render-only",
        action="store_true",
        help="only re-render the notes from summary.json (no download, scan or checks)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Run the census (or re-render the notes) and return the exit code."""
    args = parse_args(argv)
    for stream, errors in ((sys.stdout, "replace"), (sys.stderr, "backslashreplace")):
        if isinstance(stream, io.TextIOWrapper):
            stream.reconfigure(encoding="utf-8", errors=errors)
    try:
        if args.render_only:
            summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
            summary["generated_at"] = datetime.now(UTC).isoformat(timespec="seconds")
        else:
            summary = run_census(args.base_url, args.skip_model)
            SUMMARY_PATH.write_text(
                json.dumps(summary, indent=1, ensure_ascii=False) + "\n", encoding="utf-8"
            )
        NOTES_PATH.parent.mkdir(parents=True, exist_ok=True)
        notes = "\n".join(render_notes(summary)).rstrip("\n") + "\n"
        NOTES_PATH.write_text(notes, encoding="utf-8", newline="\n")
        print("\n".join(render_console(summary)))
    except (CensusError, httpx.HTTPError, OSError, ValueError) as exc:
        log(f"error: {type(exc).__name__}: {exc}")
        return 1
    log(f"notes: {display_path(NOTES_PATH)}")
    log(f"summary: {display_path(SUMMARY_PATH)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
