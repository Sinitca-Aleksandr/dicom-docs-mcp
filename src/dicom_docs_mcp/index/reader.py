"""The read-only, thread-safe index reader (plan §5.2-§5.5; iteration It9).

:class:`IndexReader` opens a finished index directory (``READY``, ``index.db``,
``vectors.f32``), validates it (READY content, ``schema_version``, vector size, chunk count) and
answers typed queries. Every thread gets its own read-only SQLite connection (§7.4: SQLite
connections never cross threads); the vector matrix is one shared read-only memory map. The
reader never writes. Record types the schema cannot fully store (``UidRecord.table_id``,
``CodeRecord.part``, ``IodModuleRecord`` names and ``SopClassRecord.iod_section_id``) come back
as the row dataclasses of this module; every other record reads back as its docbook type.
"""

from __future__ import annotations

import json
import logging
import sqlite3
import threading
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final
from urllib.parse import quote

from dicom_docs_mcp.constants import SCHEMA_VERSION
from dicom_docs_mcp.docbook.records import (
    AnchorRecord,
    ContextGroupRecord,
    DataElementRecord,
    IodRecord,
    PlaceholderElementRecord,
    SectionRecord,
    TableRecord,
    UsageRecord,
)
from dicom_docs_mcp.index import fts
from dicom_docs_mcp.index.errors import IndexCorruptError, IndexNotReadyError, IndexVersionError
from dicom_docs_mcp.index.schema import DB_FILE_NAME, READY_FILE_NAME
from dicom_docs_mcp.index.vectors import VECTOR_FILE_NAME, VectorMatrix

__all__ = [
    "ChunkRow",
    "CodeRow",
    "IodModuleRow",
    "IndexReader",
    "ModuleRow",
    "PartRow",
    "SopClassRow",
    "UidRow",
    "WarningRow",
]

logger: Final = logging.getLogger("dicom_docs_mcp.index.reader")

_CHUNK_COLUMNS: Final = (
    "chunk_id, part, section_id, anchor_id, kind, ord, context_hdr, text, embed_text, tags, "
    "token_count, content_hash, is_generic"
)

_REQUIRED_READY_KEYS: Final = frozenset({"chunk_count", "dim", "embedding_fingerprint", "built_at"})


@dataclass(frozen=True, slots=True)
class ChunkRow:
    """One row of the ``chunks`` table with its stored FTS tag tokens."""

    chunk_id: int
    part: str
    section_id: str
    anchor_id: str
    kind: str
    ord: int
    context_hdr: str
    text: str
    embed_text: str
    tags: tuple[str, ...]
    token_count: int
    content_hash: str
    is_generic: bool


@dataclass(frozen=True, slots=True)
class WarningRow:
    """One entry of a part's ``warnings_json`` list."""

    section_id: str
    message: str


@dataclass(frozen=True, slots=True)
class PartRow:
    """One row of the ``parts`` table; ``number`` is ``None`` for the release notes."""

    part: str
    number: int | None
    title: str
    xml_id: str
    sha256: str | None
    bytes: int | None
    extracted_at: str | None
    status: str | None
    warnings: tuple[WarningRow, ...]


@dataclass(frozen=True, slots=True)
class UidRow:
    """One row of the ``uids`` table; the schema stores no ``table_id`` (plan §5.4)."""

    uid: str
    name: str
    uid_type: str
    part: str
    section_id: str
    anchor_id: str


@dataclass(frozen=True, slots=True)
class CodeRow:
    """One row of the ``codes`` table; the schema stores no ``part`` (plan §5.4)."""

    cid: str
    code_value: str
    scheme: str
    meaning: str
    retired: bool


@dataclass(frozen=True, slots=True)
class SopClassRow:
    """One row of the ``sop_classes`` table; the IOD link is the resolved ``iod_id``."""

    uid: str
    name: str
    iod_id: int | None
    part: str
    section_id: str


@dataclass(frozen=True, slots=True)
class ModuleRow:
    """One row of the ``modules`` or ``macros`` table."""

    module_id: int
    name: str
    part: str
    section_id: str


@dataclass(frozen=True, slots=True)
class IodModuleRow:
    """One row of the ``iod_modules`` table; names resolve through ``ModuleRow`` and ``iod``."""

    iod_id: int
    module_id: int
    ie: str
    usage: str
    reference_id: str


def _chunk_row(row: tuple[Any, ...]) -> ChunkRow:
    """Build a :class:`ChunkRow` from one ``chunks`` row in :data:`_CHUNK_COLUMNS` order."""
    return ChunkRow(
        chunk_id=int(row[0]),
        part=str(row[1]),
        section_id=str(row[2]),
        anchor_id=str(row[3]),
        kind=str(row[4]),
        ord=int(row[5]),
        context_hdr=str(row[6]),
        text=str(row[7]),
        embed_text=str(row[8]),
        tags=tuple(str(row[9]).split()) if row[9] else (),
        token_count=int(row[10]),
        content_hash=str(row[11]),
        is_generic=bool(row[12]),
    )


def _section_record(row: tuple[Any, ...]) -> SectionRecord:
    """Build a :class:`SectionRecord` from one ``sections`` row (query order fixed below)."""
    return SectionRecord(
        part=str(row[0]),
        section_id=str(row[1]),
        label=str(row[2]),
        title=str(row[3]),
        breadcrumb=str(row[4]),
        parent_id=str(row[5]),
        depth=int(row[6]),
        ord=int(row[7]),
        text_md=str(row[8]),
        embed_prose=bool(row[9]),
        kind=str(row[10]),
        role=str(row[11]),
    )


_SECTION_QUERY: Final = (
    "SELECT part, section_id, label, title, breadcrumb, parent_id, depth, ord, text_md, "
    "embed_prose, kind, role FROM sections"
)


class IndexReader:
    """Read-only access to a finished index directory (plan §5.3-§5.5).

    Use :meth:`open`; every query runs on the read-only connection of the calling thread and
    :meth:`close` releases the vector matrix and all tracked connections. The reader never
    writes.
    """

    __slots__ = ("_closed", "_conns", "_db_path", "_index_dir", "_local", "_lock", "_matrix")

    _index_dir: Path
    _db_path: Path
    _local: threading.local
    _conns: list[sqlite3.Connection]
    _lock: threading.Lock
    _matrix: VectorMatrix | None
    _closed: bool

    def __init__(self, index_dir: Path, db_path: Path) -> None:
        """Initialize the thread-local state; use :meth:`open` normally."""
        self._index_dir = index_dir
        self._db_path = db_path
        self._local = threading.local()
        self._conns = []
        self._lock = threading.Lock()
        self._matrix = None
        self._closed = False

    @classmethod
    def open(cls, index_dir: Path) -> IndexReader:
        """Validate and open the index directory ``index_dir`` (plan §5.2).

        Raises :class:`IndexNotReadyError` without a ``READY`` file,
        :class:`IndexVersionError` on a schema mismatch and :class:`IndexCorruptError` on bad
        READY content, a missing database or vector file, a chunk/vector count mismatch or a
        wrong vector file size.
        """
        index_dir = Path(index_dir)
        ready_path = index_dir / READY_FILE_NAME
        if not ready_path.is_file():
            raise IndexNotReadyError(
                f"no {READY_FILE_NAME} file at {ready_path}; the index is not built or not "
                "finalized — run the build and wait for READY"
            )
        try:
            ready_raw: object = json.loads(ready_path.read_text(encoding="utf-8"))
        except (OSError, ValueError, UnicodeDecodeError) as exc:
            raise IndexCorruptError(
                f"the {READY_FILE_NAME} file {ready_path} is not readable UTF-8 JSON: {exc}; "
                "rebuild the index"
            ) from exc
        if not isinstance(ready_raw, dict):
            raise IndexCorruptError(
                f"the {READY_FILE_NAME} file {ready_path} must hold a JSON object, got "
                f"{type(ready_raw).__name__}; rebuild the index"
            )
        missing = sorted(_REQUIRED_READY_KEYS - ready_raw.keys())
        if missing:
            raise IndexCorruptError(
                f"the {READY_FILE_NAME} file {ready_path} is missing the keys {missing}; "
                "rebuild the index"
            )
        chunk_count = ready_raw["chunk_count"]
        dim = ready_raw["dim"]
        if not isinstance(chunk_count, int) or isinstance(chunk_count, bool) or chunk_count < 0:
            raise IndexCorruptError(
                f"{READY_FILE_NAME} chunk_count must be a non-negative integer, got "
                f"{chunk_count!r}; rebuild the index"
            )
        if not isinstance(dim, int) or isinstance(dim, bool) or dim < 1:
            raise IndexCorruptError(
                f"{READY_FILE_NAME} dim must be a positive integer, got {dim!r}; rebuild the index"
            )
        db_path = index_dir / DB_FILE_NAME
        vectors_path = index_dir / VECTOR_FILE_NAME
        if not db_path.is_file():
            raise IndexCorruptError(
                f"{READY_FILE_NAME} exists but {db_path} is missing; rebuild the index"
            )
        if not vectors_path.is_file():
            raise IndexCorruptError(
                f"{READY_FILE_NAME} exists but {vectors_path} is missing; rebuild the index"
            )
        reader = cls(index_dir, db_path)
        try:
            meta = reader.meta()
            if meta.get("schema_version") != str(SCHEMA_VERSION):
                raise IndexVersionError(
                    f"the index at {index_dir} was built with schema_version "
                    f"{meta.get('schema_version')!r} but this program reads schema_version "
                    f"{SCHEMA_VERSION}; rebuild the index"
                )
            if meta.get("embedding_dim") != str(dim):
                raise IndexCorruptError(
                    f"{READY_FILE_NAME} dim {dim} disagrees with meta.embedding_dim "
                    f"{meta.get('embedding_dim')!r}; rebuild the index"
                )
            n_chunks = reader.chunk_count
            if chunk_count != n_chunks:
                raise IndexCorruptError(
                    f"{READY_FILE_NAME} says {chunk_count} chunks but the database holds "
                    f"{n_chunks}; rebuild the index"
                )
            reader._matrix = VectorMatrix.open(vectors_path, n_chunks, dim)
        except BaseException:
            reader.close()
            raise
        logger.debug("opened the index at %s (%d chunks)", index_dir, n_chunks)
        return reader

    @property
    def vector_matrix(self) -> VectorMatrix:
        """The shared read-only vector matrix of the index."""
        if self._closed or self._matrix is None:
            raise IndexNotReadyError(
                "the IndexReader is closed; open it again to query the vector matrix"
            )
        return self._matrix

    @property
    def chunk_count(self) -> int:
        """Number of chunks (== vector matrix rows) of the index."""
        row = self.connection().execute("SELECT COUNT(*) FROM chunks").fetchone()
        return int(row[0]) if row is not None else 0

    def meta(self) -> dict[str, str]:
        """Return the ``meta`` rows of the index as a dict."""
        rows = self.connection().execute("SELECT key, value FROM meta").fetchall()
        return {str(row[0]): str(row[1]) for row in rows}

    def connection(self) -> sqlite3.Connection:
        """Return the read-only SQLite connection of the calling thread, creating it on use.

        The connection is bound to this thread (§7.4); do not pass it to another thread.
        """
        if self._closed:
            raise IndexNotReadyError("the IndexReader is closed; open it again to query the index")
        conn: sqlite3.Connection | None = getattr(self._local, "conn", None)
        if conn is None:
            conn = self._open_readonly_connection()
            self._local.conn = conn
            with self._lock:
                self._conns.append(conn)
        return conn

    def _open_readonly_connection(self) -> sqlite3.Connection:
        """Open one ``mode=ro`` connection to the index database (percent-encoded URI)."""
        uri = "file:" + quote(self._db_path.as_posix(), safe="/:") + "?mode=ro"
        return sqlite3.connect(uri, uri=True)

    def part(self, part: str) -> PartRow | None:
        """Return the header row of ``part``, or ``None`` when the part is unknown."""
        row = (
            self.connection()
            .execute(
                "SELECT part, number, title, xml_id, sha256, bytes, extracted_at, status, "
                "warnings_json FROM parts WHERE part = ?",
                (part,),
            )
            .fetchone()
        )
        if row is None:
            return None
        number = int(row[1]) if row[1] is not None else None
        try:
            raw_warnings = json.loads(str(row[8])) if row[8] else []
        except ValueError as exc:
            raise IndexCorruptError(
                f"parts.warnings_json of part {row[0]!r} is not valid JSON: {exc}; "
                "rebuild the index"
            ) from exc
        if not isinstance(raw_warnings, list):
            raise IndexCorruptError(
                f"parts.warnings_json of part {row[0]!r} must be a JSON list, got "
                f"{type(raw_warnings).__name__}; rebuild the index"
            )
        warnings = tuple(
            WarningRow(
                section_id=str(entry.get("section_id", "")), message=str(entry.get("message", ""))
            )
            for entry in raw_warnings
        )
        return PartRow(
            part=str(row[0]),
            number=number,
            title=str(row[2]),
            xml_id=str(row[3]),
            sha256=str(row[4]) if row[4] is not None else None,
            bytes=int(row[5]) if row[5] is not None else None,
            extracted_at=str(row[6]) if row[6] is not None else None,
            status=str(row[7]) if row[7] is not None else None,
            warnings=warnings,
        )

    def anchors(self, part: str) -> list[AnchorRecord]:
        """Return the anchors of ``part`` in insertion order."""
        rows = (
            self.connection()
            .execute(
                "SELECT part, xml_id, kind, label, title, section_id FROM anchors "
                "WHERE part = ? ORDER BY rowid",
                (part,),
            )
            .fetchall()
        )
        return [
            AnchorRecord(
                part=str(row[0]),
                xml_id=str(row[1]),
                kind=str(row[2]),
                label=str(row[3]),
                title=str(row[4]),
                section_id=str(row[5]),
            )
            for row in rows
        ]

    def section(self, part: str, section_id: str) -> SectionRecord | None:
        """Return one section, or ``None`` when it does not exist."""
        row = (
            self.connection()
            .execute(f"{_SECTION_QUERY} WHERE part = ? AND section_id = ?", (part, section_id))
            .fetchone()
        )
        return _section_record(row) if row is not None else None

    def sections_by_part(self, part: str) -> list[SectionRecord]:
        """Return all sections of ``part`` in document order (``ord``)."""
        rows = (
            self.connection()
            .execute(f"{_SECTION_QUERY} WHERE part = ? ORDER BY ord", (part,))
            .fetchall()
        )
        return [_section_record(row) for row in rows]

    def table(self, part: str, table_id: str) -> TableRecord | None:
        """Return one table with its grid, or ``None`` when it does not exist."""
        row = (
            self.connection()
            .execute(
                "SELECT part, table_id, section_id, label, caption, role, header_json, rows_json, "
                "markdown FROM tables WHERE part = ? AND table_id = ?",
                (part, table_id),
            )
            .fetchone()
        )
        if row is None:
            return None
        try:
            header_cells = json.loads(str(row[6])) if row[6] else []
        except ValueError as exc:
            raise IndexCorruptError(
                f"tables.header_json of table {row[0]!r}/{row[1]!r} is not valid JSON: {exc}; "
                "rebuild the index"
            ) from exc
        try:
            raw_rows = json.loads(str(row[7])) if row[7] else []
        except ValueError as exc:
            raise IndexCorruptError(
                f"tables.rows_json of table {row[0]!r}/{row[1]!r} is not valid JSON: {exc}; "
                "rebuild the index"
            ) from exc
        if not isinstance(header_cells, list) or not isinstance(raw_rows, list):
            raise IndexCorruptError(
                f"tables.header_json and rows_json of table {row[0]!r}/{row[1]!r} must be JSON "
                f"lists, got {type(header_cells).__name__} and {type(raw_rows).__name__}; "
                "rebuild the index"
            )
        header = tuple(str(cell) for cell in header_cells)
        rows = tuple(tuple(str(cell) for cell in raw_row) for raw_row in raw_rows)
        return TableRecord(
            part=str(row[0]),
            table_id=str(row[1]),
            section_id=str(row[2]),
            label=str(row[3]),
            caption=str(row[4]),
            role=str(row[5]),
            header=header,
            rows=rows,
            markdown=str(row[8]),
        )

    def get_chunk(self, chunk_id: int) -> ChunkRow | None:
        """Return one chunk, or ``None`` when the id does not exist."""
        row = (
            self.connection()
            .execute(f"SELECT {_CHUNK_COLUMNS} FROM chunks WHERE chunk_id = ?", (chunk_id,))
            .fetchone()
        )
        return _chunk_row(row) if row is not None else None

    def chunks_by_ids(self, ids: Iterable[int]) -> list[ChunkRow]:
        """Return the chunks with the given ids, ordered by ``chunk_id``."""
        id_list = [int(chunk_id) for chunk_id in ids]
        if not id_list:
            return []
        placeholders = ",".join("?" * len(id_list))
        rows = (
            self.connection()
            .execute(
                f"SELECT {_CHUNK_COLUMNS} FROM chunks WHERE chunk_id IN ({placeholders}) "
                "ORDER BY chunk_id",
                id_list,
            )
            .fetchall()
        )
        return [_chunk_row(row) for row in rows]

    def chunk_tags(self, chunk_id: int) -> tuple[int, ...]:
        """Return the packed tag values linked to one chunk."""
        rows = (
            self.connection()
            .execute(
                "SELECT tag_int FROM chunk_tags WHERE chunk_id = ? ORDER BY tag_int", (chunk_id,)
            )
            .fetchall()
        )
        return tuple(int(row[0]) for row in rows)

    def chunk_iods(self, chunk_id: int) -> list[int]:
        """Return the IOD ids linked to one chunk."""
        rows = (
            self.connection()
            .execute(
                "SELECT iod_id FROM chunk_iods WHERE chunk_id = ? ORDER BY iod_id", (chunk_id,)
            )
            .fetchall()
        )
        return [int(row[0]) for row in rows]

    def chunk_modalities(self, chunk_id: int) -> list[str]:
        """Return the modalities linked to one chunk."""
        rows = (
            self.connection()
            .execute(
                "SELECT modality FROM chunk_modalities WHERE chunk_id = ? ORDER BY modality",
                (chunk_id,),
            )
            .fetchall()
        )
        return [str(row[0]) for row in rows]

    def data_element(self, tag_int: int) -> DataElementRecord | None:
        """Return one registry row, or ``None`` when the tag is unknown."""
        row = (
            self.connection()
            .execute(
                "SELECT tag_int, group_n, element_n, tag_str, name, keyword, vr, vm, registry, "
                "retired, part, section_id, anchor_id FROM data_elements WHERE tag_int = ?",
                (tag_int,),
            )
            .fetchone()
        )
        if row is None:
            return None
        return DataElementRecord(
            tag_int=int(row[0]),
            group_n=int(row[1]),
            element_n=int(row[2]),
            tag_str=str(row[3]),
            name=str(row[4]),
            keyword=str(row[5]),
            vr=str(row[6]),
            vm=str(row[7]),
            registry=str(row[8]),
            retired=bool(row[9]),
            part=str(row[10]),
            section_id=str(row[11]),
            anchor_id=str(row[12]),
        )

    def placeholder_by_tag(self, tag_str: str) -> PlaceholderElementRecord | None:
        """Return one placeholder registry row by its printed tag text, or ``None``."""
        row = (
            self.connection()
            .execute(
                "SELECT part, section_id, anchor_id, tag_str, name, keyword, vr, vm, registry "
                "FROM data_element_placeholders WHERE tag_str = ? LIMIT 1",
                (tag_str,),
            )
            .fetchone()
        )
        if row is None:
            return None
        return PlaceholderElementRecord(
            part=str(row[0]),
            section_id=str(row[1]),
            anchor_id=str(row[2]),
            tag_str=str(row[3]),
            name=str(row[4]),
            keyword=str(row[5]),
            vr=str(row[6]),
            vm=str(row[7]),
            registry=str(row[8]),
        )

    def usages_by_tag(self, tag_int: int) -> list[UsageRecord]:
        """Return all attribute-table rows that use ``tag_int``, in insertion order."""
        rows = (
            self.connection()
            .execute(
                "SELECT part, section_id, anchor_id, table_id, row_ord, owner_kind, owner_name, "
                "tag_int, name, type_code, description_md FROM attribute_usages "
                "WHERE tag_int = ? ORDER BY usage_id",
                (tag_int,),
            )
            .fetchall()
        )
        return [
            UsageRecord(
                part=str(row[0]),
                section_id=str(row[1]),
                anchor_id=str(row[2]),
                table_id=str(row[3]),
                row_ord=int(row[4]),
                owner_kind=str(row[5]),
                owner_name=str(row[6]),
                tag_int=int(row[7]),
                name=str(row[8]),
                type_code=str(row[9]),
                description_md=str(row[10]),
            )
            for row in rows
        ]

    def uid(self, uid: str) -> UidRow | None:
        """Return one UID row, or ``None`` when the UID is unknown."""
        row = (
            self.connection()
            .execute(
                "SELECT uid, name, uid_type, part, section_id, anchor_id FROM uids WHERE uid = ?",
                (uid,),
            )
            .fetchone()
        )
        return _uid_row(row) if row is not None else None

    def uids_by_prefix(self, prefix: str, limit: int = 20) -> list[UidRow]:
        """Return up to ``limit`` UID rows whose UID starts with ``prefix``, ordered by UID.

        ``%``, ``_`` and ``\\`` inside ``prefix`` match literally (LIKE ``ESCAPE '\\'``).
        """
        escaped = prefix.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
        rows = (
            self.connection()
            .execute(
                "SELECT uid, name, uid_type, part, section_id, anchor_id FROM uids "
                "WHERE uid LIKE ? ESCAPE '\\' ORDER BY uid LIMIT ?",
                (f"{escaped}%", limit),
            )
            .fetchall()
        )
        return [_uid_row(row) for row in rows]

    def code(self, cid: str, code_value: str) -> list[CodeRow]:
        """Return all codes of one value (one per coding scheme), ordered by scheme."""
        rows = (
            self.connection()
            .execute(
                "SELECT cid, code_value, scheme, meaning, retired FROM codes "
                "WHERE cid = ? AND code_value = ? ORDER BY scheme",
                (cid, code_value),
            )
            .fetchall()
        )
        return [_code_row(row) for row in rows]

    def codes_by_cid(self, cid: str) -> list[CodeRow]:
        """Return all codes of one context group, ordered by code value and scheme."""
        rows = (
            self.connection()
            .execute(
                "SELECT cid, code_value, scheme, meaning, retired FROM codes "
                "WHERE cid = ? ORDER BY code_value, scheme",
                (cid,),
            )
            .fetchall()
        )
        return [_code_row(row) for row in rows]

    def iod(self, name: str) -> IodRecord | None:
        """Return one IOD by its unique name, or ``None`` when it does not exist."""
        row = (
            self.connection()
            .execute("SELECT part, name, title, section_id FROM iods WHERE name = ?", (name,))
            .fetchone()
        )
        if row is None:
            return None
        return IodRecord(
            part=str(row[0]), name=str(row[1]), title=str(row[2]), section_id=str(row[3])
        )

    def iod_id(self, name: str) -> int | None:
        """Return the ``iod_id`` of one IOD name, or ``None`` when it does not exist."""
        row = (
            self.connection().execute("SELECT iod_id FROM iods WHERE name = ?", (name,)).fetchone()
        )
        return int(row[0]) if row is not None else None

    def iod_modules(self, iod_id: int) -> list[IodModuleRow]:
        """Return the module rows of one IOD, ordered by ``module_id``."""
        rows = (
            self.connection()
            .execute(
                "SELECT iod_id, module_id, ie, usage, reference_id FROM iod_modules "
                "WHERE iod_id = ? ORDER BY module_id",
                (iod_id,),
            )
            .fetchall()
        )
        return [
            IodModuleRow(
                iod_id=int(row[0]),
                module_id=int(row[1]),
                ie=str(row[2]),
                usage=str(row[3]),
                reference_id=str(row[4]),
            )
            for row in rows
        ]

    def iod_modalities(self, iod_id: int) -> list[str]:
        """Return the modalities linked to one IOD."""
        rows = (
            self.connection()
            .execute(
                "SELECT modality FROM iod_modalities WHERE iod_id = ? ORDER BY modality", (iod_id,)
            )
            .fetchall()
        )
        return [str(row[0]) for row in rows]

    def module(self, part: str, name: str) -> ModuleRow | None:
        """Return one module by part and name, or ``None`` when it does not exist."""
        row = (
            self.connection()
            .execute(
                "SELECT module_id, name, part, section_id FROM modules "
                "WHERE part = ? AND name = ? LIMIT 1",
                (part, name),
            )
            .fetchone()
        )
        return _module_row(row) if row is not None else None

    def modules_by_part(self, part: str) -> list[ModuleRow]:
        """Return all modules of ``part``, ordered by name."""
        rows = (
            self.connection()
            .execute(
                "SELECT module_id, name, part, section_id FROM modules "
                "WHERE part = ? ORDER BY name",
                (part,),
            )
            .fetchall()
        )
        return [_module_row(row) for row in rows]

    def macro(self, part: str, name: str) -> ModuleRow | None:
        """Return one macro by part and name, or ``None`` when it does not exist."""
        row = (
            self.connection()
            .execute(
                "SELECT macro_id, name, part, section_id FROM macros "
                "WHERE part = ? AND name = ? LIMIT 1",
                (part, name),
            )
            .fetchone()
        )
        return _module_row(row) if row is not None else None

    def macros_by_part(self, part: str) -> list[ModuleRow]:
        """Return all macros of ``part``, ordered by name."""
        rows = (
            self.connection()
            .execute(
                "SELECT macro_id, name, part, section_id FROM macros WHERE part = ? ORDER BY name",
                (part,),
            )
            .fetchall()
        )
        return [_module_row(row) for row in rows]

    def includes(self, parent_kind: str, parent_id: int) -> list[int]:
        """Return the macro ids included by one module or macro, ordered."""
        rows = (
            self.connection()
            .execute(
                "SELECT macro_id FROM includes WHERE parent_kind = ? AND parent_id = ? "
                "ORDER BY macro_id",
                (parent_kind, parent_id),
            )
            .fetchall()
        )
        return [int(row[0]) for row in rows]

    def sop_class(self, uid: str) -> SopClassRow | None:
        """Return one SOP class row, or ``None`` when the UID is unknown."""
        row = (
            self.connection()
            .execute(
                "SELECT uid, name, iod_id, part, section_id FROM sop_classes WHERE uid = ?", (uid,)
            )
            .fetchone()
        )
        if row is None:
            return None
        return SopClassRow(
            uid=str(row[0]),
            name=str(row[1]),
            iod_id=int(row[2]) if row[2] is not None else None,
            part=str(row[3]),
            section_id=str(row[4]),
        )

    def context_group(self, cid: str) -> ContextGroupRecord | None:
        """Return one context group record, or ``None`` when the CID is unknown."""
        row = (
            self.connection()
            .execute(
                "SELECT part, cid, title, uid, keyword, section_id, description_md "
                "FROM context_groups WHERE cid = ?",
                (cid,),
            )
            .fetchone()
        )
        if row is None:
            return None
        return ContextGroupRecord(
            part=str(row[0]),
            cid=str(row[1]),
            title=str(row[2]),
            uid=str(row[3]),
            keyword=str(row[4]),
            section_id=str(row[5]),
            description_md=str(row[6]),
        )

    def search_chunks(
        self, query: str, limit: int = 8, candidate_sql: str | None = None
    ) -> list[tuple[int, float]]:
        """Return ``(chunk_id, bm25_score)`` pairs for ``query``, best first (plan §5.11).

        ``candidate_sql`` is a trusted, build-time SQL expression of chunk ids; it is embedded
        into the query verbatim, so never pass user-derived values into it.
        """
        return fts.search_chunks(self.connection(), query, candidate_sql, limit)

    def search_data_elements(self, query: str, limit: int = 8) -> list[tuple[int, float]]:
        """Return ``(tag_int, bm25_score)`` pairs matching ``query``."""
        return fts.search_data_elements(self.connection(), query, limit)

    def search_uids(self, query: str, limit: int = 8) -> list[tuple[str, float]]:
        """Return ``(uid, bm25_score)`` pairs matching ``query``."""
        return fts.search_uids(self.connection(), query, limit)

    def search_codes(self, query: str, limit: int = 8) -> list[tuple[str, str, str, float]]:
        """Return ``(cid, code_value, scheme, bm25_score)`` tuples matching ``query``."""
        return fts.search_codes(self.connection(), query, limit)

    def close(self) -> None:
        """Close the vector matrix and every tracked connection; safe to call twice.

        A connection owned by a thread that has already ended cannot be closed from here
        (SQLite binds connections to their thread); it is released with its thread.
        """
        if self._closed:
            return
        self._closed = True
        with self._lock:
            conns = list(self._conns)
            self._conns.clear()
        for conn in conns:
            try:
                conn.close()
            except sqlite3.ProgrammingError:
                logger.debug(
                    "a reader connection of another thread stays open until its thread ends",
                    exc_info=True,
                )
        if self._matrix is not None:
            self._matrix.close()
            self._matrix = None

    def __enter__(self) -> IndexReader:
        """Return the reader itself."""
        return self

    def __exit__(self, *exc_info: object) -> None:
        """Close the reader."""
        self.close()


def _uid_row(row: tuple[Any, ...]) -> UidRow:
    """Build a :class:`UidRow` from one ``uids`` row in query order."""
    return UidRow(
        uid=str(row[0]),
        name=str(row[1]),
        uid_type=str(row[2]),
        part=str(row[3]),
        section_id=str(row[4]),
        anchor_id=str(row[5]),
    )


def _code_row(row: tuple[Any, ...]) -> CodeRow:
    """Build a :class:`CodeRow` from one ``codes`` row in query order."""
    return CodeRow(
        cid=str(row[0]),
        code_value=str(row[1]),
        scheme=str(row[2]),
        meaning=str(row[3]),
        retired=bool(row[4]),
    )


def _module_row(row: tuple[Any, ...]) -> ModuleRow:
    """Build a :class:`ModuleRow` from one ``modules``/``macros`` row in query order."""
    return ModuleRow(
        module_id=int(row[0]),
        name=str(row[1]),
        part=str(row[2]),
        section_id=str(row[3]),
    )
