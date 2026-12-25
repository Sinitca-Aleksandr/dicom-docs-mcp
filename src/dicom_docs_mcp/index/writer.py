"""The build-time index writer (plan §5.3-§5.5; iteration It9).

:class:`IndexWriter` owns the staging ``index.db`` and ``vectors.f32`` of one build: one
transaction per unit (every insert commits before the next unit starts, so a re-run continues
after the last committed unit), sequential ``chunk_id`` assignment aligned with the vector rows,
the bulk population of the four external-content FTS5 tables, the integrity checks before the
swap and the atomic ``READY`` file. It is only used during builds; readers open the finished
directory read-only.
"""

from __future__ import annotations

import json
import logging
import os
import re
import sqlite3
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import Final

import numpy as np

from dicom_docs_mcp.constants import EXTRACTOR_VERSION, PART_BY_ID, SCHEMA_VERSION
from dicom_docs_mcp.docbook.records import (
    AnchorRecord,
    CodeRecord,
    ContextGroupRecord,
    DataElementRecord,
    IodModuleRecord,
    IodRecord,
    PartRecord,
    PlaceholderElementRecord,
    SectionRecord,
    SopClassRecord,
    TableRecord,
    UidRecord,
    UsageRecord,
    WarningRecord,
)
from dicom_docs_mcp.index.chunker import ChunkRecord, chunk_tags_tokens
from dicom_docs_mcp.index.errors import IndexCorruptError, IndexWriteError
from dicom_docs_mcp.index.schema import DB_FILE_NAME, READY_FILE_NAME, apply_schema
from dicom_docs_mcp.index.vectors import VECTOR_FILE_NAME, VectorWriter

__all__ = ["IndexWriter"]

logger: Final = logging.getLogger("dicom_docs_mcp.index.writer")

_TMP_READY_NAME: Final = "READY.tmp"
"""Temporary name of the ``READY`` file before the atomic ``os.replace`` (plan §5.3)."""

_FLOAT_SIZE: Final = 4
"""Bytes per float32 value."""

_COVERAGE_SAMPLE: Final = 32
"""Upper bound of the spread sample and of the newest rows the FTS coverage check takes."""

_TOKEN_RE: Final[re.Pattern[str]] = re.compile(r"\w+", re.UNICODE)

_FTS_TABLES: Final[tuple[tuple[str, str], ...]] = (
    ("chunks_fts", "chunks"),
    ("data_elements_fts", "data_elements"),
    ("uids_fts", "uids"),
    ("codes_fts", "codes"),
)
"""The four external-content FTS5 tables and their content tables (plan §5.4)."""

_FTS_SAMPLE_SQL: Final[tuple[tuple[str, str, str], ...]] = (
    (
        "chunks_fts",
        "chunks",
        "SELECT chunk_id, embed_text, tags FROM chunks WHERE chunk_id % ? = 0 "
        f"OR chunk_id > (SELECT COALESCE(MAX(chunk_id), 0) - {_COVERAGE_SAMPLE} FROM chunks) "
        "ORDER BY chunk_id",
    ),
    (
        "data_elements_fts",
        "data_elements",
        "SELECT tag_int, name, keyword FROM data_elements WHERE tag_int % ? = 0 "
        f"OR tag_int > (SELECT COALESCE(MAX(tag_int), 0) - {_COVERAGE_SAMPLE} "
        "FROM data_elements) ORDER BY tag_int",
    ),
    (
        "uids_fts",
        "uids",
        "SELECT rowid, uid, name FROM uids WHERE rowid % ? = 0 "
        f"OR rowid > (SELECT COALESCE(MAX(rowid), 0) - {_COVERAGE_SAMPLE} FROM uids) "
        "ORDER BY rowid",
    ),
    (
        "codes_fts",
        "codes",
        "SELECT rowid, meaning, code_value, cid FROM codes WHERE rowid % ? = 0 "
        f"OR rowid > (SELECT COALESCE(MAX(rowid), 0) - {_COVERAGE_SAMPLE} FROM codes) "
        "ORDER BY rowid",
    ),
)
"""``(fts table, content table, sampling query)`` of the FTS coverage spot check.

Each query samples a spread of rows (``id % stride = 0``) plus the ``_COVERAGE_SAMPLE`` newest
rows, so a row inserted after ``build_fts`` — which always lands at the newest ids — is always
sampled.
"""


def _utc_now() -> str:
    """Return the current UTC time as an ISO-8601 string."""
    return datetime.now(UTC).isoformat()


def _first_token(text: str) -> str | None:
    """Return the first alphanumeric token of ``text``, or ``None`` when it has none."""
    match = _TOKEN_RE.search(text)
    return match.group(0) if match else None


def _reconcile_vectors_with_chunks(
    conn: sqlite3.Connection, vectors: VectorWriter, staging_dir: Path
) -> None:
    """Reject a resumed staging directory whose chunk ids and vector rows disagree (plan §5.5).

    ``chunks`` commits before its vectors are appended, so a crash between the two leaves the
    vector file short and every later ``chunk_id`` misaligned with its vector row; a fresh empty
    directory reconciles to ``0 == 0``.
    """
    row = conn.execute("SELECT COALESCE(MAX(chunk_id) + 1, 0) FROM chunks").fetchone()
    next_chunk_id = int(row[0]) if row is not None else 0
    if next_chunk_id != vectors.row_count:
        raise IndexCorruptError(
            f"{staging_dir / DB_FILE_NAME} resumes at chunk_id {next_chunk_id} but "
            f"{VECTOR_FILE_NAME} holds {vectors.row_count} vector rows; the previous build died "
            f"between the chunks commit and the vector append — delete {staging_dir} and rebuild"
        )


class IndexWriter:
    """Write-time store of one staging index directory (plan §5.3).

    Use :meth:`open`; every insert method commits its own unit, :meth:`build_fts` fills the FTS
    indexes, :meth:`integrity_check` reports validity problems, :meth:`write_ready` finalizes
    and :meth:`close` releases the database and the vector file.
    """

    __slots__ = ("_closed", "_conn", "_dim", "_next_chunk_id", "_staging_dir", "_vectors")

    _conn: sqlite3.Connection
    _staging_dir: Path
    _dim: int
    _vectors: VectorWriter
    _next_chunk_id: int
    _closed: bool

    def __init__(
        self,
        conn: sqlite3.Connection,
        staging_dir: Path,
        dim: int,
        vectors: VectorWriter,
    ) -> None:
        """Take over the connection and the vector writer; use :meth:`open` normally."""
        self._conn = conn
        self._staging_dir = staging_dir
        self._dim = dim
        self._vectors = vectors
        self._closed = False
        row = conn.execute("SELECT COALESCE(MAX(chunk_id) + 1, 0) FROM chunks").fetchone()
        self._next_chunk_id = int(row[0]) if row is not None else 0

    @classmethod
    def open(
        cls,
        staging_dir: Path,
        dim: int,
        *,
        provider: str = "",
        model: str = "",
        fingerprint: str = "",
        edition: str = "",
    ) -> IndexWriter:
        """Create or resume the staging index in ``staging_dir`` and seed its ``meta`` rows.

        ``provider``, ``model``, ``fingerprint`` and ``edition`` describe the embedding setup
        and the source edition; they are stored as meta rows and never overwrite existing ones,
        so a resumed build keeps what the first run wrote. A resumed directory whose ``chunks``
        and vector rows disagree (a crash between the chunks commit and the vector append)
        raises :class:`IndexCorruptError` instead of misaligning later ``chunk_id``s.
        """
        if isinstance(dim, bool) or not isinstance(dim, int) or dim < 1:
            raise ValueError(f"IndexWriter dim must be an integer of at least 1, got {dim!r}")
        staging_dir = Path(staging_dir)
        staging_dir.mkdir(parents=True, exist_ok=True)
        vectors = VectorWriter(staging_dir, dim)
        conn = sqlite3.connect(staging_dir / DB_FILE_NAME)
        try:
            apply_schema(conn)
            conn.commit()
            _reconcile_vectors_with_chunks(conn, vectors, staging_dir)
            writer = cls(conn, staging_dir, dim, vectors)
            writer._seed_meta(provider, model, fingerprint, edition)
            return writer
        except BaseException:
            conn.close()
            vectors.close()
            raise

    @property
    def dim(self) -> int:
        """Embedding dimension of the index."""
        return self._dim

    @property
    def vectors(self) -> VectorWriter:
        """The vector writer of the staging directory."""
        return self._vectors

    def _seed_meta(self, provider: str, model: str, fingerprint: str, edition: str) -> None:
        """Insert the build meta rows without overwriting existing ones (resumable builds)."""
        rows = (
            ("schema_version", str(SCHEMA_VERSION)),
            ("extractor_version", EXTRACTOR_VERSION),
            ("edition", edition),
            ("embedding_provider", provider),
            ("embedding_model", model),
            ("embedding_dim", str(self._dim)),
            ("embedding_fingerprint", fingerprint),
            ("created_at", _utc_now()),
            ("complete", "0"),
        )
        with self._conn:
            self._conn.executemany(
                "INSERT INTO meta(key, value) VALUES(?, ?) ON CONFLICT(key) DO NOTHING",
                rows,
            )

    def _set_meta(self, key: str, value: str) -> None:
        """Insert or replace one ``meta`` row."""
        self._conn.execute(
            "INSERT INTO meta(key, value) VALUES(?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (key, value),
        )

    def _scalar(self, sql: str, params: tuple[object, ...] = ()) -> int:
        """Return the first column of the first row of ``sql`` as ``int`` (``COUNT`` queries)."""
        row = self._conn.execute(sql, params).fetchone()
        return int(row[0]) if row is not None else 0

    def insert_part(self, record: PartRecord) -> None:
        """Insert or refresh the header row of ``record.part`` (plan §5.4 ``parts``)."""
        spec = PART_BY_ID.get(record.part)
        number = str(spec.number) if spec is not None and spec.number is not None else None
        with self._conn:
            self._conn.execute(
                "INSERT INTO parts(part, number, title, xml_id, extracted_at, status, "
                "warnings_json) VALUES(?, ?, ?, ?, ?, 'extracted', '[]') "
                "ON CONFLICT(part) DO UPDATE SET title = excluded.title, "
                "xml_id = excluded.xml_id, "
                "extracted_at = excluded.extracted_at, status = 'extracted'",
                (record.part, number, record.title, record.xml_id, _utc_now()),
            )

    def insert_anchors(self, records: Iterable[AnchorRecord]) -> None:
        """Insert the anchors of one part in one transaction (plan §5.4 ``anchors``)."""
        with self._conn:
            self._conn.executemany(
                "INSERT INTO anchors(part, xml_id, kind, label, title, section_id) "
                "VALUES(?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(part, xml_id) DO UPDATE SET kind = excluded.kind, "
                "label = excluded.label, title = excluded.title, section_id = excluded.section_id",
                [(r.part, r.xml_id, r.kind, r.label, r.title, r.section_id) for r in records],
            )

    def insert_section(self, record: SectionRecord) -> None:
        """Insert one section with ``char_count = len(text_md)`` (plan §5.4 ``sections``)."""
        with self._conn:
            self._conn.execute(
                "INSERT OR REPLACE INTO sections(part, section_id, label, title, breadcrumb, "
                "parent_id, depth, ord, text_md, char_count, role, role_id, kind, embed_prose) "
                "VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    record.part,
                    record.section_id,
                    record.label,
                    record.title,
                    record.breadcrumb,
                    record.parent_id,
                    record.depth,
                    record.ord,
                    record.text_md,
                    len(record.text_md),
                    record.role,
                    None,
                    record.kind,
                    int(record.embed_prose),
                ),
            )

    def insert_table(self, record: TableRecord) -> None:
        """Insert one table with its normalized grid as JSON (plan §5.4 ``tables``)."""
        widths = [len(record.header)]
        widths.extend(len(row) for row in record.rows)
        with self._conn:
            self._conn.execute(
                "INSERT OR REPLACE INTO tables(part, table_id, section_id, label, caption, "
                "role, n_rows, n_cols, header_json, rows_json, markdown) "
                "VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    record.part,
                    record.table_id,
                    record.section_id,
                    record.label,
                    record.caption,
                    record.role,
                    len(record.rows),
                    max(widths),
                    json.dumps(list(record.header)),
                    json.dumps([list(row) for row in record.rows]),
                    record.markdown,
                ),
            )

    def insert_chunks(
        self,
        chunks: Iterable[ChunkRecord],
        vectors: np.typing.NDArray[np.float32] | None = None,
    ) -> list[int]:
        """Insert ``chunks`` with sequential ``chunk_id`` and append ``vectors`` in the same order.

        Ids continue the sequence of previous calls (the first chunk of a fresh index is 0,
        plan §5.5) and ``chunk_id`` equals the vector matrix row. ``tags`` are stored as the
        FTS tokens ``"t00100010 t00100020"``. ``vectors`` (when given) must hold exactly one
        ``[dim]`` row per chunk; it is validated before anything is written and appended after
        the rows commit. Returns the assigned ids.
        """
        chunk_list = list(chunks)
        if vectors is not None:
            array = np.asarray(vectors)
            if array.dtype != np.float32:
                raise ValueError(
                    f"insert_chunks vectors must be dtype float32, got {array.dtype}; "
                    "embed with an EmbeddingProvider (it returns float32)"
                )
            if array.ndim != 2 or array.shape[0] != len(chunk_list) or array.shape[1] != self._dim:
                raise ValueError(
                    f"insert_chunks needs one vector row of dim {self._dim} per chunk "
                    f"({len(chunk_list)} chunks), got shape {array.shape}"
                )
        ids = list(range(self._next_chunk_id, self._next_chunk_id + len(chunk_list)))
        with self._conn:
            self._conn.executemany(
                "INSERT INTO chunks(chunk_id, part, section_id, anchor_id, kind, ord, context_hdr, "
                "text, embed_text, tags, token_count, content_hash, is_generic) "
                "VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [
                    (
                        chunk_id,
                        chunk.part,
                        chunk.section_id,
                        chunk.anchor_id,
                        chunk.kind.value,
                        chunk.ord,
                        chunk.context_hdr,
                        chunk.text,
                        chunk.embed_text,
                        " ".join(chunk_tags_tokens(chunk.tags)),
                        chunk.token_count,
                        chunk.content_hash,
                        int(chunk.is_generic),
                    )
                    for chunk_id, chunk in zip(ids, chunk_list, strict=True)
                ],
            )
        self._next_chunk_id += len(chunk_list)
        if vectors is not None:
            self._vectors.append(np.ascontiguousarray(vectors))
        return ids

    def insert_chunk_tags(self, chunk_id: int, tags: Iterable[int]) -> None:
        """Insert the packed tag values of one chunk (plan §5.4 ``chunk_tags``)."""
        with self._conn:
            self._conn.executemany(
                "INSERT OR IGNORE INTO chunk_tags(chunk_id, tag_int) VALUES(?, ?)",
                [(chunk_id, int(tag)) for tag in tags],
            )

    def insert_chunk_iods(self, chunk_id: int, iod_ids: Iterable[int]) -> None:
        """Insert the IOD links of one chunk (plan §5.4 ``chunk_iods``)."""
        with self._conn:
            self._conn.executemany(
                "INSERT OR IGNORE INTO chunk_iods(chunk_id, iod_id) VALUES(?, ?)",
                [(chunk_id, int(iod_id)) for iod_id in iod_ids],
            )

    def insert_chunk_modalities(self, chunk_id: int, modalities: Iterable[str]) -> None:
        """Insert the modality links of one chunk (plan §5.4 ``chunk_modalities``)."""
        with self._conn:
            self._conn.executemany(
                "INSERT OR IGNORE INTO chunk_modalities(chunk_id, modality) VALUES(?, ?)",
                [(chunk_id, str(modality)) for modality in modalities],
            )

    def insert_data_element(self, record: DataElementRecord) -> None:
        """Insert one registry row; an existing tag keeps its first row (plan §5.4)."""
        with self._conn:
            self._conn.execute(
                "INSERT INTO data_elements(tag_int, group_n, element_n, tag_str, name, keyword, "
                "vr, vm, registry, retired, part, section_id, anchor_id) "
                "VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) ON CONFLICT(tag_int) DO NOTHING",
                (
                    record.tag_int,
                    record.group_n,
                    record.element_n,
                    record.tag_str,
                    record.name,
                    record.keyword,
                    record.vr,
                    record.vm,
                    record.registry,
                    int(record.retired),
                    record.part,
                    record.section_id,
                    record.anchor_id,
                ),
            )

    def insert_placeholder(self, record: PlaceholderElementRecord) -> None:
        """Insert one placeholder registry row (plan §5.4 ``data_element_placeholders``)."""
        with self._conn:
            self._conn.execute(
                "INSERT INTO data_element_placeholders(part, section_id, anchor_id, tag_str, name, "
                "keyword, vr, vm, registry) VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    record.part,
                    record.section_id,
                    record.anchor_id,
                    record.tag_str,
                    record.name,
                    record.keyword,
                    record.vr,
                    record.vm,
                    record.registry,
                ),
            )

    def insert_usage(self, record: UsageRecord) -> None:
        """Insert one attribute-table row (plan §5.4 ``attribute_usages``)."""
        with self._conn:
            self._conn.execute(
                "INSERT INTO attribute_usages(tag_int, part, section_id, anchor_id, table_id, "
                "row_ord, owner_kind, owner_id, owner_name, name, type_code, description_md) "
                "VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    record.tag_int,
                    record.part,
                    record.section_id,
                    record.anchor_id,
                    record.table_id,
                    record.row_ord,
                    record.owner_kind,
                    None,
                    record.owner_name,
                    record.name,
                    record.type_code,
                    record.description_md,
                ),
            )

    def insert_iod(self, record: IodRecord) -> int:
        """Insert one IOD and return its ``iod_id``; an existing name keeps its id (plan §5.4)."""
        with self._conn:
            self._conn.execute(
                "INSERT INTO iods(name, title, part, section_id) VALUES(?, ?, ?, ?) "
                "ON CONFLICT(name) DO NOTHING",
                (record.name, record.title, record.part, record.section_id),
            )
            row = self._conn.execute(
                "SELECT iod_id FROM iods WHERE name = ?", (record.name,)
            ).fetchone()
        return int(row[0]) if row is not None else 0

    def insert_iod_module(self, iod_id: int, module_id: int, record: IodModuleRecord) -> None:
        """Insert one IOD-to-module row (plan §5.4 ``iod_modules``)."""
        with self._conn:
            self._conn.execute(
                "INSERT INTO iod_modules(iod_id, module_id, ie, usage, reference_id) "
                "VALUES(?, ?, ?, ?, ?) ON CONFLICT(iod_id, module_id) DO UPDATE SET "
                "ie = excluded.ie, usage = excluded.usage, reference_id = excluded.reference_id",
                (iod_id, module_id, record.ie, record.usage, record.reference_id),
            )

    def insert_iod_modalities(self, iod_id: int, modalities: Iterable[str]) -> None:
        """Insert the modality links of one IOD (plan §5.4 ``iod_modalities``)."""
        with self._conn:
            self._conn.executemany(
                "INSERT OR IGNORE INTO iod_modalities(iod_id, modality) VALUES(?, ?)",
                [(iod_id, str(modality)) for modality in modalities],
            )

    def insert_module(self, part: str, section_id: str, name: str) -> int:
        """Insert one module and return its ``module_id``; the key is ``(part, section_id)``."""
        return self._insert_named_owner("modules", "module_id", part, section_id, name)

    def insert_macro(self, part: str, section_id: str, name: str) -> int:
        """Insert one macro and return its ``macro_id``; the key is ``(part, section_id)``."""
        return self._insert_named_owner("macros", "macro_id", part, section_id, name)

    def _insert_named_owner(
        self, table: str, id_column: str, part: str, section_id: str, name: str
    ) -> int:
        """Insert or look up one module/macro row and return its id."""
        with self._conn:
            self._conn.execute(
                f"INSERT INTO {table}(name, part, section_id) VALUES(?, ?, ?) "
                f"ON CONFLICT(part, section_id) DO NOTHING",
                (name, part, section_id),
            )
            row = self._conn.execute(
                f"SELECT {id_column} FROM {table} WHERE part = ? AND section_id = ?",
                (part, section_id),
            ).fetchone()
        return int(row[0]) if row is not None else 0

    def insert_include(self, parent_kind: str, parent_id: int, macro_id: int) -> None:
        """Insert one Include edge (plan §5.4 ``includes``)."""
        with self._conn:
            self._conn.execute(
                "INSERT OR IGNORE INTO includes(parent_kind, parent_id, macro_id) VALUES(?, ?, ?)",
                (parent_kind, parent_id, macro_id),
            )

    def insert_sop_class(self, record: SopClassRecord, iod_id: int | None = None) -> None:
        """Insert or refresh one SOP class row; an unknown ``iod_id`` keeps the old one."""
        with self._conn:
            self._conn.execute(
                "INSERT INTO sop_classes(uid, name, iod_id, part, section_id) "
                "VALUES(?, ?, ?, ?, ?) "
                "ON CONFLICT(uid) DO UPDATE SET name = excluded.name, "
                "iod_id = COALESCE(excluded.iod_id, sop_classes.iod_id), "
                "part = excluded.part, section_id = excluded.section_id",
                (record.uid, record.name, iod_id, record.part, record.section_id),
            )

    def insert_uid(self, record: UidRecord) -> None:
        """Insert or refresh one UID row (plan §5.4 ``uids``)."""
        with self._conn:
            self._conn.execute(
                "INSERT INTO uids(uid, name, uid_type, part, section_id, anchor_id) "
                "VALUES(?, ?, ?, ?, ?, ?) ON CONFLICT(uid) DO UPDATE SET name = excluded.name, "
                "uid_type = excluded.uid_type, part = excluded.part, "
                "section_id = excluded.section_id, anchor_id = excluded.anchor_id",
                (
                    record.uid,
                    record.name,
                    record.uid_type,
                    record.part,
                    record.section_id,
                    record.anchor_id,
                ),
            )

    def insert_context_group(self, record: ContextGroupRecord) -> None:
        """Insert or refresh one context group; ``code_count`` starts at 0 (plan §5.4)."""
        with self._conn:
            self._conn.execute(
                "INSERT INTO context_groups(cid, uid, title, keyword, part, section_id, "
                "description_md, code_count) VALUES(?, ?, ?, ?, ?, ?, ?, 0) "
                "ON CONFLICT(cid) DO UPDATE SET uid = excluded.uid, title = excluded.title, "
                "keyword = excluded.keyword, part = excluded.part, "
                "section_id = excluded.section_id, description_md = excluded.description_md",
                (
                    record.cid,
                    record.uid,
                    record.title,
                    record.keyword,
                    record.part,
                    record.section_id,
                    record.description_md,
                ),
            )

    def insert_code(self, record: CodeRecord) -> None:
        """Insert one code row; an existing key is kept (plan §5.4 ``codes``)."""
        with self._conn:
            self._conn.execute(
                "INSERT OR IGNORE INTO codes(cid, code_value, scheme, meaning, retired) "
                "VALUES(?, ?, ?, ?, ?)",
                (record.cid, record.code_value, record.scheme, record.meaning, int(record.retired)),
            )

    def insert_warning(self, record: WarningRecord) -> None:
        """Append ``record`` to the ``warnings_json`` list of its part (plan §5.4 ``parts``)."""
        with self._conn:
            self._conn.execute(
                "INSERT OR IGNORE INTO parts(part, extracted_at, status, warnings_json) "
                "VALUES(?, ?, 'extracted', '[]')",
                (record.part, _utc_now()),
            )
            row = self._conn.execute(
                "SELECT warnings_json FROM parts WHERE part = ?", (record.part,)
            ).fetchone()
            raw = row[0] if row is not None and row[0] else "[]"
            warnings = json.loads(str(raw))
            warnings.append({"section_id": record.section_id, "message": record.message})
            self._conn.execute(
                "UPDATE parts SET warnings_json = ? WHERE part = ?",
                (json.dumps(warnings), record.part),
            )

    def build_fts(self) -> None:
        """Bulk-populate the four external-content FTS5 tables from the content tables.

        Each table is rebuilt with the FTS5 ``rebuild`` command — the documented bulk
        population of an external-content table, equivalent to
        ``INSERT INTO <fts>(rowid, <cols>) SELECT <rowid>, <cols> FROM <content>`` — which
        also clears stale entries, so a second call rebuilds without duplicates. A plain
        ``DELETE FROM <fts>`` is not used: SQLite 3.49.1 raises ``database disk image is
        malformed`` when it deletes from an empty external-content FTS5 index.
        """
        with self._conn:
            for fts_table, _content in _FTS_TABLES:
                self._conn.execute(f"INSERT INTO {fts_table}({fts_table}) VALUES('rebuild')")
        logger.info("built the FTS5 indexes of %s", self._staging_dir)

    def integrity_check(self) -> list[str]:
        """Return the list of validity problems of the staging index; empty means OK (§5.3).

        Checked: the schema version, the ``complete`` flag and its READY file, the chunk count
        against the vector row count and the vector file size, orphan ``chunks`` section links,
        orphan ``chunk_tags`` / ``chunk_iods`` / ``chunk_modalities`` rows, the FTS row counts
        against the content counts and a sampled FTS coverage check.
        """
        problems: list[str] = []
        meta = self._meta_dict()
        if meta.get("schema_version") != str(SCHEMA_VERSION):
            problems.append(
                f"meta.schema_version is {meta.get('schema_version')!r}, "
                f"expected {SCHEMA_VERSION}; rebuild the index"
            )
        complete = meta.get("complete")
        if complete not in ("0", "1"):
            problems.append(f"meta.complete is {complete!r}, expected '0' or '1'")
        elif complete == "1" and not (self._staging_dir / READY_FILE_NAME).is_file():
            problems.append("meta.complete is '1' but the READY file is missing; run write_ready()")
        n_chunks = self._scalar("SELECT COUNT(*) FROM chunks")
        n_vectors = self._vectors.row_count
        if n_chunks != n_vectors:
            problems.append(
                f"count(chunks) is {n_chunks} but the vector matrix holds {n_vectors} rows; "
                "rebuild the index"
            )
        vector_bytes = self._vectors.path.stat().st_size if self._vectors.path.exists() else -1
        expected_bytes = n_chunks * self._dim * _FLOAT_SIZE
        if vector_bytes != expected_bytes:
            problems.append(
                f"{VECTOR_FILE_NAME} holds {vector_bytes} bytes, expected {expected_bytes} "
                f"(chunks * dim * 4); rebuild the index"
            )
        orphans = self._scalar(
            "SELECT COUNT(*) FROM chunks AS c "
            "LEFT JOIN sections AS s ON s.part = c.part AND s.section_id = c.section_id "
            "WHERE s.part IS NULL"
        )
        if orphans:
            problems.append(
                f"{orphans} chunks reference a section_id that does not exist in sections"
            )
        for table in ("chunk_tags", "chunk_iods", "chunk_modalities"):
            count = self._scalar(
                f"SELECT COUNT(*) FROM {table} AS t "
                "LEFT JOIN chunks AS c ON c.chunk_id = t.chunk_id WHERE c.chunk_id IS NULL"
            )
            if count:
                problems.append(
                    f"{count} rows of {table} reference a chunk_id that does not exist in chunks"
                )
        # COUNT(*) on an external-content FTS5 table without MATCH reads the content table
        # (SQLite 3.49.1 passthrough), so these two counts are always equal and this check can
        # never fire on its own; it stays as a cheap sanity net. The sampled coverage check
        # below is the real detector of FTS index gaps.
        for fts_table, content_table in _FTS_TABLES:
            n_fts = self._scalar(f"SELECT COUNT(*) FROM {fts_table}")
            n_content = self._scalar(f"SELECT COUNT(*) FROM {content_table}")
            if n_fts != n_content:
                problems.append(
                    f"{fts_table} covers {n_fts} rows but {content_table} holds {n_content}; "
                    "run build_fts()"
                )
        problems.extend(self._fts_coverage_check())
        return problems

    def _meta_dict(self) -> dict[str, str]:
        """Return the ``meta`` rows as a dict."""
        rows = self._conn.execute("SELECT key, value FROM meta").fetchall()
        return {str(row[0]): str(row[1]) for row in rows}

    def _fts_coverage_check(self) -> list[str]:
        """Spot-check that sampled content rows are present in their FTS index.

        ``count(*)`` on an external-content FTS5 table reads the content table (SQLite
        passthrough), so the count comparison above cannot miss index gaps; this samples a
        spread of rows plus the ``_COVERAGE_SAMPLE`` newest rows of every table — a row
        inserted after ``build_fts`` always lands at the newest ids — and matches the first
        token of each sampled row against the index by rowid.
        """
        problems: list[str] = []
        for fts_table, content_table, sample_sql in _FTS_SAMPLE_SQL:
            count = self._scalar(f"SELECT COUNT(*) FROM {content_table}")
            stride = max(1, count // _COVERAGE_SAMPLE)
            rows = self._conn.execute(sample_sql, (stride,)).fetchall()
            for row in rows:
                rowid = row[0]
                token = None
                for value in row[1:]:
                    token = _first_token(str(value) if value is not None else "")
                    if token is not None:
                        break
                if token is None:
                    continue
                found = self._conn.execute(
                    f"SELECT 1 FROM {fts_table} WHERE {fts_table} MATCH ? AND rowid = ? LIMIT 1",
                    (f'"{token}"', rowid),
                ).fetchone()
                if found is None:
                    problems.append(
                        f"{fts_table} is missing the {content_table} row {rowid} "
                        f"(token {token!r} does not match it); run build_fts()"
                    )
        return problems

    def vacuum(self) -> None:
        """Compact the database file (plan §5.3 finalize stage)."""
        self._conn.commit()
        self._conn.execute("VACUUM")
        self._conn.commit()

    def write_ready(self, embedding_fingerprint: str) -> None:
        """Mark the index complete, store ``counts_json`` and write the atomic READY file.

        ``READY`` holds ``{chunk_count, dim, embedding_fingerprint, built_at}`` (plan §5.2) and
        is written through a temporary name with ``os.replace``.
        """
        counts = {
            "parts": self._scalar("SELECT COUNT(*) FROM parts"),
            "sections": self._scalar("SELECT COUNT(*) FROM sections"),
            "chunks": self._scalar("SELECT COUNT(*) FROM chunks"),
            "data_elements": self._scalar("SELECT COUNT(*) FROM data_elements"),
            "uids": self._scalar("SELECT COUNT(*) FROM uids"),
            "iods": self._scalar("SELECT COUNT(*) FROM iods"),
            "codes": self._scalar("SELECT COUNT(*) FROM codes"),
        }
        built_at = _utc_now()
        with self._conn:
            self._set_meta("complete", "1")
            self._set_meta("embedding_fingerprint", embedding_fingerprint)
            self._set_meta("counts_json", json.dumps(counts))
        ready = {
            "chunk_count": counts["chunks"],
            "dim": self._dim,
            "embedding_fingerprint": embedding_fingerprint,
            "built_at": built_at,
        }
        ready_path = self._staging_dir / READY_FILE_NAME
        tmp_path = self._staging_dir / _TMP_READY_NAME
        try:
            tmp_path.write_text(json.dumps(ready), encoding="utf-8")
            os.replace(tmp_path, ready_path)
        except OSError as exc:
            raise IndexWriteError(
                f"cannot write {ready_path}: {exc}; check disk space and permissions, "
                "then rerun the finalize stage"
            ) from exc
        logger.info("wrote %s (%d chunks)", ready_path, counts["chunks"])

    def close(self) -> None:
        """Flush and close the vector file and the database connection; safe to call twice."""
        if self._closed:
            return
        self._closed = True
        self._vectors.close()
        self._conn.commit()
        self._conn.close()

    def __enter__(self) -> IndexWriter:
        """Return the writer itself."""
        return self

    def __exit__(self, *exc_info: object) -> None:
        """Close the writer."""
        self.close()
