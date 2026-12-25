"""Corpus-level validity checks of a built index (plan §5.3; iteration It11).

:func:`validate_index` runs the pre-swap checks of plan §5.3 on a finished index: the registry and
IOD corpus sizes, the chunk/vector alignment, the section links of every chunk and the FTS row
count. It accepts an :class:`~dicom_docs_mcp.index.reader.IndexReader` (the normal case, after the
swap) or a raw ``sqlite3`` connection (the build pipeline checks its staging database before the
swap); the vector row count then comes from the size of ``vectors.f32`` next to the database.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Final

from dicom_docs_mcp.index.reader import IndexReader
from dicom_docs_mcp.index.vectors import VECTOR_FILE_NAME

__all__ = ["MIN_DATA_ELEMENTS", "MIN_IODS", "validate_index"]

MIN_DATA_ELEMENTS: Final = 5000
"""Smallest acceptable ``count(data_elements)`` of a full index (plan §5.3)."""

MIN_IODS: Final = 100
"""Smallest acceptable ``count(iods)`` of a full index (plan §5.3)."""

_FLOAT_SIZE: Final = 4
"""Bytes per float32 value of ``vectors.f32``."""

_REQUIRED_PARTS: Final = ("PS3.03", "PS3.06")
"""The parts every full index must hold (plan §5.3)."""


def _scalar(conn: sqlite3.Connection, sql: str) -> int:
    """Return the first column of the first row of ``sql`` as ``int``."""
    row = conn.execute(sql).fetchone()
    return int(row[0]) if row is not None else 0


def _vector_rows_from_file(conn: sqlite3.Connection) -> tuple[int | None, str | None]:
    """Return ``(rows, None)`` or ``(None, problem)`` from ``vectors.f32`` beside the database."""
    row = conn.execute("PRAGMA database_list").fetchone()
    db_path = Path(str(row[2])) if row is not None and len(row) > 2 and row[2] else None
    if db_path is None:
        return None, "the database has no file on disk; the vector rows cannot be checked"
    meta_row = conn.execute("SELECT value FROM meta WHERE key = 'embedding_dim'").fetchone()
    if meta_row is None or meta_row[0] is None:
        return None, "meta.embedding_dim is missing; the vector rows cannot be checked"
    try:
        dim = int(str(meta_row[0]))
    except ValueError:
        return None, f"meta.embedding_dim is {meta_row[0]!r}, not an integer"
    vectors_path = db_path.parent / VECTOR_FILE_NAME
    if not vectors_path.is_file():
        return None, f"{vectors_path} is missing"
    size = vectors_path.stat().st_size
    if dim < 1 or size % (dim * _FLOAT_SIZE) != 0:
        return None, f"{vectors_path} holds {size} bytes, not a multiple of dim*4"
    return size // (dim * _FLOAT_SIZE), None


def validate_index(target: IndexReader | sqlite3.Connection) -> list[str]:
    """Return the §5.3 validity problems of ``target``; an empty list means the index is valid.

    Checks: ``PS3.03`` and ``PS3.06`` extracted; ``count(data_elements) >=``
    :data:`MIN_DATA_ELEMENTS`; ``count(iods) >=`` :data:`MIN_IODS`; ``count(chunks)`` equal to the
    vector matrix rows; every ``chunks.section_id`` present in ``sections``; the ``chunks_fts`` row
    count equal to ``count(chunks)`` (a safety net: the FTS5 external-content passthrough keeps the
    two counts equal, so only a corrupted index breaks it).
    """
    problems: list[str] = []
    if isinstance(target, IndexReader):
        conn = target.connection()
        n_chunks = target.chunk_count
        vector_rows: int | None = target.vector_matrix.row_count
    else:
        conn = target
        n_chunks = _scalar(conn, "SELECT COUNT(*) FROM chunks")
        vector_rows, error = _vector_rows_from_file(conn)
        if error is not None:
            problems.append(error)
    parts = {str(row[0]) for row in conn.execute("SELECT part FROM parts")}
    for required in _REQUIRED_PARTS:
        if required not in parts:
            problems.append(f"part {required} was not extracted; the index is incomplete")
    n_elements = _scalar(conn, "SELECT COUNT(*) FROM data_elements")
    if n_elements < MIN_DATA_ELEMENTS:
        problems.append(
            f"count(data_elements) is {n_elements}, below the minimum of {MIN_DATA_ELEMENTS}"
        )
    n_iods = _scalar(conn, "SELECT COUNT(*) FROM iods")
    if n_iods < MIN_IODS:
        problems.append(f"count(iods) is {n_iods}, below the minimum of {MIN_IODS}")
    if vector_rows is not None and n_chunks != vector_rows:
        problems.append(
            f"count(chunks) is {n_chunks} but the vector matrix holds {vector_rows} rows"
        )
    orphans = _scalar(
        conn,
        "SELECT COUNT(*) FROM chunks AS c "
        "LEFT JOIN sections AS s ON s.part = c.part AND s.section_id = c.section_id "
        "WHERE s.part IS NULL",
    )
    if orphans:
        problems.append(f"{orphans} chunks reference a section_id that does not exist")
    n_fts = _scalar(conn, "SELECT COUNT(*) FROM chunks_fts")
    if n_fts != n_chunks:
        problems.append(f"chunks_fts covers {n_fts} rows but chunks holds {n_chunks}")
    return problems
