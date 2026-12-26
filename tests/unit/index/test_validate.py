"""Unit tests of the It11 corpus-level index validation (plan §5.3).

Every index below is built with raw SQL in ``tmp_path``: invented rows only, no DICOM Standard
text. The checks mirror :func:`dicom_docs_mcp.index.validate.validate_index`: the required parts,
the corpus sizes, the chunk/vector alignment, the section links and the FTS counts.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Final

import pytest

from dicom_docs_mcp.constants import SCHEMA_VERSION
from dicom_docs_mcp.index.errors import IndexCorruptError
from dicom_docs_mcp.index.reader import IndexReader
from dicom_docs_mcp.index.schema import READY_FILE_NAME, apply_schema
from dicom_docs_mcp.index.validate import MIN_DATA_ELEMENTS, MIN_IODS, validate_index
from dicom_docs_mcp.index.vectors import VECTOR_FILE_NAME

DIM: Final = 4
"""Dimension of the invented vectors of every test index."""


def _build_index(
    tmp_path: Path,
    *,
    parts: tuple[str, ...] = ("PS3.03", "PS3.06"),
    data_elements: int = MIN_DATA_ELEMENTS,
    iods: int = MIN_IODS,
    chunks: int = 10,
    vector_rows: int | None = None,
    fts: bool = True,
) -> Path:
    """Build a synthetic index directory; ``vector_rows`` defaults to ``chunks``."""
    directory = tmp_path / "index"
    directory.mkdir(parents=True, exist_ok=True)
    db_path = directory / "index.db"
    conn = sqlite3.connect(db_path)
    apply_schema(conn)
    conn.executemany(
        "INSERT INTO parts(part, title) VALUES(?, ?)", [(p, f"Invented {p}") for p in parts]
    )
    conn.executemany(
        "INSERT INTO data_elements(tag_int, name, part) VALUES(?, ?, 'PS3.06')",
        [(0x00100000 + n, f"Invented Element {n}") for n in range(data_elements)],
    )
    conn.executemany(
        "INSERT INTO iods(name, part) VALUES(?, 'PS3.03')",
        [(f"Invented IOD {n}",) for n in range(iods)],
    )
    conn.executemany(
        "INSERT INTO sections(part, section_id, text_md) VALUES('PS3.06', ?, 'invented')",
        [(f"sect_{n}",) for n in range(chunks)],
    )
    conn.executemany(
        "INSERT INTO chunks(chunk_id, part, section_id, text, embed_text, content_hash) "
        "VALUES(?, 'PS3.06', ?, ?, ?, ?)",
        [
            (n, f"sect_{n}", f"invented text {n}", f"invented text {n}", f"hash-{n}")
            for n in range(chunks)
        ],
    )
    if fts:
        conn.execute("INSERT INTO chunks_fts(chunks_fts) VALUES('rebuild')")
    conn.commit()
    conn.close()
    rows = chunks if vector_rows is None else vector_rows
    (directory / VECTOR_FILE_NAME).write_bytes(b"\x00" * (rows * DIM * 4))
    conn = sqlite3.connect(db_path)
    conn.executemany(
        "INSERT OR REPLACE INTO meta(key, value) VALUES(?, ?)",
        [
            ("schema_version", str(SCHEMA_VERSION)),
            ("embedding_dim", str(DIM)),
            ("embedding_fingerprint", "fp-test"),
            ("complete", "1"),
        ],
    )
    conn.commit()
    conn.close()
    ready = {
        "chunk_count": chunks,
        "dim": DIM,
        "embedding_fingerprint": "fp-test",
        "built_at": "2026-01-01T00:00:00+00:00",
    }
    (directory / READY_FILE_NAME).write_text(json.dumps(ready), encoding="utf-8")
    return directory


def _open_conn(directory: Path) -> sqlite3.Connection:
    """Return a plain connection to the index database of ``directory``."""
    return sqlite3.connect(directory / "index.db")


def test_valid_index_has_no_problems(tmp_path: Path) -> None:
    """A full synthetic index passes every §5.3 check on the connection path."""
    directory = _build_index(tmp_path)
    conn = _open_conn(directory)
    try:
        assert validate_index(conn) == []
    finally:
        conn.close()


def test_valid_index_via_reader(tmp_path: Path) -> None:
    """The same index passes through :class:`IndexReader` (the vector rows come from the matrix)."""
    directory = _build_index(tmp_path)
    reader = IndexReader.open(directory)
    try:
        assert validate_index(reader) == []
    finally:
        reader.close()


def test_missing_required_part_is_a_problem(tmp_path: Path) -> None:
    """An index without PS3.03 or PS3.06 is incomplete."""
    directory = _build_index(tmp_path, parts=("PS3.06",))
    conn = _open_conn(directory)
    try:
        problems = validate_index(conn)
    finally:
        conn.close()
    assert any("PS3.03" in problem for problem in problems)


def test_too_few_data_elements_is_a_problem(tmp_path: Path) -> None:
    """One row below the registry minimum fails the check."""
    directory = _build_index(tmp_path, data_elements=MIN_DATA_ELEMENTS - 1)
    conn = _open_conn(directory)
    try:
        problems = validate_index(conn)
    finally:
        conn.close()
    assert any("data_elements" in problem for problem in problems)


def test_too_few_iods_is_a_problem(tmp_path: Path) -> None:
    """One IOD below the minimum fails the check."""
    directory = _build_index(tmp_path, iods=MIN_IODS - 1)
    conn = _open_conn(directory)
    try:
        problems = validate_index(conn)
    finally:
        conn.close()
    assert any("iods" in problem for problem in problems)


def test_chunk_vector_mismatch_on_the_connection_path(tmp_path: Path) -> None:
    """A vector file shorter than the chunk count fails the check."""
    directory = _build_index(tmp_path, chunks=10, vector_rows=9)
    conn = _open_conn(directory)
    try:
        problems = validate_index(conn)
    finally:
        conn.close()
    assert any("vector" in problem for problem in problems)


def test_chunk_vector_mismatch_raises_on_the_reader_path(tmp_path: Path) -> None:
    """``IndexReader.open`` rejects a mismatched vector matrix before validation runs."""
    directory = _build_index(tmp_path, chunks=10, vector_rows=9)
    with pytest.raises(IndexCorruptError):
        IndexReader.open(directory)


def test_orphan_chunk_section_is_a_problem(tmp_path: Path) -> None:
    """A chunk whose ``section_id`` is not in ``sections`` fails the check."""
    directory = _build_index(tmp_path)
    conn = _open_conn(directory)
    try:
        conn.execute(
            "INSERT INTO chunks(chunk_id, part, section_id, text, embed_text, content_hash) "
            "VALUES(99, 'PS3.06', 'sect_missing', 'x', 'x', 'hash-99')"
        )
        conn.commit()
        problems = validate_index(conn)
    finally:
        conn.close()
    assert any("section_id" in problem for problem in problems)


def test_missing_vectors_file_is_a_problem(tmp_path: Path) -> None:
    """A database without its vector file cannot be checked and reports a problem."""
    directory = _build_index(tmp_path)
    (directory / VECTOR_FILE_NAME).unlink()
    conn = _open_conn(directory)
    try:
        problems = validate_index(conn)
    finally:
        conn.close()
    assert any(VECTOR_FILE_NAME in problem for problem in problems)


def test_fts_count_mismatch_is_a_problem(tmp_path: Path) -> None:
    """A ``chunks_fts`` that does not cover the chunks fails the §5.3 count check.

    With the external-content schema SQLite passes ``COUNT(*)`` through to the content table
    (verified on 3.49.1), so only a corrupted ``chunks_fts`` — simulated here as a plain table
    holding fewer rows — reaches the branch the check exists for.
    """
    directory = _build_index(tmp_path)
    conn = _open_conn(directory)
    try:
        conn.execute("DROP TABLE chunks_fts")
        conn.execute("CREATE TABLE chunks_fts(rowid INTEGER PRIMARY KEY, embed_text TEXT)")
        conn.execute("INSERT INTO chunks_fts(rowid, embed_text) VALUES(1, 'only one')")
        conn.commit()
        problems = validate_index(conn)
    finally:
        conn.close()
    assert any("chunks_fts" in problem for problem in problems)
