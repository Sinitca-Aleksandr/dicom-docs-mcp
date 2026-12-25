"""Unit tests of the It9 FTS5 helpers (plan §5.4, §5.11): query building, case and diacritics
folding, exact tag matching, the AND-to-OR fallback, candidate restriction and bm25 ordering.
Every text below is invented."""

from __future__ import annotations

import sqlite3
from collections.abc import Sequence
from pathlib import Path
from typing import Final

import pytest

from dicom_docs_mcp.index.fts import (
    fts_query,
    search_chunks,
    search_codes,
    search_data_elements,
    search_uids,
)
from dicom_docs_mcp.index.schema import apply_schema

FILLER: Final = "unrelated filler words about imaging acquisition reconstruction display"


def _conn(tmp_path: Path) -> sqlite3.Connection:
    """Return a fresh connection with the full schema applied."""
    conn = sqlite3.connect(tmp_path / "index.db")
    apply_schema(conn)
    conn.commit()
    return conn


def _add_chunks(conn: sqlite3.Connection, rows: Sequence[tuple[int, str, str]]) -> None:
    """Insert ``chunks`` rows and populate ``chunks_fts`` from them."""
    conn.executemany("INSERT INTO chunks(chunk_id, embed_text, tags) VALUES(?, ?, ?)", rows)
    conn.execute(
        "INSERT INTO chunks_fts(rowid, embed_text, tags) "
        "SELECT chunk_id, embed_text, tags FROM chunks"
    )
    conn.commit()


def test_fts_query_quotes_every_token() -> None:
    """``fts_query`` keeps the tokens as given and quotes each one (AND by juxtaposition)."""
    assert fts_query("Patient Name") == '"Patient" "Name"'


def test_fts_query_rejects_tokenless_text() -> None:
    """Text without a single alphanumeric token is a ``ValueError``, not an empty query."""
    with pytest.raises(ValueError, match="token"):
        fts_query("  ...  ")


def test_case_folding(tmp_path: Path) -> None:
    """``unicode61`` lowercases: ``PATIENT`` matches ``Patient`` and the other way round."""
    conn = _conn(tmp_path)
    try:
        _add_chunks(conn, [(0, "The Patient Name is stored here", "")])
        assert [int(row[0]) for row in search_chunks(conn, "PATIENT", None, 5)] == [0]
        assert [int(row[0]) for row in search_chunks(conn, "patient", None, 5)] == [0]
    finally:
        conn.close()


def test_diacritics_folding(tmp_path: Path) -> None:
    """``remove_diacritics 1`` folds both sides: ``cafe`` and ``café`` match ``café``."""
    conn = _conn(tmp_path)
    try:
        _add_chunks(conn, [(0, "demo café text", "")])
        assert [int(row[0]) for row in search_chunks(conn, "cafe", None, 5)] == [0]
        assert [int(row[0]) for row in search_chunks(conn, "café", None, 5)] == [0]
    finally:
        conn.close()


def test_tag_tokens_match_exactly(tmp_path: Path) -> None:
    """A tag token such as ``t00100010`` matches only the chunk that carries it."""
    conn = _conn(tmp_path)
    try:
        _add_chunks(
            conn,
            [
                (0, "first chunk about tags", "t00100010 t00100020"),
                (1, "second chunk", "t00100011"),
            ],
        )
        assert [int(row[0]) for row in search_chunks(conn, "t00100010", None, 5)] == [0]
        assert [int(row[0]) for row in search_chunks(conn, "t00100011", None, 5)] == [1]
        assert search_chunks(conn, "t00100099", None, 5) == []
    finally:
        conn.close()


def test_and_query_first_or_fallback(tmp_path: Path) -> None:
    """AND wins when it returns rows; OR takes over when AND returns nothing (§5.11)."""
    conn = _conn(tmp_path)
    try:
        _add_chunks(conn, [(0, "alpha beta", ""), (1, "beta gamma", "")])
        assert [int(row[0]) for row in search_chunks(conn, "alpha beta", None, 5)] == [0]
        rows = search_chunks(conn, "alpha gamma", None, 5)
        assert sorted(int(row[0]) for row in rows) == [0, 1]
    finally:
        conn.close()


def test_bm25_orders_relevant_first(tmp_path: Path) -> None:
    """The short chunk with the term ranks first; scores are raw ``bm25()`` (more negative is
    better) and ascend. Five filler chunks keep the idf positive."""
    conn = _conn(tmp_path)
    try:
        _add_chunks(
            conn,
            [
                (0, "patient name", ""),
                (1, f"the patient name appears once among {FILLER}", ""),
                (2, FILLER, ""),
                (3, f"{FILLER} more", ""),
                (4, f"even more {FILLER}", ""),
                (5, FILLER, ""),
                (6, f"{FILLER} again", ""),
            ],
        )
        rows = search_chunks(conn, "patient", None, 5)
        assert [int(row[0]) for row in rows] == [0, 1]
        assert rows[0][1] < rows[1][1]
        assert all(score < 0 for _, score in rows)
    finally:
        conn.close()


def test_candidate_sql_restricts_results(tmp_path: Path) -> None:
    """A literal candidate list and a subquery both restrict the searched chunks."""
    conn = _conn(tmp_path)
    try:
        _add_chunks(conn, [(0, "patient name", "t00100010"), (1, "patient name", "")])
        conn.execute("INSERT INTO chunk_tags(chunk_id, tag_int) VALUES(0, 66064)")
        assert [int(row[0]) for row in search_chunks(conn, "patient", "0", 5)] == [0]
        assert sorted(int(row[0]) for row in search_chunks(conn, "patient", "1, 0", 5)) == [0, 1]
        assert search_chunks(conn, "patient", "2", 5) == []
        rows = search_chunks(
            conn,
            "patient",
            "SELECT chunk_id FROM chunk_tags WHERE tag_int = 66064",
            5,
        )
        assert [int(row[0]) for row in rows] == [0]
    finally:
        conn.close()


def test_search_data_elements_with_fallback(tmp_path: Path) -> None:
    """``search_data_elements`` matches name and keyword and falls back from AND to OR."""
    conn = _conn(tmp_path)
    try:
        conn.executemany(
            "INSERT INTO data_elements(tag_int, name, keyword) VALUES(?, ?, ?)",
            [(66064, "Patient Name", "PatientName"), (66066, "Patient ID", "PatientID")],
        )
        conn.execute(
            "INSERT INTO data_elements_fts(rowid, name, keyword) "
            "SELECT tag_int, name, keyword FROM data_elements"
        )
        rows = search_data_elements(conn, "patient name", 5)
        assert [int(row[0]) for row in rows] == [66064]
        rows = search_data_elements(conn, "patient zzz", 5)
        assert sorted(int(row[0]) for row in rows) == [66064, 66066]
    finally:
        conn.close()


def test_search_uids(tmp_path: Path) -> None:
    """``search_uids`` returns ``(uid, score)`` pairs keyed by the UID string."""
    conn = _conn(tmp_path)
    try:
        conn.execute(
            "INSERT INTO uids(uid, name, uid_type) "
            "VALUES('1.2.840.10008.1.1', 'Verification SOP Class UID', 'SOP Class')"
        )
        conn.execute(
            "INSERT INTO uids(uid, name, uid_type) "
            "VALUES('1.2.840.10008.1.2.1', 'Explicit VR Little Endian', 'Transfer Syntax')"
        )
        conn.execute("INSERT INTO uids_fts(rowid, uid, name) SELECT rowid, uid, name FROM uids")
        rows = search_uids(conn, "verification", 5)
        assert [str(row[0]) for row in rows] == ["1.2.840.10008.1.1"]
        rows = search_uids(conn, "endian zzz", 5)
        assert [str(row[0]) for row in rows] == ["1.2.840.10008.1.2.1"]
    finally:
        conn.close()


def test_search_codes(tmp_path: Path) -> None:
    """``search_codes`` returns ``(cid, code_value, scheme, score)`` tuples."""
    conn = _conn(tmp_path)
    try:
        conn.execute(
            "INSERT INTO codes(cid, code_value, scheme, meaning) "
            "VALUES('CID 1', '110128', 'DCM', 'DEMO MEANING TEXT')"
        )
        conn.execute(
            "INSERT INTO codes_fts(rowid, meaning, code_value, scheme, cid) "
            "SELECT rowid, meaning, code_value, scheme, cid FROM codes"
        )
        rows = search_codes(conn, "demo", 5)
        assert len(rows) == 1
        assert rows[0][:3] == ("CID 1", "110128", "DCM")
        assert rows[0][3] < 0
    finally:
        conn.close()
