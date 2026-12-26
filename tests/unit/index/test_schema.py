"""Unit tests of the It9 schema DDL (plan §5.4): idempotent application on an empty file, the
complete table set and the external-content FTS5 tables that match their content columns by
name. Every text below is invented."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Final

from dicom_docs_mcp.constants import SCHEMA_VERSION as CONSTANTS_SCHEMA_VERSION
from dicom_docs_mcp.index.schema import DDL, SCHEMA_VERSION, apply_schema

EXPECTED_TABLES: Final = frozenset(
    {
        "meta",
        "parts",
        "anchors",
        "sections",
        "tables",
        "chunks",
        "chunks_fts",
        "chunk_tags",
        "chunk_iods",
        "chunk_modalities",
        "data_elements",
        "data_element_placeholders",
        "data_elements_fts",
        "attribute_usages",
        "iods",
        "iod_modalities",
        "modules",
        "macros",
        "iod_modules",
        "includes",
        "sop_classes",
        "uids",
        "uids_fts",
        "context_groups",
        "codes",
        "codes_fts",
    }
)


def _table_names(conn: sqlite3.Connection) -> set[str]:
    """Return every table name of ``conn`` as reported by ``sqlite_master``."""
    rows = conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'").fetchall()
    return {str(row[0]) for row in rows}


def test_schema_version_is_reexported_from_constants() -> None:
    """``schema.SCHEMA_VERSION`` is the constant of the package, not a second source."""
    assert SCHEMA_VERSION == CONSTANTS_SCHEMA_VERSION


def test_apply_schema_creates_every_table(tmp_path: Path) -> None:
    """One ``apply_schema`` on an empty file creates all 26 tables and FTS indexes of §5.4."""
    conn = sqlite3.connect(tmp_path / "index.db")
    try:
        apply_schema(conn)
        conn.commit()
        assert EXPECTED_TABLES <= _table_names(conn)
    finally:
        conn.close()


def test_apply_schema_is_idempotent(tmp_path: Path) -> None:
    """Applying the DDL twice changes nothing (``IF NOT EXISTS`` everywhere)."""
    conn = sqlite3.connect(tmp_path / "index.db")
    try:
        apply_schema(conn)
        conn.commit()
        before = _table_names(conn)
        apply_schema(conn)
        conn.commit()
        assert _table_names(conn) == before
    finally:
        conn.close()


def test_ddl_declares_all_four_external_content_tables() -> None:
    """The DDL carries the four ``content=`` options of plan §5.4."""
    for fragment in (
        "content='chunks'",
        "content='data_elements'",
        "content='uids'",
        "content='codes'",
    ):
        assert fragment in DDL


def test_chunks_fts_reads_values_from_chunks_by_column_name(tmp_path: Path) -> None:
    """External-content FTS5 matches columns by name: queries return the live ``chunks`` text."""
    conn = sqlite3.connect(tmp_path / "index.db")
    try:
        apply_schema(conn)
        conn.execute(
            "INSERT INTO chunks(chunk_id, embed_text, tags) VALUES(0, 'alpha beta', 't00100010')"
        )
        conn.execute(
            "INSERT INTO chunks(chunk_id, embed_text, tags) VALUES(1, 'gamma delta beta', '')"
        )
        conn.execute(
            "INSERT INTO chunks_fts(rowid, embed_text, tags) "
            "SELECT chunk_id, embed_text, tags FROM chunks"
        )
        rows = conn.execute(
            "SELECT rowid, embed_text FROM chunks_fts WHERE chunks_fts MATCH '\"alpha\"'"
        ).fetchall()
        assert [(int(row[0]), str(row[1])) for row in rows] == [(0, "alpha beta")]
        conn.execute("UPDATE chunks SET embed_text = 'omega beta' WHERE chunk_id = 0")
        rows = conn.execute(
            "SELECT rowid, embed_text FROM chunks_fts WHERE chunks_fts MATCH '\"beta\"'"
        ).fetchall()
        assert [(int(row[0]), str(row[1])) for row in rows] == [
            (0, "omega beta"),
            (1, "gamma delta beta"),
        ]
    finally:
        conn.close()


def test_data_elements_uids_and_codes_fts_round_trip(tmp_path: Path) -> None:
    """The other three external-content tables populate and match through their content."""
    conn = sqlite3.connect(tmp_path / "index.db")
    try:
        apply_schema(conn)
        conn.executemany(
            "INSERT INTO data_elements(tag_int, name, keyword) VALUES(?, ?, ?)",
            [(66064, "Patient Name", "PatientName"), (66066, "Patient ID", "PatientID")],
        )
        conn.execute(
            "INSERT INTO data_elements_fts(rowid, name, keyword) "
            "SELECT tag_int, name, keyword FROM data_elements"
        )
        rows = conn.execute(
            "SELECT rowid FROM data_elements_fts WHERE data_elements_fts MATCH '\"patient\"'"
        ).fetchall()
        assert [int(row[0]) for row in rows] == [66064, 66066]

        conn.execute(
            "INSERT INTO uids(uid, name) VALUES('1.2.840.10008.1.1', 'Verification SOP Class UID')"
        )
        conn.execute("INSERT INTO uids_fts(rowid, uid, name) SELECT rowid, uid, name FROM uids")
        rows = conn.execute(
            "SELECT uid FROM uids_fts WHERE uids_fts MATCH '\"verification\"'"
        ).fetchall()
        assert [str(row[0]) for row in rows] == ["1.2.840.10008.1.1"]

        conn.execute(
            "INSERT INTO codes(cid, code_value, scheme, meaning) "
            "VALUES('CID 1', '110128', 'DCM', 'DEMO MEANING')"
        )
        conn.execute(
            "INSERT INTO codes_fts(rowid, meaning, code_value, scheme, cid) "
            "SELECT rowid, meaning, code_value, scheme, cid FROM codes"
        )
        rows = conn.execute(
            "SELECT cid, code_value FROM codes_fts WHERE codes_fts MATCH '\"demo\"'"
        ).fetchall()
        assert [(str(row[0]), str(row[1])) for row in rows] == [("CID 1", "110128")]
    finally:
        conn.close()
