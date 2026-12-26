"""The SQLite schema v1 of the index store (plan §5.4; iteration It9).

:data:`DDL` is the complete schema as one SQL string — every table of §5.4 plus the four
external-content FTS5 tables — and :func:`apply_schema` executes it idempotently on an empty or
an already-built database (``IF NOT EXISTS`` everywhere). The FTS5 tables are external-content
tables whose columns match the content tables by name; their values are read from the content
tables at query time. The DDL declares no foreign keys: referential integrity is checked by
:func:`dicom_docs_mcp.index.writer.IndexWriter.integrity_check` instead. The store keeps the
default journal mode (no WAL): one writer at a time, and the finished directory is swapped in
atomically, so a stray ``-wal`` file would only complicate the swap.
"""

from __future__ import annotations

import sqlite3
from typing import Final

from dicom_docs_mcp.constants import SCHEMA_VERSION

__all__ = [
    "DB_FILE_NAME",
    "DDL",
    "READY_FILE_NAME",
    "SCHEMA_VERSION",
    "apply_schema",
]

DB_FILE_NAME: Final = "index.db"
"""Name of the SQLite database inside an index or staging directory (plan §5.2)."""

READY_FILE_NAME: Final = "READY"
"""Name of the JSON readiness file inside an index or staging directory (plan §5.2)."""

DDL: Final = """
CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY,
    value TEXT
);

CREATE TABLE IF NOT EXISTS parts (
    part TEXT PRIMARY KEY,
    number TEXT,
    title TEXT,
    xml_id TEXT,
    sha256 TEXT,
    bytes INTEGER,
    extracted_at TEXT,
    status TEXT,
    warnings_json TEXT
);

CREATE TABLE IF NOT EXISTS anchors (
    part TEXT,
    xml_id TEXT,
    kind TEXT,
    label TEXT,
    title TEXT,
    section_id TEXT,
    PRIMARY KEY (part, xml_id)
);

CREATE TABLE IF NOT EXISTS sections (
    part TEXT,
    section_id TEXT,
    label TEXT,
    title TEXT,
    breadcrumb TEXT,
    parent_id TEXT,
    depth INTEGER,
    ord INTEGER,
    text_md TEXT,
    char_count INTEGER,
    role TEXT,
    role_id INTEGER,
    kind TEXT,
    embed_prose INTEGER,
    PRIMARY KEY (part, section_id)
);

CREATE TABLE IF NOT EXISTS tables (
    part TEXT,
    table_id TEXT,
    section_id TEXT,
    label TEXT,
    caption TEXT,
    role TEXT,
    n_rows INTEGER,
    n_cols INTEGER,
    header_json TEXT,
    rows_json TEXT,
    markdown TEXT,
    PRIMARY KEY (part, table_id)
);

CREATE TABLE IF NOT EXISTS chunks (
    chunk_id INTEGER PRIMARY KEY,
    part TEXT,
    section_id TEXT,
    anchor_id TEXT,
    kind TEXT,
    ord INTEGER,
    context_hdr TEXT,
    text TEXT,
    embed_text TEXT,
    tags TEXT,
    token_count INTEGER,
    content_hash TEXT,
    is_generic INTEGER
);

CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
    embed_text, tags,
    content='chunks', content_rowid='chunk_id',
    tokenize='unicode61 remove_diacritics 1'
);

CREATE TABLE IF NOT EXISTS chunk_tags (
    chunk_id INTEGER,
    tag_int INTEGER,
    PRIMARY KEY (chunk_id, tag_int)
);

CREATE TABLE IF NOT EXISTS chunk_iods (
    chunk_id INTEGER,
    iod_id INTEGER,
    PRIMARY KEY (chunk_id, iod_id)
);

CREATE TABLE IF NOT EXISTS chunk_modalities (
    chunk_id INTEGER,
    modality TEXT,
    PRIMARY KEY (chunk_id, modality)
);

CREATE TABLE IF NOT EXISTS data_elements (
    tag_int INTEGER PRIMARY KEY,
    group_n INTEGER,
    element_n INTEGER,
    tag_str TEXT,
    name TEXT,
    keyword TEXT,
    vr TEXT,
    vm TEXT,
    registry TEXT,
    retired INTEGER,
    part TEXT,
    section_id TEXT,
    anchor_id TEXT
);

CREATE TABLE IF NOT EXISTS data_element_placeholders (
    rowid INTEGER PRIMARY KEY,
    part TEXT,
    section_id TEXT,
    anchor_id TEXT,
    tag_str TEXT,
    name TEXT,
    keyword TEXT,
    vr TEXT,
    vm TEXT,
    registry TEXT
);

CREATE VIRTUAL TABLE IF NOT EXISTS data_elements_fts USING fts5(
    name, keyword,
    content='data_elements', content_rowid='tag_int',
    tokenize='unicode61 remove_diacritics 1'
);

CREATE TABLE IF NOT EXISTS attribute_usages (
    usage_id INTEGER PRIMARY KEY,
    tag_int INTEGER,
    part TEXT,
    section_id TEXT,
    anchor_id TEXT,
    table_id TEXT,
    row_ord INTEGER,
    owner_kind TEXT,
    owner_id INTEGER,
    owner_name TEXT,
    name TEXT,
    type_code TEXT,
    description_md TEXT
);

CREATE TABLE IF NOT EXISTS iods (
    iod_id INTEGER PRIMARY KEY,
    name TEXT UNIQUE,
    title TEXT,
    part TEXT,
    section_id TEXT,
    is_generic INTEGER,
    mapped INTEGER
);

CREATE TABLE IF NOT EXISTS iod_modalities (
    iod_id INTEGER,
    modality TEXT,
    PRIMARY KEY (iod_id, modality)
);

CREATE TABLE IF NOT EXISTS modules (
    module_id INTEGER PRIMARY KEY,
    name TEXT,
    part TEXT,
    section_id TEXT,
    UNIQUE (part, section_id)
);

CREATE TABLE IF NOT EXISTS macros (
    macro_id INTEGER PRIMARY KEY,
    name TEXT,
    part TEXT,
    section_id TEXT,
    UNIQUE (part, section_id)
);

CREATE TABLE IF NOT EXISTS iod_modules (
    iod_id INTEGER,
    module_id INTEGER,
    ie TEXT,
    usage TEXT,
    reference_id TEXT,
    PRIMARY KEY (iod_id, module_id)
);

CREATE TABLE IF NOT EXISTS includes (
    parent_kind TEXT,
    parent_id INTEGER,
    macro_id INTEGER,
    PRIMARY KEY (parent_kind, parent_id, macro_id)
);

CREATE TABLE IF NOT EXISTS sop_classes (
    uid TEXT PRIMARY KEY,
    name TEXT,
    iod_id INTEGER,
    part TEXT,
    section_id TEXT
);

CREATE TABLE IF NOT EXISTS uids (
    uid TEXT PRIMARY KEY,
    name TEXT,
    uid_type TEXT,
    part TEXT,
    section_id TEXT,
    anchor_id TEXT
);

CREATE VIRTUAL TABLE IF NOT EXISTS uids_fts USING fts5(
    uid, name,
    content='uids', content_rowid='rowid',
    tokenize='unicode61 remove_diacritics 1'
);

CREATE TABLE IF NOT EXISTS context_groups (
    cid TEXT PRIMARY KEY,
    uid TEXT,
    title TEXT,
    keyword TEXT,
    part TEXT,
    section_id TEXT,
    description_md TEXT,
    code_count INTEGER
);

CREATE TABLE IF NOT EXISTS codes (
    cid TEXT,
    code_value TEXT,
    scheme TEXT,
    meaning TEXT,
    retired INTEGER,
    PRIMARY KEY (cid, code_value, scheme)
);

CREATE VIRTUAL TABLE IF NOT EXISTS codes_fts USING fts5(
    meaning, code_value, scheme, cid,
    content='codes', content_rowid='rowid',
    tokenize='unicode61 remove_diacritics 1'
);
"""
"""The complete schema v1 as one SQL string (plan §5.4), including the It5 additions
(``sections.kind`` / ``sections.embed_prose``, ``tables.header_json`` / ``tables.rows_json``,
``data_elements.tag_str``), the It9 ``chunks.tags`` column and ``data_element_placeholders``."""


def apply_schema(conn: sqlite3.Connection) -> None:
    """Create every table and FTS index of schema v1 that does not exist yet.

    Safe to call repeatedly on the same connection and on an already-built database.
    """
    conn.executescript(DDL)
