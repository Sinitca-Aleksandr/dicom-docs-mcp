"""Index build and store of dicom-docs-mcp (plan §5.4, §5.5, §5.7; iterations It7 and It9).

The chunker turns the records of :mod:`dicom_docs_mcp.docbook` into
:class:`~dicom_docs_mcp.index.chunker.ChunkRecord` values — narrative prose chunks, table rows,
registry entries, UID entries and code chunks under a token budget with context headers and
extracted tags. The store of It9 persists them: :mod:`~dicom_docs_mcp.index.schema` carries the
SQLite schema v1, :class:`~dicom_docs_mcp.index.writer.IndexWriter` the build-time writer (one
transaction per unit, FTS5 population, integrity checks, ``READY``),
:class:`~dicom_docs_mcp.index.reader.IndexReader` the read-only thread-safe reader,
:mod:`~dicom_docs_mcp.index.fts` the FTS5 query helpers and
:class:`~dicom_docs_mcp.index.vectors.VectorMatrix` the memory-mapped vector matrix.
"""

from __future__ import annotations

from dicom_docs_mcp.index.chunker import (
    ChunkKind,
    ChunkPolicy,
    ChunkRecord,
    TokenCounter,
    build_chunks,
    chunk_tags_tokens,
    split_prose,
)
from dicom_docs_mcp.index.errors import (
    IndexCorruptError,
    IndexNotReadyError,
    IndexVersionError,
    IndexWriteError,
)
from dicom_docs_mcp.index.fts import (
    fts_query,
    search_chunks,
    search_codes,
    search_data_elements,
    search_uids,
)
from dicom_docs_mcp.index.reader import (
    ChunkRow,
    CodeRow,
    IndexReader,
    IodModuleRow,
    ModuleRow,
    PartRow,
    SopClassRow,
    UidRow,
    WarningRow,
)
from dicom_docs_mcp.index.schema import DDL, SCHEMA_VERSION, apply_schema
from dicom_docs_mcp.index.vectors import VECTOR_FILE_NAME, VectorMatrix, VectorWriter
from dicom_docs_mcp.index.writer import IndexWriter

__all__ = [
    "DDL",
    "SCHEMA_VERSION",
    "VECTOR_FILE_NAME",
    "ChunkKind",
    "ChunkPolicy",
    "ChunkRecord",
    "ChunkRow",
    "CodeRow",
    "IndexCorruptError",
    "IndexNotReadyError",
    "IndexReader",
    "IndexVersionError",
    "IndexWriteError",
    "IndexWriter",
    "IodModuleRow",
    "ModuleRow",
    "PartRow",
    "SopClassRow",
    "TokenCounter",
    "UidRow",
    "VectorMatrix",
    "VectorWriter",
    "WarningRow",
    "apply_schema",
    "build_chunks",
    "chunk_tags_tokens",
    "fts_query",
    "search_chunks",
    "search_codes",
    "search_data_elements",
    "search_uids",
    "split_prose",
]
