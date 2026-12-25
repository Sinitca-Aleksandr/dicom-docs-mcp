"""Index build of dicom-docs-mcp (plan §5.4, §5.5, §5.7).

The chunker turns the records of :mod:`dicom_docs_mcp.docbook` into
:class:`~dicom_docs_mcp.index.chunker.ChunkRecord` values — narrative prose chunks, table rows,
registry entries, UID entries and code chunks under a token budget with context headers and
extracted tags. The SQLite store, the FTS5 index and the vector matrix of plan §5.4 and §5.5
are added by It9.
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

__all__ = [
    "ChunkKind",
    "ChunkPolicy",
    "ChunkRecord",
    "TokenCounter",
    "build_chunks",
    "chunk_tags_tokens",
    "split_prose",
]
