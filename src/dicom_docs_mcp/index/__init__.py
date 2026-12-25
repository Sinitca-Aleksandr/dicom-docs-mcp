"""Index build and store of dicom-docs-mcp (plan §5.3-§5.5, §5.7; iterations It7, It9 and It11).

The chunker turns the records of :mod:`dicom_docs_mcp.docbook` into
:class:`~dicom_docs_mcp.index.chunker.ChunkRecord` values — narrative prose chunks, table rows,
registry entries, UID entries and code chunks under a token budget with context headers and
extracted tags. The store of It9 persists them: :mod:`~dicom_docs_mcp.index.schema` carries the
SQLite schema v1, :class:`~dicom_docs_mcp.index.writer.IndexWriter` the build-time writer (one
transaction per unit, FTS5 population, integrity checks, ``READY``),
:class:`~dicom_docs_mcp.index.reader.IndexReader` the read-only thread-safe reader,
:mod:`~dicom_docs_mcp.index.fts` the FTS5 query helpers and
:class:`~dicom_docs_mcp.index.vectors.VectorMatrix` the memory-mapped vector matrix. The It11
layer builds and serves them: :class:`~dicom_docs_mcp.index.pipeline.BuildPipeline` the resumable
stage pipeline, :class:`~dicom_docs_mcp.index.manager.IndexManager` the active index with
invalidation and retention, :class:`~dicom_docs_mcp.index.jobs.JobRunner` the background job and
:func:`~dicom_docs_mcp.index.validate.validate_index` the corpus-level validity checks.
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
from dicom_docs_mcp.index.jobs import (
    Job,
    JobBusyError,
    JobRunner,
    JobState,
    ProgressFn,
    load_job_state,
)
from dicom_docs_mcp.index.manager import BuildReason, IndexHandle, IndexManager
from dicom_docs_mcp.index.pipeline import (
    EMBED_BATCH_SIZE,
    WITHDRAWN_PARTS,
    BuildError,
    BuildFailure,
    BuildPipeline,
    BuildResult,
    IndexSpec,
    iod_modalities_path,
    modality_mapping_hash,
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
from dicom_docs_mcp.index.validate import MIN_DATA_ELEMENTS, MIN_IODS, validate_index
from dicom_docs_mcp.index.vectors import VECTOR_FILE_NAME, VectorMatrix, VectorWriter
from dicom_docs_mcp.index.writer import IndexWriter

__all__ = [
    "DDL",
    "EMBED_BATCH_SIZE",
    "MIN_DATA_ELEMENTS",
    "MIN_IODS",
    "SCHEMA_VERSION",
    "VECTOR_FILE_NAME",
    "WITHDRAWN_PARTS",
    "BuildError",
    "BuildFailure",
    "BuildPipeline",
    "BuildReason",
    "BuildResult",
    "ChunkKind",
    "ChunkPolicy",
    "ChunkRecord",
    "ChunkRow",
    "CodeRow",
    "IndexCorruptError",
    "IndexHandle",
    "IndexManager",
    "IndexNotReadyError",
    "IndexReader",
    "IndexSpec",
    "IndexVersionError",
    "IndexWriteError",
    "IndexWriter",
    "IodModuleRow",
    "Job",
    "JobBusyError",
    "JobRunner",
    "JobState",
    "ModuleRow",
    "PartRow",
    "ProgressFn",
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
    "iod_modalities_path",
    "load_job_state",
    "modality_mapping_hash",
    "search_chunks",
    "search_codes",
    "search_data_elements",
    "search_uids",
    "split_prose",
    "validate_index",
]
