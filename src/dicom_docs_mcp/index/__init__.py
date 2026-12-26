"""Index build and store of dicom-docs-mcp (plan §5.3-§5.5, §5.7, §5.9, §5.11; It7-It12).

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
:func:`~dicom_docs_mcp.index.validate.validate_index` the corpus-level validity checks. The It12
layer is the read side: :mod:`~dicom_docs_mcp.index.scopes` computes the modality and IOD scopes
of §5.9, :mod:`~dicom_docs_mcp.index.search` fuses the FTS and vector search legs behind the
candidate filters, and :mod:`~dicom_docs_mcp.index.lookups` answers the tag, UID, section and
catalog lookups of §5.11.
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
from dicom_docs_mcp.index.lookups import list_catalog, lookup_tags, lookup_uids, read_section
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
from dicom_docs_mcp.index.scopes import ScopeReport, compute_scopes, load_iod_modalities
from dicom_docs_mcp.index.search import CandidateSet, FilterError, hybrid_search, resolve_filters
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
    "CandidateSet",
    "ChunkKind",
    "ChunkPolicy",
    "ChunkRecord",
    "ChunkRow",
    "CodeRow",
    "FilterError",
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
    "ScopeReport",
    "SopClassRow",
    "TokenCounter",
    "UidRow",
    "VectorMatrix",
    "VectorWriter",
    "WarningRow",
    "apply_schema",
    "build_chunks",
    "chunk_tags_tokens",
    "compute_scopes",
    "fts_query",
    "hybrid_search",
    "iod_modalities_path",
    "list_catalog",
    "load_iod_modalities",
    "load_job_state",
    "lookup_tags",
    "lookup_uids",
    "modality_mapping_hash",
    "read_section",
    "resolve_filters",
    "search_chunks",
    "search_codes",
    "search_data_elements",
    "search_uids",
    "split_prose",
    "validate_index",
]
