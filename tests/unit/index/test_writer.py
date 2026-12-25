"""Unit tests of the It9 :class:`IndexWriter` (plan §5.3-§5.5): meta seeding, sequential chunk
ids aligned with the vector rows, FTS population and rebuild, the integrity checks, ``READY``
and vacuum. Every text below is invented."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Final, cast

import numpy as np
import pytest

from dicom_docs_mcp.constants import EXTRACTOR_VERSION, SCHEMA_VERSION
from dicom_docs_mcp.docbook.records import (
    IodModuleRecord,
    IodRecord,
    PartRecord,
    SectionRecord,
    WarningRecord,
)
from dicom_docs_mcp.index.chunker import ChunkKind, ChunkRecord
from dicom_docs_mcp.index.vectors import VectorMatrix
from dicom_docs_mcp.index.writer import IndexWriter

DIM: Final = 8


def _chunk(ord_: int = 0, text: str = "demo text", tags: tuple[int, ...] = ()) -> ChunkRecord:
    """Return an invented narrative chunk."""
    return ChunkRecord(
        part="PS3.06",
        section_id="sect_demo",
        anchor_id="sect_demo",
        kind=ChunkKind.NARRATIVE,
        ord=ord_,
        context_hdr="PS3.06 9.1 Demo Section",
        text=text,
        embed_text=f"PS3.06 9.1 Demo Section\n{text}",
        token_count=len(text.split()),
        content_hash=f"hash-{ord_}-{text}",
        is_generic=False,
        tags=tags,
    )


def _section(section_id: str = "sect_demo") -> SectionRecord:
    """Return a minimal invented section record."""
    return SectionRecord(
        part="PS3.06",
        section_id=section_id,
        kind="section",
        label="9.1",
        title="Demo Section",
        breadcrumb="PS3.06 › 9.1 › Demo Section",
        parent_id="",
        depth=1,
        ord=0,
        text_md="demo text",
        embed_prose=True,
        role="",
    )


def _vectors(count: int, seed: int) -> np.typing.NDArray[np.float32]:
    """Return ``count`` deterministic float32 rows of ``DIM`` values."""
    rng = np.random.default_rng(seed)
    return rng.standard_normal((count, DIM), dtype=np.float32)


def _writer(tmp_path: Path) -> IndexWriter:
    """Return a writer on ``tmp_path/staging``."""
    return IndexWriter.open(
        tmp_path / "staging", DIM, provider="fake", model="fake-8", fingerprint="fp-seed"
    )


def _db_path(tmp_path: Path) -> Path:
    """Return the path of the staging database."""
    return tmp_path / "staging" / "index.db"


def _meta(db_path: Path) -> dict[str, str]:
    """Return the ``meta`` rows of ``db_path`` as a dict."""
    conn = sqlite3.connect(db_path)
    try:
        return {str(row[0]): str(row[1]) for row in conn.execute("SELECT key, value FROM meta")}
    finally:
        conn.close()


def test_open_creates_files_and_meta_rows(tmp_path: Path) -> None:
    """``open`` creates ``index.db`` and ``vectors.f32`` and seeds the meta rows."""
    writer = _writer(tmp_path)
    try:
        assert _db_path(tmp_path).is_file()
        assert (tmp_path / "staging" / "vectors.f32").is_file()
        meta = _meta(_db_path(tmp_path))
        assert meta["schema_version"] == str(SCHEMA_VERSION)
        assert meta["extractor_version"] == EXTRACTOR_VERSION
        assert meta["embedding_dim"] == str(DIM)
        assert meta["embedding_provider"] == "fake"
        assert meta["embedding_model"] == "fake-8"
        assert meta["embedding_fingerprint"] == "fp-seed"
        assert meta["complete"] == "0"
        assert meta["created_at"]
    finally:
        writer.close()


def test_insert_chunks_assigns_sequential_ids_and_aligns_vectors(tmp_path: Path) -> None:
    """Ids continue across calls, ``tags`` are stored as tokens and row ``i`` is chunk ``i``."""
    writer = _writer(tmp_path)
    try:
        writer.insert_section(_section())
        first_vectors = _vectors(2, 1)
        first = writer.insert_chunks(
            [_chunk(ord_=0), _chunk(ord_=1, text="second", tags=(0x00100010, 0x00100020))],
            first_vectors,
        )
        second_vectors = _vectors(1, 2)
        second = writer.insert_chunks([_chunk(text="third")], second_vectors)
        assert first == [0, 1]
        assert second == [2]
        assert writer.vectors.row_count == 3
        conn = sqlite3.connect(_db_path(tmp_path))
        try:
            row = conn.execute("SELECT tags FROM chunks WHERE chunk_id = 1").fetchone()
        finally:
            conn.close()
        assert row is not None
        assert str(row[0]) == "t00100010 t00100020"
        matrix = VectorMatrix.open(tmp_path / "staging" / "vectors.f32", 3, DIM)
        try:
            assert np.allclose(matrix.row(0), first_vectors[0])
            assert np.allclose(matrix.row(1), first_vectors[1])
            assert np.allclose(matrix.row(2), second_vectors[0])
        finally:
            matrix.close()
    finally:
        writer.close()


def test_insert_chunks_rejects_mismatched_vectors(tmp_path: Path) -> None:
    """Wrong vector counts or dimensions fail before anything is written."""
    writer = _writer(tmp_path)
    try:
        with pytest.raises(ValueError, match="one vector row"):
            writer.insert_chunks([_chunk(), _chunk()], _vectors(1, 1))
        with pytest.raises(ValueError, match="dim"):
            writer.insert_chunks([_chunk()], np.zeros((1, DIM + 1), dtype=np.float32))
        with pytest.raises(ValueError, match="float32"):
            writer.insert_chunks(
                [_chunk()],
                cast(
                    "np.typing.NDArray[np.float32]",
                    np.zeros((1, DIM), dtype=np.float64),
                ),
            )
        conn = sqlite3.connect(_db_path(tmp_path))
        try:
            count = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()
        finally:
            conn.close()
        assert count is not None
        assert int(count[0]) == 0
        assert writer.vectors.row_count == 0
    finally:
        writer.close()


def _minimal_built(writer: IndexWriter) -> None:
    """Insert one part, one section, one chunk with a vector and build the FTS."""
    writer.insert_part(PartRecord("PS3.06", "2026e", "Data Dictionary", "dicom-part06"))
    writer.insert_section(_section())
    writer.insert_chunks([_chunk(text="alpha beta")], _vectors(1, 1))
    writer.build_fts()


def test_integrity_check_clean_after_minimal_build(tmp_path: Path) -> None:
    """A minimal build passes every integrity check."""
    writer = _writer(tmp_path)
    try:
        _minimal_built(writer)
        assert writer.integrity_check() == []
    finally:
        writer.close()


def test_integrity_check_detects_missing_section(tmp_path: Path) -> None:
    """A chunk whose section was deleted is reported."""
    writer = _writer(tmp_path)
    try:
        _minimal_built(writer)
        conn = sqlite3.connect(_db_path(tmp_path))
        try:
            conn.execute("DELETE FROM sections")
            conn.commit()
        finally:
            conn.close()
        problems = writer.integrity_check()
        assert problems
        assert any("section" in problem for problem in problems)
    finally:
        writer.close()


def test_integrity_check_detects_vector_count_mismatch(tmp_path: Path) -> None:
    """A truncated ``vectors.f32`` is reported even when the tracked row count still matches."""
    writer = _writer(tmp_path)
    try:
        writer.insert_part(PartRecord("PS3.06", "2026e", "Data Dictionary", "dicom-part06"))
        writer.insert_section(_section())
        writer.insert_chunks([_chunk(), _chunk(ord_=1)], _vectors(2, 1))
        writer.build_fts()
        path = tmp_path / "staging" / "vectors.f32"
        with open(path, "r+b") as handle:
            handle.truncate(path.stat().st_size - DIM * 4)
        problems = writer.integrity_check()
        assert any("vectors.f32" in problem for problem in problems)
    finally:
        writer.close()


def test_integrity_check_detects_orphan_chunk_tags(tmp_path: Path) -> None:
    """``chunk_tags`` rows without a chunk are reported."""
    writer = _writer(tmp_path)
    try:
        _minimal_built(writer)
        writer.insert_chunk_tags(999, [0x00100010])
        problems = writer.integrity_check()
        assert any("chunk_tags" in problem for problem in problems)
    finally:
        writer.close()


def test_build_fts_populates_and_rebuilds(tmp_path: Path) -> None:
    """``build_fts`` fills the index and a second call rebuilds it without duplicates."""
    writer = _writer(tmp_path)
    try:
        _minimal_built(writer)
        conn = sqlite3.connect(_db_path(tmp_path))
        try:
            rows = conn.execute(
                "SELECT rowid FROM chunks_fts WHERE chunks_fts MATCH '\"alpha\"'"
            ).fetchall()
            assert [int(row[0]) for row in rows] == [0]
        finally:
            conn.close()
        writer.build_fts()
        conn = sqlite3.connect(_db_path(tmp_path))
        try:
            rows = conn.execute(
                "SELECT rowid FROM chunks_fts WHERE chunks_fts MATCH '\"alpha\"'"
            ).fetchall()
            assert [int(row[0]) for row in rows] == [0]
        finally:
            conn.close()
    finally:
        writer.close()


def test_write_ready_marks_complete_and_writes_ready_file(tmp_path: Path) -> None:
    """``write_ready`` sets ``complete=1``, writes ``counts_json`` and the atomic READY file."""
    writer = _writer(tmp_path)
    try:
        _minimal_built(writer)
        assert writer.integrity_check() == []
        writer.write_ready("fp-final")
        ready_path = tmp_path / "staging" / "READY"
        ready = json.loads(ready_path.read_text(encoding="utf-8"))
        assert ready["chunk_count"] == 1
        assert ready["dim"] == DIM
        assert ready["embedding_fingerprint"] == "fp-final"
        assert ready["built_at"]
        meta = _meta(_db_path(tmp_path))
        assert meta["complete"] == "1"
        counts = json.loads(meta["counts_json"])
        assert counts["chunks"] == 1
        assert not (tmp_path / "staging" / "READY.tmp").exists()
    finally:
        writer.close()


def test_vacuum_runs(tmp_path: Path) -> None:
    """``vacuum`` compacts the database without raising."""
    writer = _writer(tmp_path)
    try:
        _minimal_built(writer)
        writer.vacuum()
        assert writer.integrity_check() == []
    finally:
        writer.close()


def test_insert_warning_appends_to_part_warnings(tmp_path: Path) -> None:
    """Warnings accumulate in ``parts.warnings_json`` in insertion order."""
    writer = _writer(tmp_path)
    try:
        writer.insert_part(PartRecord("PS3.06", "2026e", "Data Dictionary", "dicom-part06"))
        writer.insert_warning(WarningRecord("PS3.06", "sect_demo", "first problem"))
        writer.insert_warning(WarningRecord("PS3.06", "", "second problem"))
        conn = sqlite3.connect(_db_path(tmp_path))
        try:
            row = conn.execute("SELECT warnings_json FROM parts WHERE part = 'PS3.06'").fetchone()
        finally:
            conn.close()
        assert row is not None
        warnings = json.loads(str(row[0]))
        assert [entry["message"] for entry in warnings] == ["first problem", "second problem"]
        assert [entry["section_id"] for entry in warnings] == ["sect_demo", ""]
    finally:
        writer.close()


def test_insert_iod_and_modules_are_idempotent_on_keys(tmp_path: Path) -> None:
    """Re-inserting an IOD or a module returns the existing id instead of failing."""
    writer = _writer(tmp_path)
    try:
        iod_id = writer.insert_iod(IodRecord("PS3.06", "CT Image", "CT Image IOD", "sect_iod"))
        assert iod_id == writer.insert_iod(
            IodRecord("PS3.06", "CT Image", "CT Image IOD", "sect_iod")
        )
        module_id = writer.insert_module("PS3.06", "sect_mod", "Patient Module")
        assert module_id == writer.insert_module("PS3.06", "sect_mod", "Patient Module")
        macro_id = writer.insert_macro("PS3.06", "sect_mac", "Demo Macro")
        macro_two_id = writer.insert_macro("PS3.06", "sect_mac2", "Demo Macro Two")
        writer.insert_iod_module(
            iod_id,
            module_id,
            IodModuleRecord(
                part="PS3.06",
                iod_name="CT Image",
                ie="Patient Module",
                module_name="Patient Module",
                usage="M",
                reference_id="sect_pt",
                reference_targetdoc="",
            ),
        )
        writer.insert_include("macro", macro_id, macro_two_id)
        conn = sqlite3.connect(_db_path(tmp_path))
        try:
            assert conn.execute("SELECT COUNT(*) FROM iods").fetchone() == (1,)
            assert conn.execute("SELECT COUNT(*) FROM iod_modules").fetchone() == (1,)
            assert conn.execute("SELECT COUNT(*) FROM includes").fetchone() == (1,)
        finally:
            conn.close()
    finally:
        writer.close()


def test_close_is_idempotent_and_context_manager_closes(tmp_path: Path) -> None:
    """The context manager closes the writer; a second ``close`` is a no-op."""
    with _writer(tmp_path) as writer:
        _minimal_built(writer)
    writer.close()
    with pytest.raises(sqlite3.ProgrammingError, match="closed"):
        writer.integrity_check()
