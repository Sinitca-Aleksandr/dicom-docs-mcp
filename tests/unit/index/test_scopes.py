"""Scope tests of :mod:`dicom_docs_mcp.index.scopes` (plan §5.9; iteration It12).

Every test builds the same small synthetic index with :class:`IndexWriter` — IOD, module, macro
(with an include cycle), SOP-class-group and plain sections plus one chunk per scope case — runs
:func:`compute_scopes` once and reads the stored scopes back from the staging ``index.db``. The
IOD names ``CT Image`` and ``Color Palette`` are real entries of the packaged
``resources/iod_modalities.yaml`` (the second one modality-agnostic); ``Invented IOD 99`` is
invented, so it stays unmapped. No DICOM Standard text is copied anywhere; every name and value
below is invented test data.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from pathlib import Path
from typing import Any, Final

import numpy as np
import pytest

from dicom_docs_mcp.docbook.records import (
    IodModuleRecord,
    IodRecord,
    PartRecord,
    SectionRecord,
    SopClassRecord,
)
from dicom_docs_mcp.index.chunker import ChunkKind, ChunkRecord
from dicom_docs_mcp.index.reader import IndexReader
from dicom_docs_mcp.index.schema import DB_FILE_NAME
from dicom_docs_mcp.index.scopes import ScopeReport, compute_scopes
from dicom_docs_mcp.index.search import CandidateSet, resolve_filters
from dicom_docs_mcp.index.writer import IndexWriter

PART: Final = "PS3.03"
"""The single part of the synthetic scope corpus."""

DIM: Final = 8
"""Vector dimension of the writer; every chunk stores a zero vector row so the corpus can be
opened as a finished index."""


def _rows(db_path: Path, sql: str, params: tuple[object, ...] = ()) -> list[tuple[Any, ...]]:
    """Return the rows of one read-only query against the staging index."""
    conn = sqlite3.connect(db_path)
    try:
        return conn.execute(sql, params).fetchall()
    finally:
        conn.close()


def _iod_id(db_path: Path, name: str) -> int:
    """Return the ``iod_id`` of one IOD name of the corpus."""
    row = _rows(db_path, "SELECT iod_id FROM iods WHERE name = ?", (name,))
    return int(row[0][0])


def _chunk_scope(db_path: Path, chunk_id: int) -> tuple[int, list[int], list[str]]:
    """Return ``(is_generic, iod_ids, modalities)`` stored for one chunk."""
    generic = int(
        _rows(db_path, "SELECT is_generic FROM chunks WHERE chunk_id = ?", (chunk_id,))[0][0]
    )
    iods = [
        int(row[0])
        for row in _rows(
            db_path,
            "SELECT iod_id FROM chunk_iods WHERE chunk_id = ? ORDER BY iod_id",
            (chunk_id,),
        )
    ]
    modalities = [
        str(row[0])
        for row in _rows(
            db_path,
            "SELECT modality FROM chunk_modalities WHERE chunk_id = ? ORDER BY modality",
            (chunk_id,),
        )
    ]
    return generic, iods, modalities


def _section(writer: IndexWriter, section_id: str, *, parent: str = "", role: str = "") -> None:
    """Insert one invented section of the scope corpus."""
    writer.insert_section(
        SectionRecord(
            part=PART,
            section_id=section_id,
            kind="section",
            label=section_id,
            title=f"Title {section_id}",
            breadcrumb=f"PS3.3 › {section_id}",
            parent_id=parent,
            depth=0,
            ord=0,
            text_md="x",
            embed_prose=True,
            role=role,
        )
    )


def _chunk(writer: IndexWriter, chunk_id: int, section_id: str, kind: ChunkKind) -> None:
    """Insert one invented chunk with a zero vector row; the writer assigns ``chunk_id``."""
    text = f"invented prose of {section_id}, kind {kind.value}"
    writer.insert_chunks(
        [
            ChunkRecord(
                part=PART,
                section_id=section_id,
                anchor_id=f"anchor_{chunk_id}",
                kind=kind,
                ord=chunk_id,
                context_hdr="PS3.3",
                text=text,
                embed_text=text,
                token_count=10,
                content_hash=f"hash_{chunk_id}",
                is_generic=False,
                tags=(),
            )
        ],
        np.zeros((1, DIM), dtype=np.float32),
    )


def _is_candidate(reader: IndexReader, candidates: CandidateSet, chunk_id: int) -> bool:
    """Return whether ``chunk_id`` belongs to the candidate set of ``candidates``."""
    row = (
        reader.connection()
        .execute(
            f"SELECT COUNT(*) FROM chunks WHERE chunk_id IN ({candidates.candidate_sql}) "
            "AND chunk_id = ?",
            (chunk_id,),
        )
        .fetchone()
    )
    return bool(row and row[0])


@pytest.fixture
def scoped(tmp_path: Path) -> Iterator[tuple[IndexWriter, ScopeReport, Path]]:
    """Yield ``(writer, report, db_path)`` of the scope corpus after one ``compute_scopes`` run."""
    directory = tmp_path / "index"
    writer = IndexWriter.open(
        directory, dim=DIM, provider="fake", model="fake-8", fingerprint="f" * 64, edition="2026z"
    )
    writer.insert_part(
        PartRecord(part=PART, edition="2026z", title="Invented Content Mapping", xml_id="book3")
    )
    _section(writer, "sect_ct", role="iod")
    _section(writer, "sect_palette", role="iod")
    _section(writer, "sect_unmapped", role="iod")
    _section(writer, "sect_img", parent="sect_ct", role="module")
    _section(writer, "sect_macro_a", role="macro")
    _section(writer, "sect_macro_b", role="macro")
    _section(writer, "sect_sop", role="sop_class_group")
    _section(writer, "sect_plain")
    writer.insert_iod(IodRecord(part=PART, name="CT Image", title="CT", section_id="sect_ct"))
    writer.insert_iod(
        IodRecord(part=PART, name="Color Palette", title="Color Palette", section_id="sect_palette")
    )
    writer.insert_iod(
        IodRecord(part=PART, name="Invented IOD 99", title="Unmapped", section_id="sect_unmapped")
    )
    img = writer.insert_module(PART, "sect_img", "Image Pixel Module")
    writer.insert_iod_module(
        _iod_id(writer.vectors.path.parent / DB_FILE_NAME, "CT Image"),
        img,
        IodModuleRecord(
            part=PART,
            iod_name="CT Image",
            ie="N",
            module_name="Image Pixel Module",
            usage="M",
            reference_id="",
            reference_targetdoc="",
        ),
    )
    macro_a = writer.insert_macro(PART, "sect_macro_a", "Macro A")
    macro_b = writer.insert_macro(PART, "sect_macro_b", "Macro B")
    writer.insert_include("module", img, macro_a)
    writer.insert_include("macro", macro_a, macro_b)
    writer.insert_include("macro", macro_b, macro_a)  # the include cycle
    writer.insert_sop_class(
        SopClassRecord(
            part=PART,
            section_id="sect_sop",
            uid="1.2.840.10008.5.1.4.1.1.1",
            name="Invented CT Storage",
            iod_section_id="",
        ),
        _iod_id(writer.vectors.path.parent / DB_FILE_NAME, "CT Image"),
    )
    _chunk(writer, 0, "sect_ct", ChunkKind.NARRATIVE)
    _chunk(writer, 1, "sect_palette", ChunkKind.NARRATIVE)
    _chunk(writer, 2, "sect_unmapped", ChunkKind.NARRATIVE)
    _chunk(writer, 3, "sect_img", ChunkKind.NARRATIVE)
    _chunk(writer, 4, "sect_macro_a", ChunkKind.NARRATIVE)
    _chunk(writer, 5, "sect_macro_b", ChunkKind.NARRATIVE)
    _chunk(writer, 6, "sect_sop", ChunkKind.NARRATIVE)
    _chunk(writer, 7, "sect_plain", ChunkKind.NARRATIVE)
    _chunk(writer, 8, "sect_ct", ChunkKind.REGISTRY_ENTRY)
    _chunk(writer, 9, "sect_ct", ChunkKind.UID_ENTRY)
    _chunk(writer, 10, "sect_ct", ChunkKind.CODE_GROUP)
    _chunk(writer, 11, "sect_ct", ChunkKind.CODE)
    _chunk(writer, 12, "sect_img", ChunkKind.ATTRIBUTE_ROW)
    report = compute_scopes(writer)
    yield writer, report, directory / DB_FILE_NAME
    writer.close()


def test_iod_narrative_scope(scoped: tuple[IndexWriter, ScopeReport, Path]) -> None:
    """A chunk of an IOD section is scoped to that IOD with its modality codes."""
    _writer, _report, db = scoped
    ct = _iod_id(db, "CT Image")
    assert _chunk_scope(db, 0) == (0, [ct], ["CT"])
    row = _rows(db, "SELECT mapped, is_generic FROM iods WHERE iod_id = ?", (ct,))[0]
    assert (int(row[0]), int(row[1])) == (1, 0)
    codes = [
        str(r[0]) for r in _rows(db, "SELECT modality FROM iod_modalities WHERE iod_id = ?", (ct,))
    ]
    assert codes == ["CT"]


def test_empty_mapping_iod(scoped: tuple[IndexWriter, ScopeReport, Path]) -> None:
    """A modality-agnostic (``[]``) IOD is mapped but generic; its chunk survives a modality
    filter as generic and drops under ``include_generic=False`` (§5.9)."""
    writer, _report, db = scoped
    palette = _iod_id(db, "Color Palette")
    assert _chunk_scope(db, 1) == (1, [palette], [])
    row = _rows(db, "SELECT mapped, is_generic FROM iods WHERE iod_id = ?", (palette,))[0]
    assert (int(row[0]), int(row[1])) == (1, 1)
    assert _rows(db, "SELECT * FROM iod_modalities WHERE iod_id = ?", (palette,)) == []
    writer.write_ready("f" * 64)
    reader = IndexReader.open(db.parent)
    try:
        kept = resolve_filters(reader, modality="CT")
        strict = resolve_filters(reader, modality="CT", include_generic=False)
        assert _is_candidate(reader, kept, 1)
        assert not _is_candidate(reader, strict, 1)
    finally:
        reader.close()


def test_unmapped_iod_is_generic_with_warning(
    scoped: tuple[IndexWriter, ScopeReport, Path],
) -> None:
    """An IOD missing from the mapping file goes generic and raises a build warning."""
    _writer, report, db = scoped
    unmapped = _iod_id(db, "Invented IOD 99")
    assert _chunk_scope(db, 2) == (1, [unmapped], [])
    row = _rows(db, "SELECT mapped, is_generic FROM iods WHERE iod_id = ?", (unmapped,))[0]
    assert (int(row[0]), int(row[1])) == (0, 1)
    assert report.unmapped_iods == ("Invented IOD 99",)
    warnings = json.loads(
        str(_rows(db, "SELECT warnings_json FROM parts WHERE part = ?", (PART,))[0][0])
    )
    messages = [str(warning["message"]) for warning in warnings]
    assert any("Invented IOD 99" in message for message in messages), messages
    assert any("generic" in message for message in messages), messages


def test_module_binding(scoped: tuple[IndexWriter, ScopeReport, Path]) -> None:
    """Chunks of a module section bind the IODs whose ``iod_modules`` hold the module."""
    _writer, _report, db = scoped
    ct = _iod_id(db, "CT Image")
    assert _chunk_scope(db, 3) == (0, [ct], ["CT"])
    assert _chunk_scope(db, 12) == (0, [ct], ["CT"])


def test_macro_include_chain_with_cycle(scoped: tuple[IndexWriter, ScopeReport, Path]) -> None:
    """Macro chunks scope through the includers; an include cycle terminates the walk."""
    _writer, _report, db = scoped
    ct = _iod_id(db, "CT Image")
    assert _chunk_scope(db, 4) == (0, [ct], ["CT"])
    assert _chunk_scope(db, 5) == (0, [ct], ["CT"])


def test_sop_class_group_scope(scoped: tuple[IndexWriter, ScopeReport, Path]) -> None:
    """Chunks of a SOP-class-group section scope to the IODs of its SOP classes."""
    _writer, _report, db = scoped
    ct = _iod_id(db, "CT Image")
    assert _chunk_scope(db, 6) == (0, [ct], ["CT"])


def test_generic_section(scoped: tuple[IndexWriter, ScopeReport, Path]) -> None:
    """A chunk of a section without a scoped ancestor stays generic with empty links."""
    _writer, _report, db = scoped
    assert _chunk_scope(db, 7) == (1, [], [])


@pytest.mark.parametrize("chunk_id", [8, 9, 10, 11])
def test_unscoped_kinds_are_generic(
    scoped: tuple[IndexWriter, ScopeReport, Path], chunk_id: int
) -> None:
    """Registry, UID, code-group and code chunks never take a scope, inside any section."""
    _writer, _report, db = scoped
    assert _chunk_scope(db, chunk_id) == (1, [], [])


def test_report_counts(scoped: tuple[IndexWriter, ScopeReport, Path]) -> None:
    """The report counts every chunk, the seven generic ones and the two mapped IODs."""
    _writer, report, _db = scoped
    assert report.chunks == 13
    assert report.generic_chunks == 7
    assert report.mapped_iods == 2
    assert report.unmapped_iods == ("Invented IOD 99",)


def test_compute_scopes_is_idempotent(scoped: tuple[IndexWriter, ScopeReport, Path]) -> None:
    """A second run recomputes the same report and leaves every scope table unchanged."""
    writer, report, db = scoped
    tables = ("chunk_iods", "chunk_modalities", "iod_modalities")
    before = {name: len(_rows(db, f"SELECT * FROM {name}")) for name in tables}
    again = compute_scopes(writer)
    assert again == report
    after = {name: len(_rows(db, f"SELECT * FROM {name}")) for name in tables}
    assert after == before
