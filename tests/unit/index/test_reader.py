"""Unit tests of the It9 :class:`IndexReader` (plan §5.2-§5.5): READY and schema validation,
the round trip of every record type, thread-local read-only connections and FTS delegation.
Every text below is invented; the tag numbers, keywords and labels are the plan's own examples."""

from __future__ import annotations

import json
import sqlite3
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Final

import numpy as np
import pytest

from dicom_docs_mcp.docbook.records import (
    AnchorRecord,
    CodeRecord,
    ContextGroupRecord,
    DataElementRecord,
    IodModuleRecord,
    IodRecord,
    PartRecord,
    PlaceholderElementRecord,
    SectionRecord,
    SopClassRecord,
    TableRecord,
    UidRecord,
    UsageRecord,
    WarningRecord,
)
from dicom_docs_mcp.index.chunker import ChunkPolicy, ChunkRecord, build_chunks
from dicom_docs_mcp.index.errors import IndexCorruptError, IndexNotReadyError, IndexVersionError
from dicom_docs_mcp.index.reader import (
    ChunkRow,
    IndexReader,
    ModuleRow,
    PartRow,
    SopClassRow,
    UidRow,
)
from dicom_docs_mcp.index.vectors import VECTOR_FILE_NAME
from dicom_docs_mcp.index.writer import IndexWriter

DIM: Final = 8
PART: Final = "PS3.06"
SOP_UID: Final = "1.2.840.10008.5.1.4.1.1.2"
VERIFICATION_UID: Final = "1.2.840.10008.1.1"
PATIENT_TAG: Final = 0x00100010


class _WordCounter:
    """Token counter that counts whitespace-separated words; deterministic for tests."""

    def count_tokens(self, texts: Sequence[str]) -> list[int]:
        """Return one word count per text."""
        return [len(text.split()) for text in texts]


COUNTER = _WordCounter()
POLICY = ChunkPolicy(max_tokens=60, overlap_pct=0.0)


def _part() -> PartRecord:
    """Return the invented part header."""
    return PartRecord(part=PART, edition="2026e", title="Data Dictionary", xml_id="dicom-part06")


def _anchors() -> tuple[AnchorRecord, AnchorRecord]:
    """Return the invented anchors of the part."""
    return (
        AnchorRecord(
            part=PART,
            xml_id="sect_demo",
            kind="section",
            label="9.1",
            title="Demo Section",
            section_id="sect_demo",
        ),
        AnchorRecord(
            part=PART,
            xml_id="tbl_demo",
            kind="table",
            label="",
            title="Demo Table",
            section_id="sect_demo",
        ),
    )


def _sections() -> tuple[SectionRecord, SectionRecord]:
    """Return the two invented sections."""
    return (
        SectionRecord(
            part=PART,
            section_id="sect_demo",
            kind="section",
            label="9.1",
            title="Demo Section",
            breadcrumb=f"{PART} › 9.1 › Demo Section",
            parent_id="",
            depth=1,
            ord=0,
            text_md="The patient name is the primary identifier. See (0010,0010).",
            embed_prose=True,
            role="",
        ),
        SectionRecord(
            part=PART,
            section_id="sect_child",
            kind="section",
            label="9.1.1",
            title="Demo Child",
            breadcrumb=f"{PART} › 9.1 › 9.1.1 › Demo Child",
            parent_id="sect_demo",
            depth=2,
            ord=1,
            text_md="",
            embed_prose=True,
            role="",
        ),
    )


def _table() -> TableRecord:
    """Return the invented generic table."""
    return TableRecord(
        part=PART,
        table_id="tbl_demo",
        section_id="sect_demo",
        label="",
        caption="Demo Table",
        role="generic",
        header=("Tag", "Name"),
        rows=(("(0010,0010)", "PatientName"),),
        markdown="| Tag | Name |\n| --- | --- |\n| (0010,0010) | PatientName |",
    )


def _usage() -> UsageRecord:
    """Return the invented attribute-table row."""
    return UsageRecord(
        part=PART,
        section_id="sect_demo",
        anchor_id="tbl_demo",
        table_id="tbl_demo",
        row_ord=0,
        owner_kind="module",
        owner_name="Demo Module",
        tag_int=PATIENT_TAG,
        name="PatientName",
        type_code="1",
        description_md="The patient's name",
    )


def _data_element() -> DataElementRecord:
    """Return the invented registry row."""
    return DataElementRecord(
        tag_int=PATIENT_TAG,
        group_n=0x0010,
        element_n=0x0010,
        tag_str="(0010,0010)",
        name="PatientName",
        keyword="PatientName",
        vr="PN",
        vm="1",
        registry="data",
        retired=False,
        part=PART,
        section_id="sect_demo",
        anchor_id="tbl_demo",
    )


def _placeholder() -> PlaceholderElementRecord:
    """Return the invented placeholder registry row."""
    return PlaceholderElementRecord(
        part=PART,
        section_id="sect_demo",
        anchor_id="tbl_demo",
        tag_str="(50xx,xxxx)",
        name="Demo Placeholder Element",
        keyword="DemoPlaceholder",
        vr="UC",
        vm="1",
        registry="data",
    )


def _iod() -> IodRecord:
    """Return the invented IOD."""
    return IodRecord(part=PART, name="CT Image", title="CT Image IOD", section_id="sect_iod")


def _iod_module() -> IodModuleRecord:
    """Return the invented IOD module row."""
    return IodModuleRecord(
        part=PART,
        iod_name="CT Image",
        ie="Patient Module",
        module_name="Patient Module",
        usage="M",
        reference_id="sect_pt",
        reference_targetdoc="",
    )


def _sop_class() -> SopClassRecord:
    """Return the invented SOP class row."""
    return SopClassRecord(
        part=PART,
        section_id="sect_sop",
        uid=SOP_UID,
        name="CT Image Storage",
        iod_section_id="sect_ct",
    )


def _uid() -> UidRecord:
    """Return the invented UID row."""
    return UidRecord(
        part=PART,
        section_id="sect_demo",
        table_id="tbl_uid",
        anchor_id="sect_demo",
        uid=VERIFICATION_UID,
        name="Verification SOP Class UID",
        uid_type="SOP Class",
    )


def _context_group() -> ContextGroupRecord:
    """Return the invented context group."""
    return ContextGroupRecord(
        part=PART,
        cid="CID 1",
        title="Demo Code Set",
        uid="1.2.840.10008.2.6.1",
        keyword="DemoCodeSet",
        section_id="sect_cid",
        description_md="Demo description of the code set",
    )


def _code() -> CodeRecord:
    """Return the invented code row."""
    return CodeRecord(
        part=PART,
        cid="CID 1",
        code_value="110128",
        scheme="DCM",
        meaning="DEMO CODE MEANING",
        retired=False,
    )


def _warning() -> WarningRecord:
    """Return the invented extraction warning."""
    return WarningRecord(
        part=PART, section_id="sect_demo", message="demo warning: unknown element skipped"
    )


def _chunks() -> list[ChunkRecord]:
    """Return the chunks of the demo section: one narrative and one attribute row."""
    return build_chunks(_sections()[0], [_usage()], POLICY, COUNTER)


def _vectors(count: int) -> np.typing.NDArray[np.float32]:
    """Return ``count`` deterministic L2-normalized float32 rows."""
    rng = np.random.default_rng(42)
    vectors = rng.standard_normal((count, DIM), dtype=np.float32)
    return (vectors / np.linalg.norm(vectors, axis=1, keepdims=True)).astype(np.float32)


def _build_index(tmp_path: Path) -> Path:
    """Build the whole invented corpus and return the finished index directory."""
    staging = tmp_path / "staging"
    chunks = _chunks()
    with IndexWriter.open(
        staging, DIM, provider="fake", model="fake-8", fingerprint="fp-test"
    ) as writer:
        writer.insert_part(_part())
        writer.insert_anchors(_anchors())
        for section in _sections():
            writer.insert_section(section)
        writer.insert_table(_table())
        iod_id = writer.insert_iod(_iod())
        module_id = writer.insert_module(PART, "sect_mod", "Patient Module")
        macro_id = writer.insert_macro(PART, "sect_mac", "Demo Macro")
        macro_two_id = writer.insert_macro(PART, "sect_mac2", "Demo Macro Two")
        chunk_ids = writer.insert_chunks(chunks, _vectors(len(chunks)))
        writer.insert_chunk_tags(chunk_ids[0], [PATIENT_TAG])
        writer.insert_chunk_iods(chunk_ids[1], [iod_id])
        writer.insert_chunk_modalities(chunk_ids[0], ["CT", "MR"])
        writer.insert_data_element(_data_element())
        writer.insert_placeholder(_placeholder())
        writer.insert_usage(_usage())
        writer.insert_iod_module(iod_id, module_id, _iod_module())
        writer.insert_iod_modalities(iod_id, ["CT"])
        writer.insert_include("macro", macro_id, macro_two_id)
        writer.insert_sop_class(_sop_class())
        writer.insert_uid(_uid())
        writer.insert_context_group(_context_group())
        writer.insert_code(_code())
        writer.insert_warning(_warning())
        writer.build_fts()
        assert writer.integrity_check() == []
        writer.write_ready("fp-test")
    index_dir = tmp_path / "index"
    staging.rename(index_dir)
    return index_dir


def _same_chunk(row: ChunkRow, chunk: ChunkRecord, chunk_id: int) -> bool:
    """Return True when ``row`` mirrors ``chunk`` with the assigned ``chunk_id``."""
    return (
        row.chunk_id == chunk_id
        and row.part == chunk.part
        and row.section_id == chunk.section_id
        and row.anchor_id == chunk.anchor_id
        and row.kind == str(chunk.kind)
        and row.ord == chunk.ord
        and row.context_hdr == chunk.context_hdr
        and row.text == chunk.text
        and row.embed_text == chunk.embed_text
        and row.tags == tuple(f"t{tag:08x}" for tag in chunk.tags)
        and row.token_count == chunk.token_count
        and row.content_hash == chunk.content_hash
        and row.is_generic == chunk.is_generic
    )


def test_roundtrip_every_record(tmp_path: Path) -> None:
    """Every record type written by the writer reads back equal through the reader."""
    index_dir = _build_index(tmp_path)
    chunks = _chunks()
    reader = IndexReader.open(index_dir)
    try:
        meta = reader.meta()
        assert meta["schema_version"] == "1"
        assert meta["extractor_version"] == "1"
        assert meta["embedding_provider"] == "fake"
        assert meta["complete"] == "1"

        part_row = reader.part(PART)
        assert part_row is not None
        assert part_row.part == PART
        assert part_row.title == "Data Dictionary"
        assert part_row.number == 6
        assert part_row.xml_id == "dicom-part06"
        assert part_row.status == "extracted"
        assert [warning.message for warning in part_row.warnings] == [_warning().message]
        assert reader.part("NOPE") is None

        assert reader.anchors(PART) == list(_anchors())

        sections = _sections()
        assert reader.section(PART, "sect_demo") == sections[0]
        assert reader.section(PART, "sect_child") == sections[1]
        assert reader.sections_by_part(PART) == list(sections)
        assert reader.section(PART, "nope") is None

        assert reader.table(PART, "tbl_demo") == _table()

        assert reader.chunk_count == len(chunks)
        for expected_id, chunk in enumerate(chunks):
            row = reader.get_chunk(expected_id)
            assert row is not None
            assert _same_chunk(row, chunk, expected_id)
        by_ids = reader.chunks_by_ids([1, 0])
        assert [row.chunk_id for row in by_ids] == [0, 1]
        assert reader.get_chunk(999) is None

        assert reader.data_element(PATIENT_TAG) == _data_element()
        assert reader.data_element(0x00110011) is None

        assert reader.placeholder_by_tag("(50xx,xxxx)") == _placeholder()
        assert reader.placeholder_by_tag("(0010,0010)") is None

        assert reader.usages_by_tag(PATIENT_TAG) == [_usage()]
        assert reader.usages_by_tag(0x00110011) == []

        assert reader.iod("CT Image") == _iod()
        iod_id = reader.iod_id("CT Image")
        assert iod_id is not None
        iod_modules = reader.iod_modules(iod_id)
        assert len(iod_modules) == 1
        iod_module = _iod_module()
        assert iod_modules[0].ie == iod_module.ie
        assert iod_modules[0].usage == iod_module.usage
        assert iod_modules[0].reference_id == iod_module.reference_id
        assert reader.iod_modalities(iod_id) == ["CT"]

        module = reader.module(PART, "Patient Module")
        assert module is not None
        assert module.name == "Patient Module"
        assert module.part == PART
        assert reader.module(PART, "Nope") is None
        assert [row.name for row in reader.modules_by_part(PART)] == ["Patient Module"]
        macro = reader.macro(PART, "Demo Macro")
        macro_two = reader.macro(PART, "Demo Macro Two")
        assert macro is not None
        assert macro_two is not None
        assert reader.includes("macro", macro.module_id) == [macro_two.module_id]

        sop = reader.sop_class(SOP_UID)
        assert sop is not None
        assert sop.name == "CT Image Storage"
        assert sop.part == PART
        assert reader.sop_class("1.2.3") is None

        uid_row = reader.uid(VERIFICATION_UID)
        assert uid_row is not None
        assert uid_row.name == "Verification SOP Class UID"
        assert uid_row.uid_type == "SOP Class"
        assert reader.uids_by_prefix("1.2.840", 10)[0].uid == VERIFICATION_UID
        assert reader.uids_by_prefix("9.9", 10) == []

        assert reader.context_group("CID 1") == _context_group()

        codes = reader.code("CID 1", "110128")
        assert len(codes) == 1
        assert codes[0].meaning == _code().meaning
        assert codes[0].scheme == "DCM"
        assert codes[0].cid == "CID 1"
        assert reader.codes_by_cid("CID 1") == codes
        assert reader.code("CID 1", "999999") == []

        hits = reader.search_chunks("patient", 5)
        assert hits
        assert all(isinstance(score, float) for _, score in hits)
        assert [chunk_id for chunk_id, _ in reader.search_chunks("patient", 5)] == [
            chunk_id for chunk_id, _ in hits
        ]
        assert [tag for tag, _ in reader.search_data_elements("patientname", 5)] == [PATIENT_TAG]
        assert [uid for uid, _ in reader.search_uids("verification", 5)] == [VERIFICATION_UID]
        code_hits = reader.search_codes("demo", 5)
        assert code_hits and code_hits[0][:3] == ("CID 1", "110128", "DCM")

        matrix = reader.vector_matrix
        assert matrix.row_count == reader.chunk_count
        ids, _sims = matrix.top_k(_vectors(1)[0], 2)
        assert len(ids) == min(2, matrix.row_count)
    finally:
        reader.close()


def test_row_types_are_frozen_dataclasses(tmp_path: Path) -> None:
    """The row types are immutable value objects with stable equality."""
    index_dir = _build_index(tmp_path)
    reader = IndexReader.open(index_dir)
    try:
        uid_row = reader.uid(VERIFICATION_UID)
        assert isinstance(uid_row, UidRow)
        assert uid_row == reader.uid(VERIFICATION_UID)
        part_row = reader.part(PART)
        assert isinstance(part_row, PartRow)
        module = reader.module(PART, "Patient Module")
        assert isinstance(module, ModuleRow)
        sop = reader.sop_class(SOP_UID)
        assert isinstance(sop, SopClassRow)
    finally:
        reader.close()


def test_missing_ready_raises_not_ready(tmp_path: Path) -> None:
    """An index directory without ``READY`` is not ready."""
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(IndexNotReadyError, match="READY"):
        IndexReader.open(empty)


def test_corrupt_ready_raises(tmp_path: Path) -> None:
    """A ``READY`` file that is not valid UTF-8 JSON raises ``IndexCorruptError``."""
    index_dir = _build_index(tmp_path)
    (index_dir / "READY").write_text("not json at all", encoding="utf-8")
    with pytest.raises(IndexCorruptError, match="READY"):
        IndexReader.open(index_dir)


def test_ready_missing_keys_raises(tmp_path: Path) -> None:
    """A ``READY`` object without the four required keys raises ``IndexCorruptError``."""
    index_dir = _build_index(tmp_path)
    (index_dir / "READY").write_text(json.dumps({"chunk_count": 1}), encoding="utf-8")
    with pytest.raises(IndexCorruptError, match="missing"):
        IndexReader.open(index_dir)


def test_ready_chunk_count_mismatch_raises(tmp_path: Path) -> None:
    """A ``READY`` whose ``chunk_count`` disagrees with the database is corrupt."""
    index_dir = _build_index(tmp_path)
    ready = json.loads((index_dir / "READY").read_text(encoding="utf-8"))
    ready["chunk_count"] = int(ready["chunk_count"]) + 1
    (index_dir / "READY").write_text(json.dumps(ready), encoding="utf-8")
    with pytest.raises(IndexCorruptError, match="chunk"):
        IndexReader.open(index_dir)


def test_schema_mismatch_raises_version_error(tmp_path: Path) -> None:
    """A database built with another ``schema_version`` raises ``IndexVersionError``."""
    index_dir = _build_index(tmp_path)
    conn = sqlite3.connect(index_dir / "index.db")
    try:
        conn.execute("UPDATE meta SET value = '99' WHERE key = 'schema_version'")
        conn.commit()
    finally:
        conn.close()
    with pytest.raises(IndexVersionError, match="schema_version"):
        IndexReader.open(index_dir)


def test_missing_vectors_file_raises(tmp_path: Path) -> None:
    """A ready directory without ``vectors.f32`` raises ``IndexCorruptError``."""
    index_dir = _build_index(tmp_path)
    (index_dir / VECTOR_FILE_NAME).unlink()
    with pytest.raises(IndexCorruptError, match="vectors"):
        IndexReader.open(index_dir)


def test_truncated_vectors_raise_corrupt(tmp_path: Path) -> None:
    """A ``vectors.f32`` smaller than ``n * dim * 4`` raises ``IndexCorruptError``."""
    index_dir = _build_index(tmp_path)
    path = index_dir / VECTOR_FILE_NAME
    with open(path, "r+b") as handle:
        handle.truncate(path.stat().st_size - DIM * 4)
    with pytest.raises(IndexCorruptError, match=r"n\*dim\*4"):
        IndexReader.open(index_dir)


def test_thread_local_connections_and_consistent_results(tmp_path: Path) -> None:
    """20 threads × 200 queries each: no exception, one connection per thread, same results."""
    index_dir = _build_index(tmp_path)
    reader = IndexReader.open(index_dir)
    errors: list[Exception] = []
    connection_ids: list[int] = []
    chunk_texts: list[str] = []
    lock = threading.Lock()

    def worker() -> None:
        try:
            expected = reader.get_chunk(0)
            for _ in range(200):
                reader.get_chunk(_ % reader.chunk_count)
                reader.search_chunks("patient", 3)
                reader.section(PART, "sect_demo")
                reader.data_element(PATIENT_TAG)
                reader.uid(VERIFICATION_UID)
            with lock:
                connection_ids.append(id(reader.connection()))
                if expected is not None:
                    chunk_texts.append(expected.text)
        except Exception as exc:  # collected, asserted on the main thread
            errors.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(20)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    try:
        assert errors == []
        assert len(connection_ids) == 20
        assert len(set(connection_ids)) == 20
        assert len(set(chunk_texts)) == 1
    finally:
        reader.close()


def test_close_is_idempotent_and_blocks_further_queries(tmp_path: Path) -> None:
    """After ``close`` a second close is a no-op and queries raise ``IndexNotReadyError``."""
    index_dir = _build_index(tmp_path)
    reader = IndexReader.open(index_dir)
    reader.close()
    reader.close()
    with pytest.raises(IndexNotReadyError, match="closed"):
        reader.connection()


def test_connections_are_read_only(tmp_path: Path) -> None:
    """The reader's connections refuse writes (``mode=ro``)."""
    index_dir = _build_index(tmp_path)
    reader = IndexReader.open(index_dir)
    try:
        with pytest.raises(sqlite3.OperationalError, match="readonly"):
            reader.connection().execute("INSERT INTO meta(key, value) VALUES('x', 'y')")
    finally:
        reader.close()


def test_reader_context_manager(tmp_path: Path) -> None:
    """The reader works as a context manager and closes on exit."""
    index_dir = _build_index(tmp_path)
    with IndexReader.open(index_dir) as reader:
        assert reader.chunk_count == len(_chunks())


def _wildcard_uid(uid: str) -> UidRecord:
    """Return a UID record whose value can hold LIKE wildcard characters."""
    return UidRecord(
        part=PART,
        section_id="sect_demo",
        table_id="tbl_uid",
        anchor_id="sect_demo",
        uid=uid,
        name=f"Demo UID {uid}",
        uid_type="Demo",
    )


def test_uids_by_prefix_escapes_like_wildcards(tmp_path: Path) -> None:
    """``%``, ``_`` and ``\\`` in the prefix match literally, not as LIKE wildcards."""
    staging = tmp_path / "staging"
    with IndexWriter.open(staging, DIM) as writer:
        for uid in ("1.2.3", "1.2.34", "1.2.%", "1.2_x", "a\\b"):
            writer.insert_uid(_wildcard_uid(uid))
        writer.build_fts()
        writer.write_ready("fp-esc")
    index_dir = tmp_path / "index"
    staging.rename(index_dir)
    reader = IndexReader.open(index_dir)
    try:
        assert [row.uid for row in reader.uids_by_prefix("1.2.3", 10)] == ["1.2.3", "1.2.34"]
        assert [row.uid for row in reader.uids_by_prefix("1.2.%", 10)] == ["1.2.%"]
        assert [row.uid for row in reader.uids_by_prefix("1.2_", 10)] == ["1.2_x"]
        assert [row.uid for row in reader.uids_by_prefix("a\\", 10)] == ["a\\b"]
        assert reader.uids_by_prefix("%", 10) == []
    finally:
        reader.close()


def test_part_corrupt_warnings_json_raises(tmp_path: Path) -> None:
    """A ``parts.warnings_json`` that is not JSON raises ``IndexCorruptError``."""
    index_dir = _build_index(tmp_path)
    conn = sqlite3.connect(index_dir / "index.db")
    try:
        conn.execute("UPDATE parts SET warnings_json = 'not json' WHERE part = ?", (PART,))
        conn.commit()
    finally:
        conn.close()
    reader = IndexReader.open(index_dir)
    try:
        with pytest.raises(IndexCorruptError, match="warnings_json"):
            reader.part(PART)
    finally:
        reader.close()


def test_part_warnings_json_not_a_list_raises(tmp_path: Path) -> None:
    """A ``parts.warnings_json`` that is valid JSON but not a list raises ``IndexCorruptError``."""
    index_dir = _build_index(tmp_path)
    conn = sqlite3.connect(index_dir / "index.db")
    try:
        conn.execute("UPDATE parts SET warnings_json = '{\"a\": 1}' WHERE part = ?", (PART,))
        conn.commit()
    finally:
        conn.close()
    reader = IndexReader.open(index_dir)
    try:
        with pytest.raises(IndexCorruptError, match="warnings_json"):
            reader.part(PART)
    finally:
        reader.close()


def test_table_corrupt_header_json_raises(tmp_path: Path) -> None:
    """A ``tables.header_json`` that is not JSON raises ``IndexCorruptError``."""
    index_dir = _build_index(tmp_path)
    conn = sqlite3.connect(index_dir / "index.db")
    try:
        conn.execute("UPDATE tables SET header_json = '[broken' WHERE part = ?", (PART,))
        conn.commit()
    finally:
        conn.close()
    reader = IndexReader.open(index_dir)
    try:
        with pytest.raises(IndexCorruptError, match="header_json"):
            reader.table(PART, "tbl_demo")
    finally:
        reader.close()


def test_table_corrupt_rows_json_raises(tmp_path: Path) -> None:
    """A ``tables.rows_json`` that is not JSON raises ``IndexCorruptError``."""
    index_dir = _build_index(tmp_path)
    conn = sqlite3.connect(index_dir / "index.db")
    try:
        conn.execute("UPDATE tables SET rows_json = '[1, 2' WHERE part = ?", (PART,))
        conn.commit()
    finally:
        conn.close()
    reader = IndexReader.open(index_dir)
    try:
        with pytest.raises(IndexCorruptError, match="rows_json"):
            reader.table(PART, "tbl_demo")
    finally:
        reader.close()
