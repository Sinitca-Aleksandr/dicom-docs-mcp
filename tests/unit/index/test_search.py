"""Hybrid search tests over two small synthetic indexes (plan §5.9, §5.11; iteration It12).

Corpus A holds seven chunks over five sections: two mapped IODs (``CT Image``, ``MR Image``, both
real entries of the packaged ``resources/iod_modalities.yaml``), one module binding, one CID
context group and one tagged registry chunk. Corpus B holds four unit-norm vectors and a fixed
query vector, so the reciprocal rank fusion order is hand-computable. Every name and value is
invented test data; no DICOM Standard text is copied anywhere.
"""

from __future__ import annotations

import time
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import numpy as np
import pytest

from dicom_docs_mcp.docbook.records import (
    CodeRecord,
    ContextGroupRecord,
    DataElementRecord,
    IodModuleRecord,
    IodRecord,
    PartRecord,
    SectionRecord,
)
from dicom_docs_mcp.domain.modalities import FilterError
from dicom_docs_mcp.embedding.base import EmbeddingError, l2_normalize
from dicom_docs_mcp.embedding.fake import FakeEmbedding
from dicom_docs_mcp.index.chunker import ChunkKind, ChunkRecord
from dicom_docs_mcp.index.reader import IndexReader
from dicom_docs_mcp.index.scopes import ScopeReport, compute_scopes
from dicom_docs_mcp.index.search import hybrid_search, resolve_filters
from dicom_docs_mcp.index.vectors import VectorMatrix
from dicom_docs_mcp.index.writer import IndexWriter

PART: Final = "PS3.03"
"""The single part of both synthetic corpora."""

EDITION: Final = "2026z"
"""Edition code of the synthetic corpora."""

FINGERPRINT: Final = "f" * 64
"""Embedding fingerprint written into the READY file of both corpora."""

DIM: Final = 8
"""Vector dimension of corpus A and of the latency corpus."""

TAG_INT: Final = 0x00100010
"""The invented data element tag ``(0010,0010)`` of corpus A."""

C2_TEXT: Final = "general documentation prose about the standard (0010,0010) PatientName"
"""The short tagged chunk text of corpus A."""

C3_TEXT: Final = "general prose chunk " * 40
"""The 800-character chunk text of corpus A, longer than the 500-character snippet cap."""

_RRF_TEXTS: Final = ("alpha unique marker", "beta text", "gamma text", "delta text")
"""The chunk texts of corpus B; only the first holds the token ``alpha``."""


class FixedProvider:
    """Provider answering every query with the unit vector ``[1, 0]`` of dimension 2."""

    provider_id: str = "fixed"
    model_name: str = "fixed-2"
    dim: int = 2
    max_tokens: int | None = None

    def fingerprint(self) -> str:
        """Return the fingerprint of the stub."""
        return FINGERPRINT

    def count_tokens(self, texts: Sequence[str]) -> list[int]:
        """Return one token per text."""
        return [1] * len(texts)

    def embed(self, texts: Sequence[str]) -> np.typing.NDArray[np.float32]:
        """Return the unit vector ``[1, 0]`` for every text."""
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        out[:, 0] = 1.0
        return out


class FailingProvider:
    """Provider whose ``embed`` always fails, to exercise the degraded modes."""

    provider_id: str = "failing"
    model_name: str = "failing-8"
    dim: int = DIM
    max_tokens: int | None = None

    def fingerprint(self) -> str:
        """Return the fingerprint of the stub."""
        return FINGERPRINT

    def count_tokens(self, texts: Sequence[str]) -> list[int]:
        """Return one token per text."""
        return [1] * len(texts)

    def embed(self, texts: Sequence[str]) -> np.typing.NDArray[np.float32]:
        """Raise ``EmbeddingError`` like a provider outage."""
        raise EmbeddingError("provider down", status=503)


@dataclass(frozen=True, slots=True)
class _CorpusA:
    """The built corpus A: open reader, vector matrix, provider and the scope report."""

    reader: IndexReader
    matrix: VectorMatrix
    provider: FakeEmbedding
    report: ScopeReport


def _section(writer: IndexWriter, section_id: str, *, parent: str = "", role: str = "") -> None:
    """Insert one invented section of corpus A."""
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


def _build_corpus_a(directory: Path) -> _CorpusA:
    """Build corpus A into ``directory`` and return its open reader and scope report."""
    provider = FakeEmbedding(dim=DIM, seed=1)
    writer = IndexWriter.open(
        directory,
        dim=DIM,
        provider="fake",
        model="fake-8",
        fingerprint=FINGERPRINT,
        edition=EDITION,
    )
    writer.insert_part(
        PartRecord(part=PART, edition=EDITION, title="Content Mapping Resource", xml_id="book3")
    )
    _section(writer, "sect_ct", role="iod")
    _section(writer, "sect_mr", role="iod")
    _section(writer, "sect_img", parent="sect_ct", role="module")
    _section(writer, "sect_plain")
    _section(writer, "sect_CID_7", role="context_group")
    ct = writer.insert_iod(IodRecord(part=PART, name="CT Image", title="CT", section_id="sect_ct"))
    writer.insert_iod(IodRecord(part=PART, name="MR Image", title="MR", section_id="sect_mr"))
    img = writer.insert_module(PART, "sect_img", "Image Pixel Module")
    writer.insert_iod_module(
        ct,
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
    writer.insert_data_element(
        DataElementRecord(
            tag_int=TAG_INT,
            group_n=0x0010,
            element_n=0x0010,
            tag_str="(0010,0010)",
            name="Patient's Name",
            keyword="PatientName",
            vr="PN",
            vm="1",
            registry="data",
            retired=False,
            part=PART,
            section_id="sect_plain",
            anchor_id="a",
        )
    )
    writer.insert_context_group(
        ContextGroupRecord(
            part=PART,
            cid="CID 7",
            title="Laterality",
            uid="1.2.840.10008.2.16.4",
            keyword="Laterality",
            section_id="sect_CID_7",
            description_md="Laterality codes.",
        )
    )
    writer.insert_code(
        CodeRecord(
            part=PART, cid="CID 7", code_value="L", scheme="DCM", meaning="Left", retired=False
        )
    )
    specs: tuple[tuple[str, str, tuple[int, ...]], ...] = (
        ("sect_ct", "CT image pixel data description", ()),
        ("sect_img", "CT image pixel module attributes", ()),
        ("sect_plain", C2_TEXT, (TAG_INT,)),
        ("sect_plain", C3_TEXT, ()),
        ("sect_ct", "CT content number two in the same section", ()),
        ("sect_CID_7", "CID context group description text", ()),
        ("sect_ct", "CT data once more in the iod section", ()),
    )
    chunks = [
        ChunkRecord(
            part=PART,
            section_id=section_id,
            anchor_id=f"anchor_{section_id}_{ord_}",
            kind=ChunkKind.NARRATIVE,
            ord=ord_,
            context_hdr="PS3.3",
            text=text,
            embed_text=text,
            token_count=max(1, len(text) // 3),
            content_hash=f"h{ord_}",
            is_generic=False,
            tags=tags,
        )
        for ord_, (section_id, text, tags) in enumerate(specs)
    ]
    ids = writer.insert_chunks(chunks, provider.embed([chunk.text for chunk in chunks]))
    assert ids == list(range(len(chunks))), ids
    report = compute_scopes(writer)
    writer.build_fts()
    assert not writer.integrity_check()
    writer.write_ready(FINGERPRINT)
    writer.close()
    reader = IndexReader.open(directory)
    return _CorpusA(reader=reader, matrix=reader.vector_matrix, provider=provider, report=report)


@pytest.fixture
def corpus_a(tmp_path: Path) -> Iterator[_CorpusA]:
    """Yield corpus A built in ``tmp_path``; its reader is closed afterwards."""
    corpus = _build_corpus_a(tmp_path / "index")
    try:
        yield corpus
    finally:
        corpus.reader.close()


def _build_corpus_b(directory: Path) -> tuple[IndexReader, VectorMatrix]:
    """Build corpus B: four chunks with unit-norm vectors against the fixed query ``[1, 0]``."""
    writer = IndexWriter.open(
        directory,
        dim=2,
        provider="fixed",
        model="fixed-2",
        fingerprint=FINGERPRINT,
        edition=EDITION,
    )
    writer.insert_part(
        PartRecord(part=PART, edition=EDITION, title="Content Mapping Resource", xml_id="book3")
    )
    vectors = np.array([[1.0, 0.0], [0.6, 0.8], [0.8, 0.6], [0.0, 1.0]], dtype=np.float32)
    chunks = [
        ChunkRecord(
            part=PART,
            section_id=f"sect_r{ord_}",
            anchor_id=f"rrf_{ord_}",
            kind=ChunkKind.NARRATIVE,
            ord=ord_,
            context_hdr="PS3.3",
            text=text,
            embed_text=text,
            token_count=3,
            content_hash=f"h{ord_}",
            is_generic=False,
            tags=(),
        )
        for ord_, text in enumerate(_RRF_TEXTS)
    ]
    writer.insert_chunks(chunks, vectors)
    writer.build_fts()
    writer.write_ready(FINGERPRINT)
    writer.close()
    reader = IndexReader.open(directory)
    return reader, reader.vector_matrix


@pytest.fixture
def corpus_b(tmp_path: Path) -> Iterator[tuple[IndexReader, VectorMatrix]]:
    """Yield corpus B built in ``tmp_path``; its reader is closed afterwards."""
    reader, matrix = _build_corpus_b(tmp_path / "index")
    try:
        yield reader, matrix
    finally:
        reader.close()


def test_corpus_a_report(corpus_a: _CorpusA) -> None:
    """The scope report of corpus A: seven chunks, three generic, two mapped IODs."""
    assert corpus_a.report.chunks == 7
    assert corpus_a.report.generic_chunks == 3
    assert corpus_a.report.mapped_iods == 2
    assert corpus_a.report.unmapped_iods == ()


def test_resolve_filters_unfiltered(corpus_a: _CorpusA) -> None:
    """With no filter the whole index is the candidate set and no SQL is built."""
    candidates = resolve_filters(corpus_a.reader)
    assert candidates.candidate_sql is None
    assert candidates.count == 7
    assert candidates.filters.part is None
    assert candidates.filters.modality is None
    assert candidates.filters.iod is None
    assert candidates.filters.include_generic is True


def test_resolve_filters_part(corpus_a: _CorpusA) -> None:
    """A part filter keeps the chunks of that part and normalises the part id."""
    assert resolve_filters(corpus_a.reader, part="PS3.03").count == 7
    normalized = resolve_filters(corpus_a.reader, part="ps3.3")
    assert normalized.filters.part == "PS3.03"
    assert normalized.count == 7


def test_resolve_filters_part_not_indexed(corpus_a: _CorpusA) -> None:
    """A valid part that the index does not hold raises and lists the indexed parts."""
    with pytest.raises(FilterError) as excinfo:
        resolve_filters(corpus_a.reader, part="PS3.06")
    assert excinfo.value.candidates == ("PS3.03",)


def test_resolve_filters_part_invalid(corpus_a: _CorpusA) -> None:
    """A string that is no part of the Standard raises and lists the indexed parts."""
    with pytest.raises(FilterError) as excinfo:
        resolve_filters(corpus_a.reader, part="xx9!")
    assert excinfo.value.candidates == ("PS3.03",)


def test_resolve_filters_modality_ct(corpus_a: _CorpusA) -> None:
    """The modality filter normalises the code and keeps the generic chunks by default."""
    candidates = resolve_filters(corpus_a.reader, modality="ct")
    assert candidates.filters.modality == "CT"
    assert candidates.count == 7
    assert candidates.candidate_sql is not None
    assert "UNION" in candidates.candidate_sql


def test_resolve_filters_modality_strict(corpus_a: _CorpusA) -> None:
    """``include_generic=False`` keeps only the chunks that satisfy the modality filter."""
    assert resolve_filters(corpus_a.reader, modality="CT", include_generic=False).count == 4
    assert resolve_filters(corpus_a.reader, modality="MR", include_generic=False).count == 0


def test_resolve_filters_modality_mr_keeps_generic(corpus_a: _CorpusA) -> None:
    """A modality no chunk carries still keeps the generic chunks."""
    candidates = resolve_filters(corpus_a.reader, modality="MR")
    assert candidates.filters.modality == "MR"
    assert candidates.count == 3


def test_resolve_filters_modality_unknown_lists_closest(corpus_a: _CorpusA) -> None:
    """An unknown modality raises ``FilterError`` listing the closest known codes."""
    with pytest.raises(FilterError) as excinfo:
        resolve_filters(corpus_a.reader, modality="MRI")
    assert "MR" in excinfo.value.candidates


def test_resolve_filters_modality_no_closest(corpus_a: _CorpusA) -> None:
    """A modality nothing is close to raises with empty candidates."""
    with pytest.raises(FilterError) as excinfo:
        resolve_filters(corpus_a.reader, modality="ZZZ")
    assert excinfo.value.candidates == ()
    assert "no known modality code is close" in str(excinfo.value)


def test_resolve_filters_modality_empty(corpus_a: _CorpusA) -> None:
    """A blank modality filter raises ``FilterError`` like the blank iod path."""
    with pytest.raises(FilterError, match="must not be empty"):
        resolve_filters(corpus_a.reader, modality="   ")


def test_resolve_filters_iod(corpus_a: _CorpusA) -> None:
    """The IOD filter resolves case-insensitively and keeps the generic chunks by default."""
    candidates = resolve_filters(corpus_a.reader, iod="ct image")
    assert candidates.filters.iod == "CT Image"
    assert candidates.count == 7
    assert resolve_filters(corpus_a.reader, iod="ct image", include_generic=False).count == 4


def test_resolve_filters_iod_mr(corpus_a: _CorpusA) -> None:
    """An IOD no chunk is bound to still keeps the generic chunks."""
    assert resolve_filters(corpus_a.reader, iod="MR Image").count == 3
    assert resolve_filters(corpus_a.reader, iod="MR Image", include_generic=False).count == 0


def test_resolve_filters_iod_ambiguous_lists_candidates(corpus_a: _CorpusA) -> None:
    """A substring matching several IODs raises and lists every competing name."""
    with pytest.raises(FilterError) as excinfo:
        resolve_filters(corpus_a.reader, iod="image")
    assert set(excinfo.value.candidates) == {"CT Image", "MR Image"}


def test_resolve_filters_iod_unknown(corpus_a: _CorpusA) -> None:
    """An IOD name no IOD contains raises."""
    with pytest.raises(FilterError, match="unknown iod"):
        resolve_filters(corpus_a.reader, iod="zzz")


def test_resolve_filters_iod_empty(corpus_a: _CorpusA) -> None:
    """A blank IOD filter raises."""
    with pytest.raises(FilterError, match="must not be empty"):
        resolve_filters(corpus_a.reader, iod="   ")


def test_resolve_filters_combined(corpus_a: _CorpusA) -> None:
    """Part, modality and IOD filters combine with AND; the strict mode drops the generics."""
    candidates = resolve_filters(corpus_a.reader, part="PS3.03", modality="CT", iod="CT Image")
    assert candidates.filters.part == "PS3.03"
    assert candidates.filters.modality == "CT"
    assert candidates.filters.iod == "CT Image"
    assert candidates.count == 7
    strict = resolve_filters(
        corpus_a.reader, part="PS3.03", modality="CT", iod="CT Image", include_generic=False
    )
    assert strict.count == 4


def test_hybrid_ranking_and_per_section_cap(corpus_a: _CorpusA) -> None:
    """The fused hits are ranked, scored down from 1.0 and capped at two per section."""
    candidates = resolve_filters(corpus_a.reader, modality="CT")
    result = hybrid_search(
        corpus_a.reader, corpus_a.matrix, corpus_a.provider, "CT image", candidates, 8
    )
    assert result.degraded is None
    assert result.candidate_count == 7
    assert result.filters.modality == "CT"
    hits = result.hits
    assert len(hits) == 6
    assert [hit.rank for hit in hits] == list(range(1, 7))
    scores = [hit.score for hit in hits]
    assert scores == sorted(scores, reverse=True)
    assert 0.0 < scores[0] <= 1.0
    per_section: dict[str, int] = {}
    for hit in hits:
        per_section[hit.section_id] = per_section.get(hit.section_id, 0) + 1
        assert len(hit.snippet) <= 500
    assert all(count <= 2 for count in per_section.values())


def test_hybrid_max_per_section_larger(corpus_a: _CorpusA) -> None:
    """Raising ``max_per_section`` lets every candidate chunk through."""
    candidates = resolve_filters(corpus_a.reader, modality="CT")
    result = hybrid_search(
        corpus_a.reader,
        corpus_a.matrix,
        corpus_a.provider,
        "CT image",
        candidates,
        8,
        max_per_section=3,
    )
    assert len(result.hits) == 7


def test_hybrid_snippet_cap(corpus_a: _CorpusA) -> None:
    """Short texts stay whole; a text over the cap is cut to exactly 500 characters."""
    candidates = resolve_filters(corpus_a.reader)
    result = hybrid_search(
        corpus_a.reader, corpus_a.matrix, corpus_a.provider, "general prose", candidates, 8
    )
    by_anchor = {hit.anchor_id: hit for hit in result.hits}
    assert by_anchor["anchor_sect_plain_2"].snippet == C2_TEXT
    long_snippet = by_anchor["anchor_sect_plain_3"].snippet
    assert long_snippet == C3_TEXT[:500]
    assert len(long_snippet) == 500


def test_hybrid_tag_match_in_query(corpus_a: _CorpusA) -> None:
    """A tag inside the query returns the registry entry and tags the matching chunk."""
    candidates = resolve_filters(corpus_a.reader)
    result = hybrid_search(
        corpus_a.reader,
        corpus_a.matrix,
        corpus_a.provider,
        "where is (0010,0010) defined?",
        candidates,
        5,
    )
    assert result.tag_match is not None
    assert result.tag_match.tag_str == "(0010,0010)"
    assert result.tag_match.name == "Patient's Name"
    assert result.tag_match.keyword == "PatientName"
    assert result.tag_match.vr == "PN"
    by_anchor = {hit.anchor_id: hit for hit in result.hits}
    assert by_anchor["anchor_sect_plain_2"].tags == ["(0010,0010)"]


def test_hybrid_tag_match_keyword(corpus_a: _CorpusA) -> None:
    """A bare keyword inside the query returns the registry entry of the element."""
    candidates = resolve_filters(corpus_a.reader)
    result = hybrid_search(
        corpus_a.reader, corpus_a.matrix, corpus_a.provider, "PatientName", candidates, 5
    )
    assert result.tag_match is not None
    assert result.tag_match.tag_str == "(0010,0010)"
    assert result.tag_match.keyword == "PatientName"


def test_hybrid_code_matches(corpus_a: _CorpusA) -> None:
    """A query matching a code meaning returns the PS3.16 match with an empty url."""
    candidates = resolve_filters(corpus_a.reader)
    result = hybrid_search(
        corpus_a.reader, corpus_a.matrix, corpus_a.provider, "Left", candidates, 5
    )
    assert result.codes
    assert result.codes[0].cid == "CID 7"
    assert result.codes[0].title == "Laterality"
    assert result.codes[0].code_value == "L"
    assert result.codes[0].scheme == "DCM"
    assert result.codes[0].meaning == "Left"
    assert result.codes[0].url == ""


def test_hybrid_code_match_url(corpus_a: _CorpusA) -> None:
    """``html_base_url`` builds the deep link of the code matches."""
    candidates = resolve_filters(corpus_a.reader)
    result = hybrid_search(
        corpus_a.reader,
        corpus_a.matrix,
        corpus_a.provider,
        "Left",
        candidates,
        5,
        html_base_url="https://dicom.invalid/base",
    )
    assert result.codes
    assert result.codes[0].url.startswith("https://dicom.invalid/base")


def test_hybrid_extra_context(corpus_a: _CorpusA) -> None:
    """The hits carry the module, IOD and CID context of their section."""
    candidates = resolve_filters(corpus_a.reader)
    result = hybrid_search(
        corpus_a.reader, corpus_a.matrix, corpus_a.provider, "CT image", candidates, 8
    )
    by_anchor = {hit.anchor_id: hit for hit in result.hits}
    module_hit = by_anchor["anchor_sect_img_1"]
    assert module_hit.extra is not None
    assert module_hit.extra.module == "Image Pixel Module"
    assert module_hit.extra.iods == ["CT Image"]
    assert module_hit.extra.cid is None
    cid_hit = by_anchor["anchor_sect_CID_7_5"]
    assert cid_hit.extra is not None
    assert cid_hit.extra.cid == "CID 7"
    assert cid_hit.extra.iods == []
    assert cid_hit.extra.module is None
    ct_hit = next(hit for hit in result.hits if hit.section_id == "sect_ct")
    assert ct_hit.extra is not None
    assert ct_hit.extra.iods == ["CT Image"]
    assert ct_hit.extra.module is None
    assert ct_hit.extra.cid is None


def test_hybrid_limit_clamped(corpus_a: _CorpusA) -> None:
    """The limit is clamped to 1..25; the per-section cap still bounds the hits."""
    candidates = resolve_filters(corpus_a.reader)
    smallest = hybrid_search(
        corpus_a.reader, corpus_a.matrix, corpus_a.provider, "CT image", candidates, 0
    )
    assert len(smallest.hits) == 1
    largest = hybrid_search(
        corpus_a.reader, corpus_a.matrix, corpus_a.provider, "CT image", candidates, 100
    )
    assert len(largest.hits) == 6


def test_hybrid_empty_query_raises(corpus_a: _CorpusA) -> None:
    """A blank query raises ``ValueError`` before any retrieval runs."""
    candidates = resolve_filters(corpus_a.reader)
    with pytest.raises(ValueError, match="must not be empty"):
        hybrid_search(corpus_a.reader, corpus_a.matrix, corpus_a.provider, "   ", candidates, 5)


def test_hybrid_degraded_provider_fails(corpus_a: _CorpusA) -> None:
    """A failing provider degrades the search to the keyword leg alone."""
    candidates = resolve_filters(corpus_a.reader, modality="CT")
    result = hybrid_search(
        corpus_a.reader, corpus_a.matrix, FailingProvider(), "CT image", candidates, 5
    )
    assert result.degraded == "vector_unavailable"
    assert result.hits
    assert all("vector" not in hit.sources for hit in result.hits)
    assert all(hit.similarity is None for hit in result.hits)


def test_hybrid_degraded_dim_mismatch(corpus_a: _CorpusA) -> None:
    """A provider whose dimension differs from the matrix degrades to the keyword leg alone.

    This is the model-change window of plan §5.12 (It15): the config fingerprint changed, a
    rebuild is pending, but the old index is still queryable with FTS only.
    """
    candidates = resolve_filters(corpus_a.reader, modality="CT")
    result = hybrid_search(
        corpus_a.reader, corpus_a.matrix, FixedProvider(), "CT image", candidates, 5
    )
    assert result.degraded == "vector_unavailable"
    assert result.hits
    assert all("vector" not in hit.sources for hit in result.hits)
    assert all(hit.similarity is None for hit in result.hits)


def test_hybrid_degraded_fingerprint_mismatch(corpus_a: _CorpusA) -> None:
    """A provider whose fingerprint differs from the index's degrades to the keyword leg alone.

    The same-dimension model-change window of It15 (reviewer finding #4): the dim guard cannot
    see a model swap with equal dimension, the stored ``embedding_fingerprint`` does.
    """
    candidates = resolve_filters(corpus_a.reader)
    result = hybrid_search(
        corpus_a.reader,
        corpus_a.matrix,
        corpus_a.provider,
        "CT image",
        candidates,
        5,
        index_fingerprint="e" * 64,
    )
    assert result.degraded == "vector_unavailable"
    assert result.hits
    assert all("vector" not in hit.sources for hit in result.hits)
    assert all(hit.similarity is None for hit in result.hits)


def test_hybrid_matching_fingerprint_keeps_the_vector_leg(corpus_a: _CorpusA) -> None:
    """The fingerprint the active provider reports keeps the vector leg (§5.12; It15)."""
    candidates = resolve_filters(corpus_a.reader)
    result = hybrid_search(
        corpus_a.reader,
        corpus_a.matrix,
        corpus_a.provider,
        "CT image",
        candidates,
        5,
        index_fingerprint=corpus_a.provider.fingerprint(),
    )
    assert result.degraded is None
    assert any("vector" in hit.sources for hit in result.hits)
    assert any(hit.similarity is not None for hit in result.hits)


def test_hybrid_degraded_no_vectors(corpus_a: _CorpusA, tmp_path: Path) -> None:
    """An empty vector matrix degrades the search to the keyword leg alone."""
    empty = tmp_path / "empty.f32"
    empty.write_bytes(b"")
    matrix = VectorMatrix.open(empty, 0, DIM)
    try:
        candidates = resolve_filters(corpus_a.reader, modality="CT")
        result = hybrid_search(
            corpus_a.reader, matrix, corpus_a.provider, "CT image", candidates, 5
        )
    finally:
        matrix.close()
    assert result.degraded == "no_vectors"
    assert result.hits
    assert all("vector" not in hit.sources for hit in result.hits)


def test_hybrid_urls_with_base(corpus_a: _CorpusA) -> None:
    """``html_base_url`` builds the deep link of every hit."""
    candidates = resolve_filters(corpus_a.reader)
    result = hybrid_search(
        corpus_a.reader,
        corpus_a.matrix,
        corpus_a.provider,
        "CT image",
        candidates,
        8,
        html_base_url="https://dicom.invalid/base",
    )
    assert result.hits
    assert all(hit.url.startswith("https://dicom.invalid/base") for hit in result.hits)


def test_rrf_hand_computed_order(corpus_b: tuple[IndexReader, VectorMatrix]) -> None:
    """The fusion order follows the hand-computed RRF scores of the four unit vectors.

    The vector leg ranks ``rrf_0`` (similarity 1.0), ``rrf_2`` (0.8), ``rrf_1`` (0.6) and
    ``rrf_3`` (0.0); the keyword leg ``alpha`` matches only ``rrf_0``. With ``k = 60`` the
    raw scores are ``2/61``, ``1/62``, ``1/63`` and ``1/64``; normalised to the best they are
    ``1.0``, ``61/124``, ``61/126`` and ``61/128``.
    """
    reader, matrix = corpus_b
    candidates = resolve_filters(reader)
    assert candidates.count == 4
    result = hybrid_search(reader, matrix, FixedProvider(), "alpha", candidates, 8)
    assert result.degraded is None
    assert result.candidate_count == 4
    hits = result.hits
    assert [hit.anchor_id for hit in hits] == ["rrf_0", "rrf_2", "rrf_1", "rrf_3"]
    assert [hit.rank for hit in hits] == [1, 2, 3, 4]
    scores = [hit.score for hit in hits]
    assert scores == pytest.approx([1.0, 61 / 124, 61 / 126, 61 / 128])
    assert hits[0].sources == ["vector", "keyword"]
    assert all(hit.sources == ["vector"] for hit in hits[1:])
    similarities = [hit.similarity for hit in hits]
    assert similarities == pytest.approx([1.0, 0.8, 0.6, 0.0], abs=1e-5)
    assert [hit.snippet for hit in hits] == [
        "alpha unique marker",
        "gamma text",
        "beta text",
        "delta text",
    ]


def test_rrf_custom_k(corpus_b: tuple[IndexReader, VectorMatrix]) -> None:
    """A custom ``rrf_k`` rescales the scores without changing the order."""
    reader, matrix = corpus_b
    candidates = resolve_filters(reader)
    result = hybrid_search(reader, matrix, FixedProvider(), "alpha", candidates, 8, rrf_k=2)
    scores = [hit.score for hit in result.hits]
    assert scores == pytest.approx([1.0, 3 / 8, 3 / 10, 1 / 4])
    assert [hit.anchor_id for hit in result.hits] == ["rrf_0", "rrf_2", "rrf_1", "rrf_3"]


def test_rrf_limit(corpus_b: tuple[IndexReader, VectorMatrix]) -> None:
    """The limit cuts the fused list to its best hits."""
    reader, matrix = corpus_b
    candidates = resolve_filters(reader)
    result = hybrid_search(reader, matrix, FixedProvider(), "alpha", candidates, 2)
    assert [hit.anchor_id for hit in result.hits] == ["rrf_0", "rrf_2"]


@pytest.mark.slow
def test_search_latency_100k(tmp_path: Path) -> None:
    """One hybrid search over 100 000 fake vectors stays below 500 ms (§5.11 acceptance)."""
    directory = tmp_path / "index"
    writer = IndexWriter.open(
        directory,
        dim=DIM,
        provider="fake",
        model="fake-8",
        fingerprint=FINGERPRINT,
        edition=EDITION,
    )
    writer.insert_part(
        PartRecord(part=PART, edition=EDITION, title="Content Mapping Resource", xml_id="book3")
    )
    total = 100_000
    chunks = [
        ChunkRecord(
            part=PART,
            section_id=f"sect_{index // 1000:03d}",
            anchor_id=f"anchor_{index}",
            kind=ChunkKind.NARRATIVE,
            ord=index,
            context_hdr="PS3.3",
            text=f"documentation prose marker {index}",
            embed_text=f"documentation prose marker {index}",
            token_count=4,
            content_hash=f"h{index}",
            is_generic=False,
            tags=(),
        )
        for index in range(total)
    ]
    rng = np.random.default_rng(7)
    vectors = l2_normalize(rng.standard_normal((total, DIM), dtype=np.float32))
    writer.insert_chunks(chunks, vectors)
    writer.build_fts()
    writer.write_ready(FINGERPRINT)
    writer.close()
    reader = IndexReader.open(directory)
    provider = FakeEmbedding(dim=DIM, seed=3)
    try:
        candidates = resolve_filters(reader)
        assert candidates.count == total
        matrix = reader.vector_matrix
        hybrid_search(reader, matrix, provider, "documentation prose", candidates, 8)
        for _ in range(3):
            started = time.perf_counter()
            result = hybrid_search(reader, matrix, provider, "documentation prose", candidates, 8)
            elapsed = time.perf_counter() - started
            assert elapsed < 0.5, f"the search took {elapsed:.3f} s"
            assert len(result.hits) == 8
            assert result.degraded is None
    finally:
        reader.close()
