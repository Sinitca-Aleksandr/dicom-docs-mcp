"""Unit tests of the It11 build pipeline (plan §5.3).

Everything runs offline: the synthetic corpus of :mod:`conftest` stands in for the source, the
discover and download hooks copy it into ``<xml_dir>``, and the fake provider embeds with
``FakeEmbedding``. The resume tests inject failures at the download, extract, embed and finalize
stages and check with call counters that a re-run skips the completed units.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Final

import numpy as np
import pytest

from dicom_docs_mcp.config import LoadedConfig
from dicom_docs_mcp.docbook.extract import extract_part
from dicom_docs_mcp.docbook.records import Record
from dicom_docs_mcp.embedding.fake import FakeEmbedding
from dicom_docs_mcp.index.errors import IndexNotReadyError
from dicom_docs_mcp.index.pipeline import (
    EMBED_BATCH_SIZE,
    BuildError,
    BuildPipeline,
    IndexSpec,
)
from dicom_docs_mcp.index.reader import IndexReader
from dicom_docs_mcp.index.schema import DB_FILE_NAME
from dicom_docs_mcp.index.validate import validate_index
from dicom_docs_mcp.index.vectors import VECTOR_FILE_NAME
from dicom_docs_mcp.source.discovery import EditionInfo
from dicom_docs_mcp.source.downloader import sha256_of

DIM: Final = 8
"""Dimension of the fake provider vectors."""


def _lenient_validate(directory: Path) -> list[str]:
    """Return a validate hook that always passes (the small corpora are below §5.3 sizes)."""
    return []


def _extract_hook(corpus: Any, counters: dict[str, int], fail_parts: set[str] | None = None):
    """Return an extract hook that counts its calls and raises for the parts in ``fail_parts``."""

    def hook(part: str, edition_dir: Path) -> list[Record]:
        counters["extract"] = counters.get("extract", 0) + 1
        if fail_parts is not None and part in fail_parts:
            raise RuntimeError("the extractor exploded")
        return list(
            extract_part(
                Path(edition_dir) / corpus.rel_path(part),
                part,
                html_base_url="https://html.invalid",
            )
        )

    return hook


class FlakyEmbedding:
    """A :class:`FakeEmbedding` wrapper that raises on the ``fail_on_call``-th embed call or the
    ``fail_on_count``-th ``count_tokens`` call."""

    provider_id: str = "fake"
    model_name: str = "flaky"
    max_tokens: int | None = None

    def __init__(
        self, dim: int = DIM, fail_on_call: int = 2, fail_on_count: int | None = None
    ) -> None:
        """Wrap a fake provider of ``dim``; the ``fail_on_call``-th embed call and the
        ``fail_on_count``-th ``count_tokens`` call raise ``RuntimeError``."""
        self._inner = FakeEmbedding(dim=dim)
        self._fail_on_call = fail_on_call
        self._fail_on_count = fail_on_count
        self.calls = 0
        self.count_calls = 0

    @property
    def dim(self) -> int:
        """Return the dimension of the wrapped provider."""
        return self._inner.dim

    def fingerprint(self) -> str:
        """Return a fingerprint distinct from the plain fake provider."""
        return f"flaky-{self._inner.fingerprint()}"

    def count_tokens(self, texts: Sequence[str]) -> list[int]:
        """Return the token counts of the wrapped provider, raising on the failing call."""
        self.count_calls += 1
        if self._fail_on_count is not None and self.count_calls == self._fail_on_count:
            raise RuntimeError("the token counter exploded")
        return self._inner.count_tokens(texts)

    def embed(self, texts: Sequence[str]) -> np.typing.NDArray[np.float32]:
        """Embed with the wrapped provider, raising on the failing call."""
        self.calls += 1
        if self.calls == self._fail_on_call:
            raise RuntimeError("the embedding service exploded")
        return self._inner.embed(texts)


def _build(
    config: LoadedConfig,
    corpus: Any,
    hooks: tuple[Any, Any, Any],
    provider: Any = None,
    *,
    validate: Any = _lenient_validate,
    extract: Any = None,
    compute_scopes: Any = None,
) -> Any:
    """Return a :class:`BuildPipeline` wired to the corpus hooks."""
    _counters, discover_hook, download_hook = hooks
    return BuildPipeline(
        config,
        provider if provider is not None else FakeEmbedding(dim=DIM),
        discover=discover_hook,
        download=download_hook,
        extract=extract,
        validate=validate,
        compute_scopes=compute_scopes,
    )


def test_end_to_end_builds_a_readable_index(
    tmp_path: Path, make_config: Any, build_corpus: Any, source_hooks: Any
) -> None:
    """A full run produces ``READY``, ``CURRENT.json``, a readable index and a monotonic
    progress; the staging directory is gone afterwards."""
    config = make_config(tmp_path)
    corpus = build_corpus(tmp_path / "corpus", registry_rows=200, iod_count=3)
    hooks = source_hooks(corpus, config)
    seen: list[tuple[int, int, str]] = []
    pipeline = _build(config, corpus, hooks)
    result = pipeline.run(lambda done, total, message: seen.append((done, total, message)))
    assert result.key.startswith("2026z-")
    index_dir = config.index_dir / result.key
    assert (index_dir / "READY").is_file()
    assert not (config.index_dir / f"{result.key}.staging").exists()
    pointer = json.loads(config.current_pointer.read_text(encoding="utf-8"))
    assert pointer["key"] == result.key
    assert pointer["schema_version"] == 1
    assert seen
    dones = [done for done, _total, _message in seen]
    assert dones == sorted(dones)
    assert seen[-1][0] == seen[-1][1]
    reader = IndexReader.open(index_dir)
    try:
        assert reader.chunk_count == result.chunks
        assert reader.chunk_count > 200
        meta = reader.meta()
        assert meta["key"] == result.key
        assert meta["config_hash"]
        assert meta["complete"] == "1"
        assert reader.part("PS3.06") is not None
        assert reader.part("PS3.03") is not None
    finally:
        reader.close()


@pytest.mark.slow
def test_large_corpus_passes_the_real_validation(
    tmp_path: Path, make_config: Any, build_corpus: Any, source_hooks: Any
) -> None:
    """The §5.3 corpus sizes (5000 registry rows, 105 IODs) pass ``validate_index`` for real."""
    config = make_config(tmp_path)
    corpus = build_corpus(tmp_path / "corpus", registry_rows=5000, iod_count=105)
    hooks = source_hooks(corpus, config)
    pipeline = _build(config, corpus, hooks, validate=None)
    result = pipeline.run()
    assert result.chunks >= 5000
    reader = IndexReader.open(config.index_dir / result.key)
    try:
        assert validate_index(reader) == []
    finally:
        reader.close()


def test_index_spec_key_is_stable_and_sensitive() -> None:
    """The same inputs give the same key; a changed fingerprint or parts give a new one."""
    base: dict[str, Any] = dict(
        edition="2026e",
        extractor_version="1",
        schema_version=1,
        embedding_fingerprint="fp-a",
        chunk_max_tokens=0,
        chunk_overlap_pct=12,
        parts=("PS3.03", "PS3.06"),
        embed_codes=False,
        include_withdrawn_parts=True,
        source_base_url="https://source.invalid",
        modality_mapping_hash="mm-a",
    )
    spec = IndexSpec(**base)
    assert spec.key == IndexSpec(**base).key
    assert spec.key.startswith("2026e-")
    reordered = IndexSpec(**{**base, "parts": ("PS3.06", "PS3.03")})
    assert reordered.config_hash == spec.config_hash
    changed = IndexSpec(**{**base, "embedding_fingerprint": "fp-b"})
    assert changed.config_hash != spec.config_hash
    assert changed.key != spec.key


def test_from_config_expands_empty_parts_and_drops_withdrawn(
    tmp_path: Path, make_config: Any
) -> None:
    """Empty ``index.parts`` means the whole catalog; withdrawn parts drop when excluded."""
    config = make_config(tmp_path, {"index.parts": []})
    spec = IndexSpec.from_config(
        config, edition="2026e", embedding_fingerprint="fp", mapping_hash="mm"
    )
    assert "PS3.03" in spec.parts
    assert "PS3.11" in spec.parts
    assert spec.modality_mapping_hash == "mm"
    excluded_config = make_config(
        tmp_path, {"index.parts": [], "index.include_withdrawn_parts": False}
    )
    excluded = IndexSpec.from_config(
        excluded_config, edition="2026e", embedding_fingerprint="fp", mapping_hash="mm"
    )
    assert "PS3.11" not in excluded.parts
    assert excluded.key != spec.key


def test_modality_mapping_hash_follows_the_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The hash digests ``resources/iod_modalities.yaml`` when It12 ships it, else the sentinel."""
    from dicom_docs_mcp.index import pipeline as pipeline_module

    monkeypatch.setattr(pipeline_module, "iod_modalities_path", lambda: tmp_path / "absent.yaml")
    sentinel_hash = pipeline_module.modality_mapping_hash()
    mapping = tmp_path / "iod_modalities.yaml"
    mapping.write_text("CT Image: [CT]\n", encoding="utf-8")
    monkeypatch.setattr(pipeline_module, "iod_modalities_path", lambda: mapping)
    assert pipeline_module.modality_mapping_hash() != sentinel_hash


def test_compute_scopes_hook_runs_once(
    tmp_path: Path, make_config: Any, build_corpus: Any, source_hooks: Any
) -> None:
    """The injected It12 scope hook sees the writer exactly once per build."""
    config = make_config(tmp_path)
    corpus = build_corpus(tmp_path / "corpus", registry_rows=20, iod_count=1)
    hooks = source_hooks(corpus, config)
    seen: list[Any] = []
    pipeline = _build(config, corpus, hooks, compute_scopes=seen.append)
    result = pipeline.run()
    assert len(seen) == 1
    assert result.chunks > 0


def test_force_rebuild_replaces_the_index(
    tmp_path: Path, make_config: Any, build_corpus: Any, source_hooks: Any
) -> None:
    """A forced re-run rebuilds the same key from scratch and swaps it in again."""
    config = make_config(tmp_path)
    corpus = build_corpus(tmp_path / "corpus", registry_rows=20, iod_count=1)
    hooks = source_hooks(corpus, config)
    pipeline = _build(config, corpus, hooks)
    first = pipeline.run()
    second = pipeline.run(force=True)
    assert second.key == first.key
    assert (config.index_dir / second.key / "READY").is_file()
    assert not (config.index_dir / f"{second.key}.staging").exists()
    assert hooks[0]["download"] == 2


def test_acquire_without_an_index_raises(tmp_path: Path, make_config: Any) -> None:
    """The manager contract the pipeline upholds: no pointer means no readable index."""
    from dicom_docs_mcp.index.manager import IndexManager

    config = make_config(tmp_path)
    manager = IndexManager(config, lambda: FakeEmbedding(dim=DIM))
    with pytest.raises(IndexNotReadyError):
        manager.acquire()
    manager.close()


def test_download_failure_keeps_a_resumable_staging(
    tmp_path: Path, make_config: Any, build_corpus: Any, source_hooks: Any
) -> None:
    """A failing download raises at the download stage; a later run with working hooks finishes."""
    config = make_config(tmp_path)
    corpus = build_corpus(tmp_path / "corpus", registry_rows=20, iod_count=1)
    failing = source_hooks(corpus, config, fail_download=True)
    with pytest.raises(BuildError) as exc_info:
        _build(config, corpus, failing).run()
    assert exc_info.value.stage == "download"
    assert [p.name for p in config.index_dir.iterdir() if p.name.endswith(".staging")]
    working = source_hooks(corpus, config)
    result = _build(config, corpus, working).run()
    assert (config.index_dir / result.key / "READY").is_file()
    assert working[0]["download"] == 1


def test_extract_failure_resume_skips_completed_units(
    tmp_path: Path, make_config: Any, build_corpus: Any, source_hooks: Any
) -> None:
    """After an extract failure the re-run does not download again and extracts every part once."""
    config = make_config(tmp_path)
    corpus = build_corpus(tmp_path / "corpus", registry_rows=20, iod_count=1)
    hooks = source_hooks(corpus, config)
    counters = hooks[0]
    fail_parts: set[str] = {"PS3.03"}
    with pytest.raises(BuildError) as exc_info:
        _build(config, corpus, hooks, extract=_extract_hook(corpus, counters, fail_parts)).run()
    assert exc_info.value.stage == "extract"
    assert counters["extract"] == 1
    assert counters["download"] == 1
    fail_parts.clear()
    result = _build(config, corpus, hooks, extract=_extract_hook(corpus, counters)).run()
    assert counters["download"] == 1
    assert counters["extract"] == 3
    assert result.extracted == 2
    assert (config.index_dir / result.key / "READY").is_file()


def test_embed_resume_skips_embedded_chunks(
    tmp_path: Path, make_config: Any, build_corpus: Any, source_hooks: Any
) -> None:
    """A crash mid-embed resumes: the first batch stays, the rest embeds, earlier stages skip."""
    import sqlite3

    config = make_config(tmp_path)
    corpus = build_corpus(tmp_path / "corpus", registry_rows=200, iod_count=1)
    hooks = source_hooks(corpus, config)
    counters = hooks[0]
    provider = FlakyEmbedding(dim=DIM, fail_on_call=2)
    extract = _extract_hook(corpus, counters)
    with pytest.raises(BuildError) as exc_info:
        _build(config, corpus, hooks, provider=provider, extract=extract).run()
    assert exc_info.value.stage == "embed"
    assert provider.calls == 2
    staging_dirs = [p for p in config.index_dir.iterdir() if p.name.endswith(".staging")]
    assert len(staging_dirs) == 1
    staging = staging_dirs[0]
    conn = sqlite3.connect(staging / "index.db")
    try:
        meta = {str(row[0]): str(row[1]) for row in conn.execute("SELECT key, value FROM meta")}
        assert "PS3.03" in json.loads(meta["stage_chunk"])
        assert "PS3.06" in json.loads(meta["stage_chunk"])
        embedded_first = int(conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0])
        done_hashes = {str(row[0]) for row in conn.execute("SELECT content_hash FROM chunks")}
    finally:
        conn.close()
    pending: dict[str, int] = {}
    for part in ("PS3.03", "PS3.06"):
        data = json.loads((staging / "chunks" / f"{part}.json").read_text(encoding="utf-8"))
        pending[part] = sum(1 for item in data if str(item["content_hash"]) not in done_hashes)
    expected_calls = sum(-(-count // EMBED_BATCH_SIZE) for count in pending.values() if count)
    result = _build(config, corpus, hooks, provider=provider, extract=extract).run()
    remaining = sum(pending.values())
    assert result.embedded == remaining
    assert result.chunks - embedded_first == remaining
    assert provider.calls == 2 + expected_calls
    assert counters["download"] == 1
    assert counters["extract"] == 2
    assert (config.index_dir / result.key / "READY").is_file()


def test_finalize_validation_failure_blocks_the_swap(
    tmp_path: Path, make_config: Any, build_corpus: Any, source_hooks: Any
) -> None:
    """A validation problem keeps the pointer away; the re-run redoes no earlier unit."""
    config = make_config(tmp_path)
    corpus = build_corpus(tmp_path / "corpus", registry_rows=200, iod_count=1)
    hooks = source_hooks(corpus, config)
    counters = hooks[0]
    provider = FlakyEmbedding(dim=DIM, fail_on_call=10**6)
    extract = _extract_hook(corpus, counters)
    state = {"calls": 0}

    def flaky_validate(directory: Path) -> list[str]:
        state["calls"] += 1
        return ["synthetic problem"] if state["calls"] == 1 else []

    with pytest.raises(BuildError) as exc_info:
        _build(
            config, corpus, hooks, provider=provider, validate=flaky_validate, extract=extract
        ).run()
    assert exc_info.value.stage == "finalize"
    assert not config.current_pointer.exists()
    assert [p.name for p in config.index_dir.iterdir() if p.name.endswith(".staging")]
    first_run_calls = provider.calls
    result = _build(
        config, corpus, hooks, provider=provider, validate=flaky_validate, extract=extract
    ).run()
    assert provider.calls == first_run_calls
    assert counters["download"] == 1
    assert counters["extract"] == 2
    assert state["calls"] == 2
    assert (config.index_dir / result.key / "READY").is_file()


def test_extract_orchestration_resolves_the_links(
    tmp_path: Path, make_config: Any, build_corpus: Any, source_hooks: Any
) -> None:
    """Modules, macros, the Include edge, the IOD modules and the SOP class links resolve."""
    config = make_config(tmp_path)
    corpus = build_corpus(tmp_path / "corpus", registry_rows=20, iod_count=3)
    hooks = source_hooks(corpus, config)
    result = _build(config, corpus, hooks).run()
    reader = IndexReader.open(config.index_dir / result.key)
    try:
        module = reader.module("PS3.03", "Image Plane Module")
        person = reader.macro("PS3.03", "Person Identification Macro")
        basic = reader.macro("PS3.03", "Basic Text Macro")
        assert module is not None
        assert person is not None
        assert basic is not None
        assert reader.includes("macro", person.module_id) == [basic.module_id]
        assert reader.includes("module", module.module_id) == []
        iod = reader.iod("Invented IOD 1")
        iod_id = reader.iod_id("Invented IOD 1")
        assert iod is not None
        assert iod_id is not None
        iod_modules = reader.iod_modules(iod_id)
        assert [row.module_id for row in iod_modules] == [module.module_id]
        sop = reader.sop_class("1.2.840.10008.1.1")
        assert sop is not None
        assert sop.iod_id == iod_id
        sop2 = reader.sop_class("1.2.840.10008.5.1.4.1.1.1")
        assert sop2 is not None and sop2.iod_id == iod_id
        sop3 = reader.sop_class("1.2.840.10008.5.1.4.1.1.2")
        assert sop3 is not None and sop3.iod_id is None
        assert reader.data_element(0x00100001) is not None
        assert len(reader.usages_by_tag(0x00280030)) == 1
        assert reader.part("PS3.03") is not None
        assert reader.part("PS3.06") is not None
    finally:
        reader.close()


def test_finalize_removes_the_chunk_intermediates(
    tmp_path: Path, make_config: Any, build_corpus: Any, source_hooks: Any
) -> None:
    """The swapped index holds only the store files of §5.2: the finalize stage deletes the
    ``chunks/`` intermediates the embed stage no longer needs."""
    config = make_config(tmp_path)
    corpus = build_corpus(tmp_path / "corpus", registry_rows=20, iod_count=1)
    hooks = source_hooks(corpus, config)
    result = _build(config, corpus, hooks).run()
    index_dir = config.index_dir / result.key
    assert sorted(entry.name for entry in index_dir.iterdir()) == [
        "READY",
        DB_FILE_NAME,
        VECTOR_FILE_NAME,
    ]


def test_cid_description_is_not_embedded_twice(
    tmp_path: Path, make_config: Any, build_corpus: Any, source_hooks: Any
) -> None:
    """A CID section's prose is embedded once: the narrative chunk carries it, the code_group
    chunk carries only the CID title (the It7 handoff decision taken in It11)."""
    config = make_config(tmp_path)
    corpus = build_corpus(tmp_path / "corpus", registry_rows=20, iod_count=1, cid_count=1)
    hooks = source_hooks(corpus, config)
    result = _build(config, corpus, hooks).run()
    reader = IndexReader.open(config.index_dir / result.key)
    try:
        conn = reader.connection()
        rows = conn.execute(
            "SELECT kind FROM chunks WHERE part = 'PS3.03' AND embed_text LIKE '%CIDPROSE1%'"
        ).fetchall()
        assert [str(row[0]) for row in rows] == ["narrative"]
        group = conn.execute(
            "SELECT text FROM chunks WHERE part = 'PS3.03' AND section_id = 'sect_CID_1' "
            "AND kind = 'code_group'"
        ).fetchone()
        assert group is not None
        assert "CIDPROSE1" not in str(group[0])
        assert "Invented Coding Scheme 1" in str(group[0])
    finally:
        reader.close()


def test_discover_failure_is_retryable(
    tmp_path: Path, make_config: Any, build_corpus: Any, source_hooks: Any
) -> None:
    """A failing discover raises at the discover stage and leaves nothing behind; the re-run
    with a working hook builds the index."""
    config = make_config(tmp_path)
    corpus = build_corpus(tmp_path / "corpus", registry_rows=20, iod_count=1)
    hooks = source_hooks(corpus, config)
    counters = hooks[0]

    def failing_discover() -> EditionInfo:
        counters["discover"] += 1
        raise RuntimeError("the listing is unreachable")

    with pytest.raises(BuildError) as exc_info:
        _build(config, corpus, (counters, failing_discover, hooks[2])).run()
    assert exc_info.value.stage == "discover"
    assert not config.current_pointer.exists()
    result = _build(config, corpus, hooks).run()
    assert counters["discover"] == 2
    assert counters["download"] == 1
    assert (config.index_dir / result.key / "READY").is_file()


def test_chunk_failure_resume_skips_completed_units(
    tmp_path: Path, make_config: Any, build_corpus: Any, source_hooks: Any
) -> None:
    """A crash in the chunk stage raises there without committing the part; the re-run chunks
    every part once, embeds and finishes, redoing no download or extract unit."""
    config = make_config(tmp_path)
    corpus = build_corpus(tmp_path / "corpus", registry_rows=20, iod_count=1)
    hooks = source_hooks(corpus, config)
    counters = hooks[0]
    extract = _extract_hook(corpus, counters)
    flaky = FlakyEmbedding(dim=DIM, fail_on_call=10**6, fail_on_count=2)
    with pytest.raises(BuildError) as exc_info:
        _build(config, corpus, hooks, provider=flaky, extract=extract).run()
    assert exc_info.value.stage == "chunk"
    staging_dirs = [p for p in config.index_dir.iterdir() if p.name.endswith(".staging")]
    assert len(staging_dirs) == 1
    assert not (staging_dirs[0] / "chunks" / "PS3.03.json").exists()
    working = FlakyEmbedding(dim=DIM, fail_on_call=10**6)
    result = _build(config, corpus, hooks, provider=working, extract=extract).run()
    assert result.chunked == 2
    assert working.calls > 0
    assert counters["download"] == 1
    assert counters["extract"] == 2
    assert (config.index_dir / result.key / "READY").is_file()


def test_sync_parts_copies_the_manifest_hashes(
    tmp_path: Path, make_config: Any, build_corpus: Any, source_hooks: Any
) -> None:
    """With a ``manifest.json`` in the edition directory the finalize stage copies its SHA-256
    and size into the ``parts`` rows (the UPDATE path of ``_sync_parts``)."""
    config = make_config(tmp_path)
    corpus = build_corpus(tmp_path / "corpus", registry_rows=20, iod_count=1)
    hooks = source_hooks(corpus, config, with_manifest=True)
    result = _build(config, corpus, hooks).run()
    reader = IndexReader.open(config.index_dir / result.key)
    try:
        part = reader.part("PS3.06")
        assert part is not None
        source_file = corpus.directory / "part06" / "part06.xml"
        assert part.sha256 == sha256_of(source_file)
        assert part.bytes == source_file.stat().st_size
    finally:
        reader.close()


def test_chunk_tags_are_backfilled_in_finalize(
    tmp_path: Path, make_config: Any, build_corpus: Any, source_hooks: Any
) -> None:
    """The finalize stage fills ``chunk_tags`` from the stored ``chunks.tags`` tokens."""
    config = make_config(tmp_path)
    corpus = build_corpus(tmp_path / "corpus", registry_rows=20, iod_count=1)
    hooks = source_hooks(corpus, config)
    result = _build(config, corpus, hooks).run()
    reader = IndexReader.open(config.index_dir / result.key)
    try:
        row = (
            reader.connection()
            .execute(
                "SELECT chunk_id FROM chunks WHERE text LIKE '%Invented Pixel Spacing%' LIMIT 1"
            )
            .fetchone()
        )
        assert row is not None
        assert 0x00280030 in reader.chunk_tags(int(row[0]))
    finally:
        reader.close()
