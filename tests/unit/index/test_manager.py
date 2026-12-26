"""Unit tests of the It11 index manager (plan §5.3).

The manager runs the real pipeline over the synthetic corpus with offline hooks; the invalidation
matrix, the failed-build safety and the retention rules are checked against ``tmp_path`` only.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any, Final

import pytest

from dicom_docs_mcp.embedding.fake import FakeEmbedding
from dicom_docs_mcp.index.errors import IndexNotReadyError
from dicom_docs_mcp.index.manager import BuildReason, IndexManager
from dicom_docs_mcp.index.pipeline import BuildError
from dicom_docs_mcp.index.reader import IndexReader
from dicom_docs_mcp.source.check import save_state

DIM: Final = 8
"""Dimension of the fake provider vectors."""


def _lenient_validate(directory: Path) -> list[str]:
    """Return a validate hook that always passes (the small corpora are below §5.3 sizes)."""
    return []


def _manager(config: Any, hooks: tuple[Any, Any, Any], factory: Any = None) -> IndexManager:
    """Return an :class:`IndexManager` wired to the corpus hooks and a lenient validator."""
    _counters, discover_hook, download_hook = hooks
    return IndexManager(
        config,
        factory if factory is not None else (lambda: FakeEmbedding(dim=DIM)),
        discover=discover_hook,
        download=download_hook,
        validate=_lenient_validate,
    )


def test_manager_end_to_end(
    tmp_path: Path, make_config: Any, build_corpus: Any, source_hooks: Any
) -> None:
    """A build through the manager leaves a readable index; leases work and close is final."""
    config = make_config(tmp_path)
    corpus = build_corpus(tmp_path / "corpus", registry_rows=50, iod_count=2)
    hooks = source_hooks(corpus, config)
    manager = _manager(config, hooks)
    result = manager.build(BuildReason.NO_INDEX)
    assert result.key.startswith("2026z-")
    handle = manager.active()
    assert handle is not None
    assert handle.key == result.key
    assert handle.reader.chunk_count == result.chunks
    assert handle.meta["config_hash"]
    handle.close()
    with manager.acquire() as leased:
        assert leased.key == result.key
        assert leased.reader.chunk_count == result.chunks
    manager.close()
    with pytest.raises(RuntimeError):
        manager.active()


def test_needs_build_matrix(
    tmp_path: Path, make_config: Any, build_corpus: Any, source_hooks: Any
) -> None:
    """The four reasons appear in order: no index, config change, edition change, incomplete."""
    config = make_config(tmp_path)
    corpus = build_corpus(tmp_path / "corpus", registry_rows=20, iod_count=1)
    hooks = source_hooks(corpus, config)
    manager = _manager(config, hooks)
    assert manager.needs_build() == BuildReason.NO_INDEX
    result = manager.build()
    assert manager.needs_build() is None
    config2 = make_config(tmp_path, {"index.chunk_max_tokens": 64})
    manager2 = _manager(config2, hooks)
    assert manager2.needs_build() == BuildReason.CONFIG_CHANGED
    save_state(config.state_path, {"edition": "2027a"})
    assert manager.needs_build() == BuildReason.EDITION_CHANGED
    save_state(config.state_path, {"edition": "2026z"})
    (config.index_dir / result.key / "READY").unlink()
    fresh = _manager(config, hooks)
    assert fresh.needs_build() == BuildReason.INCOMPLETE
    manager.close()
    manager2.close()
    fresh.close()


def test_failed_build_keeps_the_previous_index(
    tmp_path: Path, make_config: Any, build_corpus: Any, source_hooks: Any
) -> None:
    """A failing build raises and the previous active index stays readable and pointered."""
    config = make_config(tmp_path)
    corpus = build_corpus(tmp_path / "corpus", registry_rows=20, iod_count=1)
    hooks = source_hooks(corpus, config)
    manager = _manager(config, hooks)
    result = manager.build()
    failing = source_hooks(corpus, config, fail_download=True)
    manager2 = _manager(config, failing)
    with pytest.raises(BuildError) as exc_info:
        manager2.build()
    assert exc_info.value.stage == "download"
    active = manager2.active()
    assert active is not None
    assert active.key == result.key
    assert active.reader.chunk_count == result.chunks
    manager.close()
    manager2.close()


def test_retention_deletes_old_indexes_and_respects_refcounts(
    tmp_path: Path, make_config: Any, build_corpus: Any, source_hooks: Any
) -> None:
    """With ``keep_versions = 1`` a leased index survives its swap; released ones are deleted."""
    config = make_config(tmp_path, {"storage.keep_versions": 1})
    corpus = build_corpus(tmp_path / "corpus", registry_rows=20, iod_count=1)
    hooks = source_hooks(corpus, config)
    seeds = {"seed": 0}

    def factory() -> FakeEmbedding:
        return FakeEmbedding(dim=DIM, seed=seeds["seed"])

    manager = _manager(config, hooks, factory=factory)
    first = manager.build()
    handle = manager.acquire()
    seeds["seed"] = 1
    manager._provider = None
    second = manager.build()
    assert second.key != first.key
    old_dir = config.index_dir / first.key
    assert old_dir.is_dir()
    handle.close()
    seeds["seed"] = 2
    manager._provider = None
    third = manager.build()
    assert not old_dir.exists()
    assert not (config.index_dir / second.key).exists()
    assert (config.index_dir / third.key).is_dir()
    manager.close()


def test_acquire_without_an_index_raises(tmp_path: Path, make_config: Any) -> None:
    """``acquire`` raises ``IndexNotReadyError`` while no index exists."""
    config = make_config(tmp_path)
    manager = IndexManager(config, lambda: FakeEmbedding(dim=DIM))
    with pytest.raises(IndexNotReadyError):
        manager.acquire()
    assert manager.active() is None
    manager.close()


def test_double_close_keeps_the_lease(
    tmp_path: Path, make_config: Any, build_corpus: Any, source_hooks: Any
) -> None:
    """Closing one lease twice releases it once; retention keeps the index a live lease holds."""
    config = make_config(tmp_path, {"storage.keep_versions": 1})
    corpus = build_corpus(tmp_path / "corpus", registry_rows=20, iod_count=1)
    hooks = source_hooks(corpus, config)
    seeds = {"seed": 0}

    def factory() -> FakeEmbedding:
        return FakeEmbedding(dim=DIM, seed=seeds["seed"])

    manager = _manager(config, hooks, factory=factory)
    first = manager.build()
    handle1 = manager.acquire()
    handle2 = manager.acquire()
    handle1.close()
    handle1.close()
    seeds["seed"] = 1
    manager._provider = None
    second = manager.build()
    assert second.key != first.key
    old_dir = config.index_dir / first.key
    assert old_dir.is_dir()
    assert handle2.reader.chunk_count == first.chunks
    handle2.close()
    seeds["seed"] = 2
    manager._provider = None
    third = manager.build()
    assert not old_dir.exists()
    assert not (config.index_dir / second.key).exists()
    assert (config.index_dir / third.key).is_dir()
    manager.close()


def test_force_rebuild_with_a_cached_reader_succeeds(
    tmp_path: Path, make_config: Any, build_corpus: Any, source_hooks: Any
) -> None:
    """A same-key force rebuild replaces the index although ``active`` cached its reader."""
    config = make_config(tmp_path)
    corpus = build_corpus(tmp_path / "corpus", registry_rows=20, iod_count=1)
    hooks = source_hooks(corpus, config)
    manager = _manager(config, hooks)
    first = manager.build()
    assert manager.active() is not None
    second = manager.build(force=True)
    assert second.key == first.key
    assert (config.index_dir / second.key / "READY").is_file()
    assert not [p.name for p in config.index_dir.iterdir() if ".stale-" in p.name]
    reader = IndexReader.open(config.index_dir / second.key)
    try:
        assert reader.chunk_count == second.chunks
    finally:
        reader.close()
    manager.close()


def test_force_rebuild_with_a_live_lease_is_refused_and_resumable(
    tmp_path: Path, make_config: Any, build_corpus: Any, source_hooks: Any
) -> None:
    """A same-key rebuild under a live lease raises and keeps the old index; after the lease
    closes, a re-run resumes the staging directory and swaps the new index in."""
    config = make_config(tmp_path)
    corpus = build_corpus(tmp_path / "corpus", registry_rows=20, iod_count=1)
    hooks = source_hooks(corpus, config)
    manager = _manager(config, hooks)
    first = manager.build()
    lease = manager.acquire()
    with pytest.raises(BuildError) as exc_info:
        manager.build(force=True)
    assert exc_info.value.stage == "finalize"
    assert "lease" in str(exc_info.value)
    assert manager.active() is not None
    lease.close()
    second = manager.build()
    assert second.key == first.key
    assert (config.index_dir / second.key / "READY").is_file()
    pointer = json.loads(config.current_pointer.read_text(encoding="utf-8"))
    assert pointer["key"] == second.key
    manager.close()


def test_retention_deletes_old_source_editions(
    tmp_path: Path, make_config: Any, build_corpus: Any, source_hooks: Any
) -> None:
    """With ``keep_versions = 1`` a build deletes the older source edition directory and keeps
    the edition it downloaded (plan §5.3 retention)."""
    config = make_config(tmp_path, {"storage.keep_versions": 1})
    old_edition = config.xml_dir / "2025a"
    old_edition.mkdir(parents=True)
    (old_edition / "part01.xml").write_text("<book/>", encoding="utf-8")
    corpus = build_corpus(tmp_path / "corpus", registry_rows=20, iod_count=1)
    hooks = source_hooks(corpus, config)
    manager = _manager(config, hooks)
    result = manager.build()
    assert result.edition == "2026z"
    assert not old_edition.exists()
    assert (config.xml_dir / "2026z").is_dir()
    manager.close()


def test_acquire_does_not_leak_a_refcount_when_the_handle_fails(
    tmp_path: Path,
    make_config: Any,
    build_corpus: Any,
    source_hooks: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When the handle construction fails after the reader resolved, ``acquire`` raises without
    counting the lease; the old order incremented first and leaked the count permanently."""
    config = make_config(tmp_path)
    corpus = build_corpus(tmp_path / "corpus", registry_rows=20, iod_count=1)
    hooks = source_hooks(corpus, config)
    manager = _manager(config, hooks)
    result = manager.build()

    def broken_handle(self: IndexManager, *args: Any, **kwargs: Any) -> Any:
        raise IndexNotReadyError("the vector matrix died")

    monkeypatch.setattr(IndexManager, "_handle", broken_handle)
    with pytest.raises(IndexNotReadyError):
        manager.acquire()
    assert manager._refcounts.get(result.key, 0) == 0
    assert manager.active() is None
    manager.close()


def test_acquire_reopens_a_reader_a_swap_closed(
    tmp_path: Path, make_config: Any, build_corpus: Any, source_hooks: Any
) -> None:
    """A cached reader a same-key swap closed is reopened by the next ``acquire``; the lease
    stays usable and its refcount releases again."""
    config = make_config(tmp_path)
    corpus = build_corpus(tmp_path / "corpus", registry_rows=20, iod_count=1)
    hooks = source_hooks(corpus, config)
    manager = _manager(config, hooks)
    result = manager.build()
    first = manager.acquire()
    first.close()
    manager._before_swap(result.key)
    second = manager.acquire()
    assert second.key == result.key
    assert second.reader.chunk_count == result.chunks
    second.close()
    assert manager._refcounts.get(result.key, 0) == 0
    manager.close()


def test_concurrent_readers_during_a_swap_never_see_partial_state(
    tmp_path: Path, make_config: Any, build_corpus: Any, source_hooks: Any
) -> None:
    """A reader querying the old index while a new key swaps in never sees a partial state."""
    config = make_config(tmp_path)
    corpus = build_corpus(tmp_path / "corpus", registry_rows=40, iod_count=2)
    hooks = source_hooks(corpus, config)
    seeds = {"seed": 0}

    def factory() -> FakeEmbedding:
        return FakeEmbedding(dim=DIM, seed=seeds["seed"])

    manager = _manager(config, hooks, factory=factory)
    first = manager.build()
    lease = manager.acquire()
    query = FakeEmbedding(dim=DIM, seed=0).embed(["invented probe text"])[0]
    errors: list[str] = []
    stop = threading.Event()

    def read_loop() -> None:
        while not stop.is_set():
            try:
                count = lease.reader.chunk_count
                ids, _similarities = lease.matrix.top_k(query, 3)
                if len(ids) != min(3, count):
                    errors.append(f"top_k returned {len(ids)} ids of {count} chunks")
                    return
            except Exception as exc:
                errors.append(f"{type(exc).__name__}: {exc}")
                return

    thread = threading.Thread(target=read_loop, daemon=True)
    thread.start()
    seeds["seed"] = 1
    manager._provider = None
    second = manager.build()
    stop.set()
    thread.join(timeout=30)
    assert not thread.is_alive()
    assert not errors
    pointer = json.loads(config.current_pointer.read_text(encoding="utf-8"))
    assert pointer["key"] == second.key
    assert second.key != first.key
    lease.close()
    manager.close()
