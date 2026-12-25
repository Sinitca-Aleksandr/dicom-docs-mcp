"""Unit tests of the local fastembed provider (plan §5.6; iteration It8).

The real fastembed package is never imported by these tests: a fake ``fastembed`` module
stands in through ``sys.modules``. The only test that loads the real model is marked
``network`` and stays skipped unless ``DICOM_DOCS_TEST_NETWORK=1`` is set.
"""

from __future__ import annotations

import importlib
import logging
import sys
import time
import types
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Final

import numpy as np
import pytest

from dicom_docs_mcp.config import LocalEmbeddingSettings
from dicom_docs_mcp.constants import DEFAULT_LOCAL_EMBEDDING_MODEL
from dicom_docs_mcp.embedding import EmbeddingError, FastEmbedProvider, local_fastembed

DIM: Final = 384


class _FakeEncoding:
    """One tokenized text: the attention mask decides the token count."""

    def __init__(self, count: int) -> None:
        self.attention_mask = [1] * count


class _FakeTokenizer:
    """A tokenizer standing in for ``tokenizers.Tokenizer``."""

    def __init__(self, counts: list[int]) -> None:
        self._counts = counts

    def encode_batch(self, texts: list[str]) -> list[_FakeEncoding]:
        return [
            _FakeEncoding(self._counts[index % len(self._counts)]) for index in range(len(texts))
        ]


def _fake_fastembed(
    dim: int = DIM, token_counts: list[int] | None = None
) -> tuple[types.ModuleType, list[dict[str, Any]]]:
    """Return a fake ``fastembed`` module and the list of calls it records.

    The fake ``TextEmbedding`` returns one-hot rows scaled by their position, so the tests
    can check the order, the L2 normalization and the float32 cast of ``embed``.
    """
    calls: list[dict[str, Any]] = []

    class _FakeInner:
        def __init__(self) -> None:
            self.tokenizer: Any = _FakeTokenizer(token_counts) if token_counts else None

    class _FakeTextEmbedding:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs
            if token_counts is not None:
                self.model: Any = _FakeInner()
            calls.append({"init": kwargs})

        def embed(
            self, documents: str | Sequence[str], batch_size: int = 256, **kwargs: Any
        ) -> list[np.ndarray]:
            items = [documents] if isinstance(documents, str) else list(documents)
            calls.append({"embed": {"batch_size": batch_size, "count": len(items)}})
            vectors = []
            for index in range(len(items)):
                vector = np.zeros(dim, dtype=np.float64)
                vector[index % dim] = float(index + 1)
                vectors.append(vector)
            return vectors

    module: Any = types.ModuleType("fastembed")
    module.TextEmbedding = _FakeTextEmbedding
    return module, calls


def _settings(tmp_path: Path, **overrides: Any) -> LocalEmbeddingSettings:
    """Return local settings pointing at a cache directory under ``tmp_path``."""
    values: dict[str, Any] = {
        "model": DEFAULT_LOCAL_EMBEDDING_MODEL,
        "cache_dir": str(tmp_path / "models"),
    }
    values.update(overrides)
    return LocalEmbeddingSettings(**values)


def test_fastembed_is_not_imported_at_module_load(monkeypatch: pytest.MonkeyPatch) -> None:
    """Importing (or reloading) the provider module never imports fastembed."""
    monkeypatch.delitem(sys.modules, "fastembed", raising=False)
    importlib.reload(local_fastembed)
    assert "fastembed" not in sys.modules


def test_model_is_constructed_lazily_with_configured_settings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The model is built on first use with the configured cache, threads, cuda and lazy_load."""
    module, calls = _fake_fastembed()
    monkeypatch.setitem(sys.modules, "fastembed", module)
    provider = FastEmbedProvider(_settings(tmp_path))
    assert provider.provider_id == "local-fastembed"
    assert provider.model_name == DEFAULT_LOCAL_EMBEDDING_MODEL
    assert provider.dim == DIM
    assert provider.max_tokens == 128
    assert calls == []
    provider.embed(["hello world"])
    assert len(calls) == 2
    init = calls[0]["init"]
    assert init["model_name"] == DEFAULT_LOCAL_EMBEDDING_MODEL
    assert init["cache_dir"] == str(tmp_path / "models")
    assert init["threads"] is None
    assert init["cuda"] is False
    assert init["lazy_load"] is True
    assert calls[1]["embed"]["batch_size"] == 256


def test_device_maps_to_the_cuda_flag(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """``cpu`` passes ``cuda=False``, ``cuda`` passes ``cuda=True``, ``auto`` omits ``cuda``."""
    module, calls = _fake_fastembed()
    monkeypatch.setitem(sys.modules, "fastembed", module)
    FastEmbedProvider(_settings(tmp_path, device="cuda")).embed(["a"])
    assert calls[0]["init"]["cuda"] is True
    FastEmbedProvider(_settings(tmp_path, device="auto")).embed(["a"])
    assert "cuda" not in calls[2]["init"]


def test_threads_are_passed_through(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A positive ``threads`` value reaches fastembed; ``0`` becomes ``None``."""
    module, calls = _fake_fastembed()
    monkeypatch.setitem(sys.modules, "fastembed", module)
    FastEmbedProvider(_settings(tmp_path, threads=4)).embed(["a"])
    assert calls[0]["init"]["threads"] == 4


def test_dim_from_the_table_without_importing_fastembed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The dimension of a known model needs no fastembed import and no embed call."""
    monkeypatch.delitem(sys.modules, "fastembed", raising=False)
    provider = FastEmbedProvider(_settings(tmp_path))
    assert provider.dim == DIM
    assert "fastembed" not in sys.modules


def test_dim_falls_back_to_the_fastembed_registry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An unknown model resolves its dimension through fastembed's registry, else fails."""
    module: Any = types.ModuleType("fastembed")

    class _RegistryTextEmbedding:
        @classmethod
        def get_embedding_size(cls, model_name: str) -> int:
            if model_name == "custom/model":
                return 768
            raise ValueError(f"Model {model_name} is not supported")

    module.TextEmbedding = _RegistryTextEmbedding
    monkeypatch.setitem(sys.modules, "fastembed", module)
    provider = FastEmbedProvider(_settings(tmp_path, model="custom/model"))
    assert provider.dim == 768
    with pytest.raises(EmbeddingError, match="unknown local embedding model"):
        FastEmbedProvider(_settings(tmp_path, model="nope/nope"))


def test_count_tokens_falls_back_to_the_heuristic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without a model tokenizer the heuristic counter of plan §5.6 is used."""
    module, _ = _fake_fastembed()
    monkeypatch.setitem(sys.modules, "fastembed", module)
    provider = FastEmbedProvider(_settings(tmp_path))
    assert provider.count_tokens(["abc", "", "x" * 30]) == [1, 0, 10]
    assert provider.count_tokens([]) == []


def test_count_tokens_uses_the_model_tokenizer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When the model exposes a tokenizer, counts come from it and stay at least 1."""
    module, _ = _fake_fastembed(token_counts=[0, 5])
    monkeypatch.setitem(sys.modules, "fastembed", module)
    provider = FastEmbedProvider(_settings(tmp_path))
    assert provider.count_tokens(["hello", "world"]) == [1, 5]


def test_embed_returns_normalized_float32_in_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Rows are one-hot at their input position, L2-normalized and cast to float32."""
    module, _ = _fake_fastembed()
    monkeypatch.setitem(sys.modules, "fastembed", module)
    provider = FastEmbedProvider(_settings(tmp_path))
    matrix = provider.embed(["alpha", "beta", "gamma"])
    assert matrix.shape == (3, DIM)
    assert matrix.dtype == np.float32
    for index in range(3):
        assert np.linalg.norm(matrix[index]) == pytest.approx(1.0)
        assert matrix[index][index] == pytest.approx(1.0)
        assert np.count_nonzero(matrix[index]) == 1


def test_empty_input_does_not_construct_the_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The empty input returns ``(0, dim)`` and never touches fastembed."""
    module, calls = _fake_fastembed()
    monkeypatch.setitem(sys.modules, "fastembed", module)
    provider = FastEmbedProvider(_settings(tmp_path))
    matrix = provider.embed([])
    assert matrix.shape == (0, DIM)
    assert matrix.dtype == np.float32
    assert calls == []


def test_fingerprint_is_stable_and_distinct(tmp_path: Path) -> None:
    """The fingerprint is stable and differs per model, cache dir, device and threads."""
    provider = FastEmbedProvider(_settings(tmp_path))
    assert provider.fingerprint() == provider.fingerprint()
    assert len(provider.fingerprint()) == 64
    variants = {
        FastEmbedProvider(_settings(tmp_path, model="intfloat/multilingual-e5-large")),
        FastEmbedProvider(_settings(tmp_path / "other")),
        FastEmbedProvider(_settings(tmp_path, device="cuda")),
        FastEmbedProvider(_settings(tmp_path, threads=3)),
    }
    assert len(variants | {provider}) == 5


def test_fingerprint_tracks_model_files(tmp_path: Path) -> None:
    """Cache files change the fingerprint; hidden entries and the sidecar do not."""
    cache = tmp_path / "models"
    cache.mkdir()
    provider = FastEmbedProvider(_settings(tmp_path))
    without_files = provider.fingerprint()
    model_dir = cache / "models--fake--repo" / "snapshots" / "rev1"
    model_dir.mkdir(parents=True)
    onnx = model_dir / "model_optimized.onnx"
    onnx.write_bytes(b"a" * 1000)
    with_files = provider.fingerprint()
    assert with_files != without_files
    assert with_files == provider.fingerprint()
    assert (cache / ".fastembed-fingerprint.json").is_file()
    onnx.write_bytes(b"b" * 2000)
    assert provider.fingerprint() != with_files
    before = provider.fingerprint()
    locks = cache / ".locks"
    locks.mkdir()
    (locks / "x.lock").write_bytes(b"12345")
    assert provider.fingerprint() == before


def test_onnx_digest_is_computed_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The ONNX sha256 runs once per file state; the sidecar caches it."""
    cache = tmp_path / "models"
    cache.mkdir()
    onnx = cache / "model.onnx"
    onnx.write_bytes(b"weights" * 100)
    real_sha = local_fastembed._sha256_file
    hashed: list[Path] = []

    def counting(path: Path) -> str:
        hashed.append(path)
        return real_sha(path)

    monkeypatch.setattr(local_fastembed, "_sha256_file", counting)
    provider = FastEmbedProvider(_settings(tmp_path))
    provider.fingerprint()
    provider.fingerprint()
    assert len(hashed) == 1
    (cache / ".fastembed-fingerprint.json").unlink()
    provider.fingerprint()
    assert len(hashed) == 2


def test_sidecar_write_leaves_no_temp_file(tmp_path: Path) -> None:
    """The sidecar lands atomically: after a fingerprint only the sidecar and the model remain."""
    cache = tmp_path / "models"
    cache.mkdir()
    (cache / "model.onnx").write_bytes(b"weights" * 10)
    provider = FastEmbedProvider(_settings(tmp_path))
    provider.fingerprint()
    assert [path.name for path in sorted(cache.iterdir())] == [
        ".fastembed-fingerprint.json",
        "model.onnx",
    ]


def test_embed_rejects_vectors_of_the_wrong_dim(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Embeddings whose width differs from the provider dim are refused, not returned."""
    module: Any = types.ModuleType("fastembed")

    class _WrongDimTextEmbedding:
        def __init__(self, **kwargs: Any) -> None:
            """Accept the construction keywords of the real class."""

        def embed(
            self, documents: str | Sequence[str], batch_size: int = 256, **kwargs: Any
        ) -> list[np.ndarray]:
            items = [documents] if isinstance(documents, str) else list(documents)
            return [np.ones(8, dtype=np.float32) for _ in items]

    module.TextEmbedding = _WrongDimTextEmbedding
    monkeypatch.setitem(sys.modules, "fastembed", module)
    provider = FastEmbedProvider(_settings(tmp_path))
    assert provider.dim == DIM
    with pytest.raises(EmbeddingError, match=r"\[n, 384\]"):
        provider.embed(["alpha"])


def test_embed_rejects_ragged_vectors(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Embeddings of differing lengths raise instead of forming a broken matrix."""
    module: Any = types.ModuleType("fastembed")

    class _RaggedTextEmbedding:
        def __init__(self, **kwargs: Any) -> None:
            """Accept the construction keywords of the real class."""

        def embed(
            self, documents: str | Sequence[str], batch_size: int = 256, **kwargs: Any
        ) -> list[np.ndarray]:
            items = [documents] if isinstance(documents, str) else list(documents)
            return [np.ones(4 + index, dtype=np.float32) for index in range(len(items))]

    module.TextEmbedding = _RaggedTextEmbedding
    monkeypatch.setitem(sys.modules, "fastembed", module)
    provider = FastEmbedProvider(_settings(tmp_path))
    with pytest.raises(EmbeddingError, match="inconsistent shapes"):
        provider.embed(["alpha", "beta"])


def test_close_releases_the_model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """``close()`` drops the model; the next call constructs it again."""
    module, calls = _fake_fastembed()
    monkeypatch.setitem(sys.modules, "fastembed", module)
    provider = FastEmbedProvider(_settings(tmp_path))
    provider.embed(["a"])
    assert len(calls) == 2
    provider.close()
    assert provider._model is None
    provider.embed(["b"])
    assert len(calls) == 4


@pytest.mark.network
def test_real_model_load_embed_and_throughput() -> None:
    """The real default model loads, embeds L2-normalized vectors and counts real tokens.

    Skipped unless ``DICOM_DOCS_TEST_NETWORK=1``; the model is the one cached in
    ``.cache/models`` (It0 check C4), so no 252 MB download happens on a warm cache.
    """
    provider = FastEmbedProvider(LocalEmbeddingSettings())
    assert provider.dim == DIM
    assert provider.max_tokens == 128
    texts = [f"invented throughput probe {index}" for index in range(64)]
    started = time.perf_counter()
    matrix = provider.embed(texts)
    elapsed = time.perf_counter() - started
    assert matrix.shape == (64, DIM)
    assert matrix.dtype == np.float32
    norms = np.linalg.norm(matrix, axis=1)
    assert np.all(np.abs(norms - 1.0) < 1e-5)
    assert elapsed > 0
    logging.getLogger(__name__).info("embedding throughput: %.1f texts/s", len(texts) / elapsed)
    counts = provider.count_tokens(["hello world", ""])
    assert counts[0] >= 1
    assert counts[1] == 0
    fingerprint = provider.fingerprint()
    assert fingerprint == provider.fingerprint()
    provider.close()
