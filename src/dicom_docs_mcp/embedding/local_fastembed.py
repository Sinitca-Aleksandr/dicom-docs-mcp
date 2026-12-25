"""Local embeddings through fastembed (plan §5.6; iteration It8).

:class:`FastEmbedProvider` wraps ``fastembed.TextEmbedding`` behind the
:class:`dicom_docs_mcp.embedding.EmbeddingProvider` protocol. The fastembed package is
imported lazily — inside the methods that first need it, never at module import — and the
model is constructed once, on first use, with the configured ``cache_dir`` passed
explicitly (this machine's user path is non-ASCII, so the fastembed default cache is never
relied on). ``embed`` and ``count_tokens`` run under a lock: the model is used by one
thread at a time (plan §5.6).

The dimension is known without a full embed call: a small table of well-known models covers
the documented defaults, and any other model is resolved through fastembed's own registry
(``TextEmbedding.get_embedding_size``), which loads no model and touches no network.

The fingerprint hashes the provider settings plus a digest of the model cache directory:
the (file name, size) pairs of every visible file and the sha256 of every ONNX file, cached
in a small sidecar file so the large weights are hashed only once. The digest reflects the
cache at call time: a fingerprint taken before the first model download differs from the one
after it, so callers that key an index on it must read it once the model is loaded (It11).
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import os
import threading
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import MappingProxyType
from typing import Any, Final

import numpy as np

from dicom_docs_mcp.config import LocalEmbeddingSettings
from dicom_docs_mcp.embedding.base import EmbeddingError, HashTokenCounter

__all__ = ["FastEmbedProvider"]

logger = logging.getLogger(__name__)

_KNOWN_MODEL_DIMS: Final[Mapping[str, int]] = MappingProxyType(
    {
        "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2": 384,
        "intfloat/multilingual-e5-large": 1024,
        "BAAI/bge-small-en-v1.5": 384,
    }
)
"""Dimensions of the documented models, so ``dim`` needs no fastembed import for them."""

_MODEL_WINDOWS: Final[Mapping[str, int]] = MappingProxyType(
    {
        "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2": 128,
    }
)
"""Token windows of the documented models (plan §2.1); every other model reports ``None``
and ``index.chunk_max_tokens`` must then be set."""

_EMBED_BATCH_SIZE: Final = 256
"""Texts per ``fastembed.TextEmbedding.embed`` call, its own default batch size."""

_HASH_CHUNK: Final = 1024 * 1024
"""Bytes read per step when hashing a model file."""

_SIDECAR_NAME: Final = ".fastembed-fingerprint.json"
"""File under the model cache that caches the ONNX digests; hidden, so the walk skips it."""


class FastEmbedProvider:
    """Embedding provider backed by a local fastembed ONNX model (plan §5.6)."""

    __slots__ = (
        "dim",
        "max_tokens",
        "model_name",
        "provider_id",
        "_counter",
        "_lock",
        "_model",
        "_settings",
    )

    provider_id: str
    """Stable provider id: ``"local-fastembed"``."""

    model_name: str
    """The configured fastembed model name."""

    dim: int
    """Vector dimension: the known-model table first, then fastembed's registry."""

    max_tokens: int | None
    """Token window when the model is documented (128 for the default model), else ``None``."""

    _settings: LocalEmbeddingSettings
    _counter: HashTokenCounter
    _lock: threading.RLock
    _model: Any

    def __init__(self, settings: LocalEmbeddingSettings) -> None:
        """Store ``settings`` and resolve the model dimension without loading the model."""
        self.provider_id = "local-fastembed"
        self.model_name = settings.model
        self.max_tokens = _MODEL_WINDOWS.get(settings.model)
        self.dim = self._resolve_dim()
        self._settings = settings
        self._counter = HashTokenCounter()
        self._lock = threading.RLock()
        self._model = None

    def fingerprint(self) -> str:
        """Return the sha256 of the provider settings and of the model cache digest."""
        digest = _model_files_digest(self._settings.cache_dir)
        payload = "|".join(
            (
                self.provider_id,
                self.model_name,
                str(self.dim),
                self._settings.cache_dir,
                self._settings.device,
                str(self._settings.threads),
                digest,
            )
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def count_tokens(self, texts: Sequence[str]) -> list[int]:
        """Return one token count per text, through the model tokenizer when fastembed
        exposes one and through the heuristic counter of plan §5.6 otherwise."""
        items = list(texts)
        if not items:
            return []
        with self._lock:
            tokenizer = self._tokenizer_of(self._ensure_model())
        if tokenizer is None:
            return self._counter.count_tokens(items)
        encodings = tokenizer.encode_batch(items)
        if len(encodings) != len(items):
            raise EmbeddingError(
                f"the model tokenizer returned {len(encodings)} encodings for {len(items)} texts"
            )
        return [
            max(1, sum(encoding.attention_mask)) if text else 0
            for text, encoding in zip(items, encodings, strict=True)
        ]

    def embed(self, texts: Sequence[str]) -> np.typing.NDArray[np.float32]:
        """Return the ``[n, dim]`` float32 L2-normalized embeddings of ``texts``."""
        items = list(texts)
        if not items:
            return np.zeros((0, self.dim), dtype=np.float32)
        with self._lock:
            model = self._ensure_model()
            vectors = list(model.embed(items, batch_size=_EMBED_BATCH_SIZE))
        if len(vectors) != len(items):
            raise EmbeddingError(
                f"fastembed returned {len(vectors)} embeddings for {len(items)} texts"
            )
        try:
            matrix = np.asarray(vectors, dtype=np.float32)
        except ValueError as exc:
            raise EmbeddingError(
                f"fastembed returned embeddings of inconsistent shapes: {exc}"
            ) from exc
        if len(matrix.shape) != 2 or matrix.shape[1] != self.dim:
            raise EmbeddingError(
                f"fastembed returned embeddings of shape {matrix.shape}, expected [n, "
                f"{self.dim}] for model {self.model_name!r}; the model registry and the "
                "model disagree, check embedding.local.model"
            )
        return _l2_normalize(matrix)

    def close(self) -> None:
        """Drop the loaded model.

        fastembed 0.10.0 offers no explicit release, so the reference is dropped and the
        ONNX session is freed when it is garbage-collected. This is not part of
        ``EmbeddingProvider``; callers may call it on shutdown.
        """
        with self._lock:
            self._model = None

    def _resolve_dim(self) -> int:
        """Return the model dimension: the known table first, then fastembed's registry.

        The registry lookup (``TextEmbedding.get_embedding_size``) is a local dictionary
        walk: it loads no model and makes no network call. A model fastembed does not list
        raises :class:`EmbeddingError` with an actionable message.
        """
        for name, dim in _KNOWN_MODEL_DIMS.items():
            if name == self.model_name or name.lower() == self.model_name.lower():
                return dim
        try:
            import fastembed
        except ImportError as exc:
            raise EmbeddingError(
                f"the dimension of the local embedding model {self.model_name!r} is unknown "
                f"and fastembed cannot be imported ({exc}); install fastembed or choose a "
                "model of the known table"
            ) from exc
        try:
            return fastembed.TextEmbedding.get_embedding_size(self.model_name)
        except ValueError as exc:
            raise EmbeddingError(
                f"unknown local embedding model {self.model_name!r}: fastembed does not "
                "list it; set embedding.local.model to a model fastembed supports"
            ) from exc

    def _ensure_model(self) -> Any:
        """Construct the fastembed model once, with the configured cache and device.

        ``lazy_load=True`` defers the ONNX session; fastembed still resolves (and downloads
        if needed) the model files into ``cache_dir`` at construction. ``device="auto"``
        omits ``cuda`` so fastembed's own ``Device.AUTO`` default applies — passing ``None``
        would pin the session to the CPU in 0.10.0.
        """
        with self._lock:
            if self._model is None:
                import fastembed

                kwargs: dict[str, Any] = {
                    "model_name": self.model_name,
                    "cache_dir": str(self._settings.cache_dir),
                    "threads": self._settings.threads or None,
                    "lazy_load": True,
                }
                if self._settings.device == "cpu":
                    kwargs["cuda"] = False
                elif self._settings.device == "cuda":
                    kwargs["cuda"] = True
                self._model = fastembed.TextEmbedding(**kwargs)
                logger.info(
                    "the local embedding model %s is ready in %s",
                    self.model_name,
                    self._settings.cache_dir,
                )
            return self._model

    def _tokenizer_of(self, model: Any) -> Any:
        """Return the model's tokenizer for per-text counts, or ``None`` when fastembed
        exposes none.

        fastembed 0.10.0 counts tokens only as a sum through ``TextEmbedding.token_count``;
        per-text counts go through the inner model's tokenizer, loaded with its own
        ``_ensure_tokenizer`` when the model was built with ``lazy_load=True``.
        """
        inner = getattr(model, "model", None)
        if inner is None:
            return None
        tokenizer = getattr(inner, "tokenizer", None)
        if tokenizer is None:
            ensure = getattr(inner, "_ensure_tokenizer", None)
            if callable(ensure):
                ensure()
                tokenizer = getattr(inner, "tokenizer", None)
        if tokenizer is not None and hasattr(tokenizer, "encode_batch"):
            return tokenizer
        return None


def _l2_normalize(matrix: np.typing.NDArray[np.float32]) -> np.typing.NDArray[np.float32]:
    """Divide every row by its norm; zero-norm rows stay zero."""
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    safe = np.where(norms > 0.0, norms, 1.0)
    return (matrix / safe).astype(np.float32, copy=False)


def _model_files_digest(cache_dir: str) -> str:
    """Digest of the model cache: the (name, size) pairs of the visible files plus the
    sha256 of every ONNX file, cached in a sidecar so large weights are hashed once.

    Hidden entries (the sidecar itself, ``.locks``, ``CACHEDIR.TAG``) are skipped so that
    download bookkeeping never changes the fingerprint of an unchanged model.
    """
    cache = Path(cache_dir)
    if not cache.is_dir():
        return "no-model-files"
    sidecar = cache / _SIDECAR_NAME
    cached = _read_sidecar(sidecar)
    updated = False
    pairs: list[str] = []
    onnx: list[str] = []
    for path in sorted(cache.rglob("*")):
        if not path.is_file():
            continue
        relative = path.relative_to(cache).as_posix()
        if relative == _SIDECAR_NAME or relative.split("/", 1)[0].startswith("."):
            continue
        stat = path.stat()
        pairs.append(f"{relative}:{stat.st_size}")
        if relative.lower().endswith(".onnx"):
            entry = cached.get(relative)
            if (
                isinstance(entry, dict)
                and entry.get("size") == stat.st_size
                and entry.get("mtime") == stat.st_mtime
            ):
                onnx.append(f"{relative}:{entry.get('sha256')}")
            else:
                digest = _sha256_file(path)
                cached[relative] = {
                    "size": stat.st_size,
                    "mtime": stat.st_mtime,
                    "sha256": digest,
                }
                onnx.append(f"{relative}:{digest}")
                updated = True
    if updated:
        _write_sidecar(sidecar, cached)
    pair_digest = hashlib.sha256("\n".join(sorted(pairs)).encode("utf-8")).hexdigest()
    onnx_digest = hashlib.sha256("\n".join(sorted(onnx)).encode("utf-8")).hexdigest()
    return f"{pair_digest}.{onnx_digest}"


def _sha256_file(path: Path) -> str:
    """Return the sha256 hex digest of a file, read in 1 MiB chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(_HASH_CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def _read_sidecar(path: Path) -> dict[str, Any]:
    """Return the cached ONNX digests, or an empty mapping when the sidecar is unusable.

    The sidecar is a cache, not a contract: an absent or broken file only costs the next
    fingerprint the time to hash the ONNX files again.
    """
    if not path.is_file():
        return {}
    try:
        data: Any = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        logger.warning(
            "the model fingerprint sidecar %s cannot be read (%s); the ONNX digests are recomputed",
            path,
            exc,
        )
        return {}
    return data if isinstance(data, dict) else {}


def _write_sidecar(path: Path, data: dict[str, Any]) -> None:
    """Write the cached ONNX digests atomically (temp file then replace).

    A failure only costs the next fingerprint its cache; the temp file never survives, so
    the digest walk (which skips hidden entries) is unaffected.
    """
    tmp = path.with_name(f"{path.name}.tmp")
    try:
        with tmp.open("w", encoding="utf-8") as handle:
            handle.write(json.dumps(data))
        os.replace(tmp, path)
    except OSError as exc:
        logger.warning(
            "the model fingerprint sidecar %s cannot be written (%s); the ONNX digests are "
            "recomputed",
            path,
            exc,
        )
        with contextlib.suppress(OSError):
            tmp.unlink(missing_ok=True)
