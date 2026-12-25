"""Deterministic fake embedding provider for tests and CLI debugging (plan §5.6; iteration It7).

Every whitespace token of a text becomes a fixed pseudo-random vector derived from the sha256
of the seed and the token; the vector of a text is the sum of its token vectors, L2-normalized
to float32. The same text always gives the same vector and different texts different ones, so
tests and debug commands can exercise retrieval without a model.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence

import numpy as np

from dicom_docs_mcp.embedding.base import HashTokenCounter

__all__ = ["FakeEmbedding"]


class FakeEmbedding:
    """Provider that maps every text to a deterministic pseudo-embedding of ``dim`` values."""

    __slots__ = ("dim", "max_tokens", "model_name", "provider_id", "seed", "_counter")

    provider_id: str
    """Stable provider id: ``"fake"``."""

    model_name: str
    """Model name: ``"fake-<dim>"``."""

    dim: int
    """Dimension of the vectors :meth:`embed` returns; at least 1."""

    max_tokens: int | None
    """Token window: ``None`` (unknown)."""

    seed: int
    """Seed mixed into the vector of every distinct token."""

    _counter: HashTokenCounter

    def __init__(self, dim: int = 32, seed: int = 0) -> None:
        """Store ``dim`` and ``seed``; raise ``ValueError`` when ``dim`` is below 1."""
        if isinstance(dim, bool) or not isinstance(dim, int) or dim < 1:
            raise ValueError(f"FakeEmbedding dim must be an integer of at least 1, got {dim!r}")
        self.provider_id = "fake"
        self.model_name = f"fake-{dim}"
        self.dim = dim
        self.max_tokens = None
        self.seed = seed
        self._counter = HashTokenCounter()

    def fingerprint(self) -> str:
        """Return the sha256 of provider id, model name, dim and seed as 64 hex digits."""
        payload = f"{self.provider_id}|{self.model_name}|{self.dim}|{self.seed}"
        return hashlib.sha256(payload.encode()).hexdigest()

    def count_tokens(self, texts: Sequence[str]) -> list[int]:
        """Return the heuristic token counts of plan §5.6 for ``texts``."""
        return self._counter.count_tokens(texts)

    def embed(self, texts: Sequence[str]) -> np.typing.NDArray[np.float32]:
        """Return the ``[n, dim]`` float32 L2-normalized pseudo-embeddings of ``texts``."""
        matrix = np.zeros((len(texts), self.dim), dtype=np.float32)
        for index, text in enumerate(texts):
            matrix[index] = self._embed_text(text)
        return matrix

    def _embed_text(self, text: str) -> np.typing.NDArray[np.float32]:
        tokens = text.split() or [text]
        total = np.zeros(self.dim, dtype=np.float64)
        for token in tokens:
            total += self._token_vector(token)
        norm = float(np.linalg.norm(total))
        if norm > 0.0:
            total /= norm
        else:
            total[0] = 1.0
        return total.astype(np.float32)

    def _token_vector(self, token: str) -> np.ndarray:
        digest = hashlib.sha256(f"{self.seed}\x00{token}".encode()).digest()
        generator = np.random.default_rng(int.from_bytes(digest[:8], "little"))
        return generator.standard_normal(self.dim)
