"""Embedding providers of dicom-docs-mcp (plan §5.6).

The :class:`EmbeddingProvider` protocol is what every provider offers: a fingerprint, a token
counter and batched L2-normalized ``[n, dim]`` float32 embeddings. :class:`HashTokenCounter`
is the heuristic token counter of plan §5.6; :class:`FakeEmbedding` is the deterministic
provider for tests and CLI debugging; :class:`EmbeddingError` carries the details of a failed
call. The local fastembed and OpenAI-compatible providers of It8 complete the package.
"""

from __future__ import annotations

from dicom_docs_mcp.embedding.base import EmbeddingError, EmbeddingProvider, HashTokenCounter
from dicom_docs_mcp.embedding.fake import FakeEmbedding

__all__ = [
    "EmbeddingError",
    "EmbeddingProvider",
    "FakeEmbedding",
    "HashTokenCounter",
]
