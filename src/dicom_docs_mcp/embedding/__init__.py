"""Embedding providers of dicom-docs-mcp (plan §5.6).

The :class:`EmbeddingProvider` protocol is what every provider offers: a fingerprint, a token
counter and batched L2-normalized ``[n, dim]`` float32 embeddings. :class:`HashTokenCounter`
is the heuristic token counter of plan §5.6; :class:`FakeEmbedding` is the deterministic
provider for tests and CLI debugging; :class:`EmbeddingError` carries the details of a failed
call. :class:`FastEmbedProvider` runs a local ONNX model through fastembed,
:class:`OpenAICompatibleProvider` calls an OpenAI-compatible ``/embeddings`` endpoint, and
:func:`create_provider` builds the one the settings select.
"""

from __future__ import annotations

from dicom_docs_mcp.embedding.base import EmbeddingError, EmbeddingProvider, HashTokenCounter
from dicom_docs_mcp.embedding.factory import create_provider
from dicom_docs_mcp.embedding.fake import FakeEmbedding
from dicom_docs_mcp.embedding.local_fastembed import FastEmbedProvider
from dicom_docs_mcp.embedding.openai_compatible import OpenAICompatibleProvider

__all__ = [
    "EmbeddingError",
    "EmbeddingProvider",
    "FakeEmbedding",
    "FastEmbedProvider",
    "HashTokenCounter",
    "OpenAICompatibleProvider",
    "create_provider",
]
