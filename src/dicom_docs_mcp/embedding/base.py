"""The embedding provider contract of dicom-docs-mcp (plan §5.6; iteration It7).

:class:`EmbeddingProvider` is the protocol every provider satisfies — the fake provider of
:mod:`dicom_docs_mcp.embedding.fake`, the local fastembed provider and the OpenAI-compatible
provider of It8. :class:`HashTokenCounter` is the heuristic token counter of plan §5.6
(one token per three characters) that stands in until a provider brings its own tokenizer;
it also satisfies :class:`dicom_docs_mcp.index.chunker.TokenCounter` structurally.
:class:`EmbeddingError` carries the details of a failed embedding call, and
:func:`l2_normalize` is the shared row-normalization helper every provider applies to the
vectors it returns.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Final, Protocol, runtime_checkable

import numpy as np

__all__ = ["EmbeddingError", "EmbeddingProvider", "HashTokenCounter", "l2_normalize"]

_CHARS_PER_TOKEN: Final = 3
"""Characters per token of the heuristic counter of plan §5.6."""

_MAX_BODY_EXCERPT: Final = 200
"""Longest response body excerpt :class:`EmbeddingError` keeps."""


@runtime_checkable
class EmbeddingProvider(Protocol):
    """What every embedding provider offers (plan §5.6)."""

    provider_id: str
    """Stable id: ``"local-fastembed"``, ``"openai-compatible"`` or ``"fake"``."""

    model_name: str
    """Model name or id behind the provider."""

    dim: int
    """Dimension of the vectors :meth:`embed` returns."""

    max_tokens: int | None
    """Token window of the model; ``None`` when unknown, then ``index.chunk_max_tokens``
    must be set."""

    def fingerprint(self) -> str:
        """Return a sha256 hex digest that identifies the provider configuration."""
        ...

    def count_tokens(self, texts: Sequence[str]) -> list[int]:
        """Return one token count per text, in the order of ``texts``."""
        ...

    def embed(self, texts: Sequence[str]) -> np.typing.NDArray[np.float32]:
        """Return the ``[n, dim]`` float32 L2-normalized embeddings of ``texts``."""
        ...


class HashTokenCounter:
    """Heuristic token counter of plan §5.6: one token per three characters.

    A non-empty text counts at least one token. The counter is stateless and satisfies
    :class:`dicom_docs_mcp.index.chunker.TokenCounter` structurally.
    """

    __slots__ = ()

    def count_tokens(self, texts: Sequence[str]) -> list[int]:
        """Return ``max(1, len(text) // 3)`` per non-empty text and ``0`` for an empty one."""
        return [max(1, len(text) // _CHARS_PER_TOKEN) if text else 0 for text in texts]


class EmbeddingError(ValueError):
    """Raised when an embedding provider fails; ``str()`` is the actionable message.

    It carries the HTTP ``status`` and ``request_id`` of a remote failure when there is one
    and an excerpt of the response ``body`` of at most 200 characters, so a caller can act
    on the failure without the whole body.
    """

    status: int | None
    """HTTP status of the failed response; ``None`` without one."""

    body_excerpt: str
    """At most 200 characters of the response body."""

    request_id: str | None
    """Request id of the failed response; ``None`` without one."""

    def __init__(
        self,
        message: str,
        *,
        status: int | None = None,
        body_excerpt: str = "",
        request_id: str | None = None,
    ) -> None:
        """Store the message and the failure details, trimming ``body_excerpt`` to 200 chars."""
        super().__init__(message)
        self.status = status
        self.body_excerpt = body_excerpt[:_MAX_BODY_EXCERPT]
        self.request_id = request_id


def l2_normalize(vectors: np.typing.NDArray[np.float32]) -> np.typing.NDArray[np.float32]:
    """Return ``vectors`` with every row divided by its norm; zero-norm rows stay zero."""
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    safe = np.where(norms > 0.0, norms, 1.0)
    return (vectors / safe).astype(np.float32, copy=False)
