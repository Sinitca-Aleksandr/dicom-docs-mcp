"""Reusable provider contract tests of plan §5.6 (iteration It7).

:func:`assert_provider_contract` checks everything an :class:`EmbeddingProvider` must offer:
the metadata attributes, a stable 64-hex fingerprint, per-text token counts and ``[n, dim]``
float32 L2-normalized embeddings, including the empty input. It8 adds its fastembed and
OpenAI-compatible factories to :data:`PROVIDER_FACTORIES` without rewriting anything here.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Final

import numpy as np
import pytest

from dicom_docs_mcp.embedding import EmbeddingProvider, FakeEmbedding

_HEX64: Final = re.compile(r"[0-9a-f]{64}")


def _fake_default() -> EmbeddingProvider:
    """Return a fake provider with the default dimension."""
    return FakeEmbedding()


def _fake_dim16_seed7() -> EmbeddingProvider:
    """Return a fake provider with dimension 16 and seed 7."""
    return FakeEmbedding(dim=16, seed=7)


def _fake_dim8() -> EmbeddingProvider:
    """Return a fake provider with dimension 8."""
    return FakeEmbedding(dim=8)


def _fake_dim1() -> EmbeddingProvider:
    """Return a fake provider with the smallest allowed dimension."""
    return FakeEmbedding(dim=1)


PROVIDER_FACTORIES: list[Callable[[], EmbeddingProvider]] = [
    _fake_default,
    _fake_dim16_seed7,
    _fake_dim8,
    _fake_dim1,
]
"""Factories of every provider under the contract; It8 extends this list."""


def assert_provider_contract(provider: EmbeddingProvider) -> None:
    """Check the full provider contract of plan §5.6; raise ``AssertionError`` on a gap."""
    assert isinstance(provider, EmbeddingProvider)
    assert provider.provider_id
    assert provider.model_name
    assert isinstance(provider.dim, int) and provider.dim >= 1
    assert provider.max_tokens is None or (
        isinstance(provider.max_tokens, int) and provider.max_tokens >= 1
    )

    fingerprint = provider.fingerprint()
    assert _HEX64.fullmatch(fingerprint), fingerprint
    assert provider.fingerprint() == fingerprint

    texts = ["first invented text", "second invented text", ""]
    counts = provider.count_tokens(texts)
    assert isinstance(counts, list)
    assert len(counts) == len(texts)
    assert all(isinstance(count, int) for count in counts)
    assert counts[0] >= 1 and counts[1] >= 1

    matrix = provider.embed(texts[:2])
    assert matrix.shape == (2, provider.dim)
    assert matrix.dtype == np.float32
    norms = np.linalg.norm(matrix, axis=1)
    assert np.all(np.abs(norms - 1.0) < 1e-5)

    single = provider.embed([""])
    assert single.shape == (1, provider.dim)
    assert single.dtype == np.float32
    assert abs(float(np.linalg.norm(single[0])) - 1.0) < 1e-5

    empty = provider.embed([])
    assert empty.shape == (0, provider.dim)
    assert empty.dtype == np.float32


@pytest.mark.parametrize("factory", PROVIDER_FACTORIES)
def test_provider_contract(factory: Callable[[], EmbeddingProvider]) -> None:
    """Every factory of :data:`PROVIDER_FACTORIES` satisfies the contract."""
    assert_provider_contract(factory())
