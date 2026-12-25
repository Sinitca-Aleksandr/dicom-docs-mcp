"""Unit tests of the fake embedding provider (plan §5.6; iteration It7).

The provider is deterministic: the same text always gives the same vector and different texts
different ones, so the tests can compare vectors exactly.
"""

from __future__ import annotations

from typing import Final

import numpy as np
import pytest

from dicom_docs_mcp.embedding import FakeEmbedding

DIM: Final = 32


def test_metadata() -> None:
    """The fake provider identifies itself as ``fake`` with an unknown token window."""
    provider = FakeEmbedding()
    assert provider.provider_id == "fake"
    assert provider.model_name == f"fake-{DIM}"
    assert provider.dim == DIM
    assert provider.max_tokens is None
    assert FakeEmbedding(dim=8).model_name == "fake-8"


def test_dim_below_one_is_rejected() -> None:
    """A dimension below 1 raises ``ValueError``."""
    with pytest.raises(ValueError):
        FakeEmbedding(dim=0)


def test_embed_is_deterministic() -> None:
    """Two instances give the same vectors for the same texts."""
    texts = ["first invented text", "second invented text with more words"]
    first = FakeEmbedding().embed(texts)
    second = FakeEmbedding().embed(texts)
    assert np.array_equal(first, second)
    assert np.array_equal(first, FakeEmbedding().embed(texts))


def test_embed_gives_different_texts_different_vectors() -> None:
    """Distinct texts give distinct rows."""
    matrix = FakeEmbedding().embed(["alpha", "beta", "gamma delta", "gamma"])
    assert matrix.shape == (4, DIM)
    rows = [tuple(row) for row in matrix]
    assert len(set(rows)) == 4


def test_embed_shape_and_dtype() -> None:
    """``embed`` returns ``[n, dim]`` float32, including the empty input."""
    provider = FakeEmbedding(dim=16)
    assert provider.embed(["one", "two", "three"]).shape == (3, 16)
    assert provider.embed(["one"]).dtype == np.float32
    assert provider.embed([]).shape == (0, 16)


def test_count_tokens_is_one_int_per_text() -> None:
    """``count_tokens`` returns one int per text and at least 1 for a non-empty text."""
    counts = FakeEmbedding().count_tokens(["a b c", "", "x" * 30])
    assert counts == [1, 0, 10]


def test_fingerprint_is_stable_and_distinct_per_dim_and_seed() -> None:
    """The fingerprint is stable and differs across dimensions and seeds."""
    provider = FakeEmbedding()
    assert provider.fingerprint() == provider.fingerprint()
    fingerprints = {
        FakeEmbedding(dim=32, seed=0).fingerprint(),
        FakeEmbedding(dim=32, seed=1).fingerprint(),
        FakeEmbedding(dim=64, seed=0).fingerprint(),
        FakeEmbedding(dim=8, seed=7).fingerprint(),
    }
    assert len(fingerprints) == 4


def test_seed_changes_the_vectors() -> None:
    """The same text gives different vectors under different seeds."""
    text = "an invented sentence"
    first = FakeEmbedding(seed=0).embed([text])
    second = FakeEmbedding(seed=1).embed([text])
    assert not np.array_equal(first, second)
