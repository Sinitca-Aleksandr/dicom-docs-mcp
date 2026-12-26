"""Reusable provider contract tests of plan §5.6 (iteration It7, extended in It8).

:func:`assert_provider_contract` checks everything an :class:`EmbeddingProvider` must offer:
the metadata attributes, a stable 64-hex fingerprint, per-text token counts and ``[n, dim]``
float32 L2-normalized embeddings, including the empty input. It8 adds the local fastembed
provider (with a fake ``fastembed`` module) and the OpenAI-compatible provider (answered by
respx) to :data:`PROVIDER_FACTORIES`, so the contract runs for all three providers without
network access.
"""

from __future__ import annotations

import contextlib
import json
import re
import sys
import tempfile
import types
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Any, Final

import httpx
import numpy as np
import pytest
import respx
from pydantic import SecretStr

from dicom_docs_mcp.config import LocalEmbeddingSettings, OpenAICompatibleSettings
from dicom_docs_mcp.constants import DEFAULT_LOCAL_EMBEDDING_MODEL
from dicom_docs_mcp.embedding import (
    EmbeddingProvider,
    FakeEmbedding,
    FastEmbedProvider,
    OpenAICompatibleProvider,
)

_HEX64: Final = re.compile(r"[0-9a-f]{64}")

_REMOTE_BASE_URL: Final = "https://emb-contract.example.com/v1"
_REMOTE_DIM: Final = 16
_CONTRACT_CACHE: Final = Path(tempfile.gettempdir()) / "dicom-docs-mcp-contract-models"
"""A cache directory that does not exist, so the local fingerprint stays fast and stable."""


def _unit_response(request: httpx.Request) -> httpx.Response:
    """Return one unit vector per requested input, in the shape of an embeddings response."""
    payload: Any = json.loads(request.content)
    inputs = payload["input"]
    count = len(inputs) if isinstance(inputs, list) else 1
    data = []
    for index in range(count):
        vector = [0.0] * _REMOTE_DIM
        vector[index % _REMOTE_DIM] = 1.0
        data.append({"index": index, "object": "embedding", "embedding": vector})
    return httpx.Response(200, json={"object": "list", "data": data, "model": "contract-model"})


respx.post(f"{_REMOTE_BASE_URL}/embeddings").mock(side_effect=_unit_response)
"""The embeddings endpoint of the contract remote provider, registered on the global router."""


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


class _ContractFakeTextEmbedding:
    """A ``fastembed.TextEmbedding`` stand-in returning all-ones float64 rows.

    The provider L2-normalizes them, so the contract's norm check is meaningful.
    """

    def __init__(self, **kwargs: Any) -> None:
        """Accept and ignore the construction keywords of the real class."""

    def embed(
        self, documents: str | Sequence[str], batch_size: int = 256, **kwargs: Any
    ) -> list[np.ndarray]:
        """Return one all-ones vector per document."""
        items = [documents] if isinstance(documents, str) else list(documents)
        return [np.ones(384, dtype=np.float64) for _ in items]


@contextlib.contextmanager
def _fake_fastembed_module() -> Iterator[None]:
    """Install a fake ``fastembed`` module for the duration of the block."""
    module: Any = types.ModuleType("fastembed")
    module.TextEmbedding = _ContractFakeTextEmbedding
    original = sys.modules.get("fastembed")
    sys.modules["fastembed"] = module
    try:
        yield
    finally:
        if original is None:
            del sys.modules["fastembed"]
        else:
            sys.modules["fastembed"] = original


def _local_fastembed_provider() -> EmbeddingProvider:
    """Return the local provider with a fake fastembed model constructed once."""
    settings = LocalEmbeddingSettings(
        model=DEFAULT_LOCAL_EMBEDDING_MODEL, cache_dir=str(_CONTRACT_CACHE)
    )
    provider = FastEmbedProvider(settings)
    with _fake_fastembed_module():
        provider.embed(["contract warm-up"])
    return provider


def _openai_compatible_provider() -> EmbeddingProvider:
    """Return the remote provider whose endpoint respx answers with unit vectors."""
    settings = OpenAICompatibleSettings(
        base_url=_REMOTE_BASE_URL,
        model="contract-model",
        api_key=SecretStr("contract-key"),
        dimensions=_REMOTE_DIM,
    )
    return OpenAICompatibleProvider(settings)


PROVIDER_FACTORIES: list[Callable[[], EmbeddingProvider]] = [
    _fake_default,
    _fake_dim16_seed7,
    _fake_dim8,
    _fake_dim1,
    _local_fastembed_provider,
    _openai_compatible_provider,
]
"""Factories of every provider under the contract (fake, local, remote)."""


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


@respx.mock
@pytest.mark.parametrize("factory", PROVIDER_FACTORIES)
def test_provider_contract(factory: Callable[[], EmbeddingProvider]) -> None:
    """Every factory of :data:`PROVIDER_FACTORIES` satisfies the contract."""
    assert_provider_contract(factory())
