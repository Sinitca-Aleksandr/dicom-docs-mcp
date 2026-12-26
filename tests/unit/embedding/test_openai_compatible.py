"""Unit tests of the OpenAI-compatible embedding provider (plan §5.6; iteration It8).

Every HTTP call is answered by respx, so no test touches the network, and the provider takes
the sleep callable and the monotonic clock as constructor arguments, so no test waits for
real time either.
"""

from __future__ import annotations

import hashlib
import json
import logging
import threading
import time
from collections.abc import Sequence
from typing import Any, Final

import httpx
import numpy as np
import pytest
import respx
from pydantic import SecretStr

from dicom_docs_mcp.config import OpenAICompatibleSettings
from dicom_docs_mcp.embedding import EmbeddingError, OpenAICompatibleProvider

BASE_URL: Final = "https://emb.test.example.com/v1"
ENDPOINT: Final = f"{BASE_URL}/embeddings"
DIM: Final = 4
API_KEY: Final = "sk-invented-test-key"


class _Clock:
    """A monotonic clock returning the given values, repeating the last one once exhausted."""

    def __init__(self, *values: float) -> None:
        self._values = list(values) or [0.0]
        self.calls = 0

    def __call__(self) -> float:
        self.calls += 1
        return self._values[min(self.calls - 1, len(self._values) - 1)]


def _settings(**overrides: Any) -> OpenAICompatibleSettings:
    """Return the remote settings under test with ``overrides`` applied."""
    values: dict[str, Any] = {
        "base_url": BASE_URL,
        "model": "test-embedding",
        "api_key": SecretStr(API_KEY),
        "dimensions": DIM,
    }
    values.update(overrides)
    return OpenAICompatibleSettings(**values)


def _provider(
    sleeps: list[float],
    settings: OpenAICompatibleSettings,
    *,
    max_retries: int = 5,
    timeout_seconds: float = 120.0,
    clock: _Clock | None = None,
) -> OpenAICompatibleProvider:
    """Return a provider that records its sleeps and never waits for real time."""
    return OpenAICompatibleProvider(
        settings,
        max_retries=max_retries,
        timeout_seconds=timeout_seconds,
        sleep=sleeps.append,
        monotonic=clock if clock is not None else _Clock(0.0),
    )


def _row_vector(text: str, dim: int) -> list[float]:
    """Return a deterministic pseudo-vector unique per text; the raised first component keeps
    every row away from zero, so L2 normalization stays informative."""
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    vector = [float(digest[index % len(digest)]) for index in range(dim)]
    vector[0] += 256.0
    return vector


def _expected_matrix(texts: Sequence[str]) -> np.typing.NDArray[np.float32]:
    """Return the L2-normalized ``_row_vector`` rows of ``texts``, in input order."""
    rows = np.asarray([_row_vector(text, DIM) for text in texts], dtype=np.float32)
    norms = np.linalg.norm(rows, axis=1, keepdims=True)
    return (rows / norms).astype(np.float32)


def _success(request: httpx.Request, dim: int = DIM) -> httpx.Response:
    """Return a 200 response with one globally-unique vector per requested input."""
    payload: Any = json.loads(request.content)
    raw = payload["input"]
    inputs: list[str] = raw if isinstance(raw, list) else [raw]
    data = [
        {"index": index, "object": "embedding", "embedding": _row_vector(text, dim)}
        for index, text in enumerate(inputs)
    ]
    return httpx.Response(200, json={"object": "list", "data": data, "model": "test-embedding"})


def _mock(respx_mock: respx.MockRouter, side_effect: Any = None, **response: Any) -> respx.Route:
    """Register the embeddings endpoint on ``respx_mock`` with a side effect or a fixed reply."""
    if side_effect is not None:
        return respx_mock.post(ENDPOINT).mock(side_effect=side_effect)
    return respx_mock.post(ENDPOINT).mock(**response)


def test_embed_batches_by_size(respx_mock: respx.MockRouter) -> None:
    """Texts are split by ``max_batch_size`` and the rows come back in input order."""
    sleeps: list[float] = []
    route = _mock(respx_mock, side_effect=_success)
    provider = _provider(sleeps, _settings(max_batch_size=2, max_batch_tokens=1000))
    texts = [f"text number {index}" for index in range(5)]
    matrix = provider.embed(texts)
    assert matrix.shape == (5, DIM)
    assert len(route.calls) == 3
    for call in route.calls:
        payload: Any = json.loads(call.request.content)
        assert len(payload["input"]) <= 2
    assert len({tuple(_row_vector(text, DIM)) for text in texts}) == len(texts)
    assert np.allclose(matrix, _expected_matrix(texts))


def test_embed_batches_by_tokens(respx_mock: respx.MockRouter) -> None:
    """Texts are split by ``max_batch_tokens`` and the rows come back in input order."""
    sleeps: list[float] = []
    route = _mock(respx_mock, side_effect=_success)
    provider = _provider(sleeps, _settings(max_batch_size=100, max_batch_tokens=1000))
    texts = ["x" * 1498 + str(index) for index in range(5)]
    matrix = provider.embed(texts)
    assert matrix.shape == (5, DIM)
    assert len(route.calls) == 3
    for call in route.calls:
        payload: Any = json.loads(call.request.content)
        tokens = sum(max(1, len(text) // 3) for text in payload["input"])
        assert tokens <= 1000
    assert len({tuple(_row_vector(text, DIM)) for text in texts}) == len(texts)
    assert np.allclose(matrix, _expected_matrix(texts))


def test_single_text_over_the_token_budget_goes_alone(respx_mock: respx.MockRouter) -> None:
    """One text always forms its own batch, even when it exceeds the token budget."""
    sleeps: list[float] = []
    route = _mock(respx_mock, side_effect=_success)
    provider = _provider(sleeps, _settings(max_batch_size=100, max_batch_tokens=1000))
    matrix = provider.embed(["x" * 6000])
    assert matrix.shape == (1, DIM)
    assert len(route.calls) == 1
    payload: Any = json.loads(route.calls[0].request.content)
    assert len(payload["input"]) == 1


def test_429_with_retry_after_is_retried_then_succeeds(respx_mock: respx.MockRouter) -> None:
    """A 429 honouring ``Retry-After`` is waited out and the next attempt succeeds."""
    sleeps: list[float] = []
    state = {"calls": 0}

    def side_effect(request: httpx.Request) -> httpx.Response:
        state["calls"] += 1
        if state["calls"] == 1:
            return httpx.Response(
                429, headers={"Retry-After": "7"}, json={"error": {"message": "slow down"}}
            )
        return _success(request)

    _mock(respx_mock, side_effect=side_effect)
    provider = _provider(sleeps, _settings())
    matrix = provider.embed(["hello"])
    assert state["calls"] == 2
    assert sleeps == [7.0]
    assert matrix.shape == (1, DIM)


def test_429_without_retry_after_uses_the_default_backoff(respx_mock: respx.MockRouter) -> None:
    """A 429 without ``Retry-After`` waits the jittered exponential backoff."""
    sleeps: list[float] = []
    state = {"calls": 0}

    def side_effect(request: httpx.Request) -> httpx.Response:
        state["calls"] += 1
        if state["calls"] == 1:
            return httpx.Response(429, json={"error": {"message": "slow down"}})
        return _success(request)

    _mock(respx_mock, side_effect=side_effect)
    provider = _provider(sleeps, _settings())
    provider.embed(["hello"])
    assert len(sleeps) == 1
    assert 0.5 <= sleeps[0] <= 1.0


def test_429_retry_after_is_capped(respx_mock: respx.MockRouter) -> None:
    """A huge ``Retry-After`` is capped so the provider never blocks for that long."""
    sleeps: list[float] = []
    state = {"calls": 0}

    def side_effect(request: httpx.Request) -> httpx.Response:
        state["calls"] += 1
        if state["calls"] == 1:
            return httpx.Response(
                429, headers={"Retry-After": "3600"}, json={"error": {"message": "slow down"}}
            )
        return _success(request)

    _mock(respx_mock, side_effect=side_effect)
    provider = _provider(sleeps, _settings())
    matrix = provider.embed(["hello"])
    assert state["calls"] == 2
    assert sleeps == [60.0]
    assert matrix.shape == (1, DIM)


def test_5xx_is_retried_until_max_retries_then_raises(respx_mock: respx.MockRouter) -> None:
    """A 5xx is retried up to ``max_retries`` times and then raises with status and excerpt."""
    sleeps: list[float] = []
    clock = _Clock(0.0, 12.5)
    route = _mock(
        respx_mock,
        side_effect=lambda request: httpx.Response(
            503, json={"error": {"message": "upstream exploded"}}
        ),
    )
    provider = _provider(sleeps, _settings(), max_retries=2, clock=clock)
    with pytest.raises(EmbeddingError) as exc_info:
        provider.embed(["hello"])
    assert len(route.calls) == 3
    error = exc_info.value
    assert error.status == 503
    assert "upstream exploded" in error.body_excerpt
    assert len(sleeps) == 2
    assert 0.5 <= sleeps[0] <= 1.0
    assert 1.0 <= sleeps[1] <= 2.0
    assert "12.5" in str(error)


def test_5xx_recovers_on_a_later_attempt(respx_mock: respx.MockRouter) -> None:
    """Two 5xx followed by a 200 return the embeddings after two recorded backoffs."""
    sleeps: list[float] = []
    state = {"calls": 0}

    def side_effect(request: httpx.Request) -> httpx.Response:
        state["calls"] += 1
        if state["calls"] <= 2:
            return httpx.Response(503, json={"error": {"message": "flaky upstream"}})
        return _success(request)

    _mock(respx_mock, side_effect=side_effect)
    provider = _provider(sleeps, _settings())
    matrix = provider.embed(["hello"])
    assert state["calls"] == 3
    assert len(sleeps) == 2
    assert matrix.shape == (1, DIM)


def test_timeout_raises_without_retrying(respx_mock: respx.MockRouter) -> None:
    """A timeout is not retried and raises an ``EmbeddingError`` without a status."""

    def side_effect(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("read timed out")

    route = _mock(respx_mock, side_effect=side_effect)
    provider = _provider([], _settings())
    with pytest.raises(EmbeddingError) as exc_info:
        provider.embed(["hello"])
    assert len(route.calls) == 1
    assert exc_info.value.status is None
    assert "timed out" in str(exc_info.value)


def test_connection_error_is_retried_then_raises(respx_mock: respx.MockRouter) -> None:
    """Connection errors are retried; exhausted retries raise without a status."""

    def side_effect(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused")

    route = _mock(respx_mock, side_effect=side_effect)
    sleeps: list[float] = []
    provider = _provider(sleeps, _settings(), max_retries=1)
    with pytest.raises(EmbeddingError) as exc_info:
        provider.embed(["hello"])
    assert len(route.calls) == 2
    assert len(sleeps) == 1
    assert exc_info.value.status is None
    assert "transport error" in str(exc_info.value)


def test_protocol_error_is_retried_then_raises(respx_mock: respx.MockRouter) -> None:
    """A ``ProtocolError`` — a ``TransportError`` that is no connection error — is retried and
    finally raises an ``EmbeddingError`` instead of escaping raw."""

    def side_effect(request: httpx.Request) -> httpx.Response:
        raise httpx.ProtocolError("protocol error")

    route = _mock(respx_mock, side_effect=side_effect)
    sleeps: list[float] = []
    provider = _provider(sleeps, _settings(), max_retries=1)
    with pytest.raises(EmbeddingError) as exc_info:
        provider.embed(["hello"])
    assert len(route.calls) == 2
    assert len(sleeps) == 1
    assert exc_info.value.status is None
    assert "transport error" in str(exc_info.value)


def test_429_with_a_large_body_truncates_the_excerpt(respx_mock: respx.MockRouter) -> None:
    """A 429 without ``Retry-After`` and a huge body raises with an excerpt of at most 200 chars."""
    big_body = "x" * 100_000
    _mock(
        respx_mock,
        side_effect=lambda request: httpx.Response(429, content=big_body.encode("utf-8")),
    )
    provider = _provider([], _settings(), max_retries=0)
    with pytest.raises(EmbeddingError) as exc_info:
        provider.embed(["hello"])
    error = exc_info.value
    assert error.status == 429
    assert error.body_excerpt == "x" * 200
    assert API_KEY not in str(error)
    assert API_KEY not in error.body_excerpt


def test_failure_carries_the_request_id_from_the_header(respx_mock: respx.MockRouter) -> None:
    """The ``x-request-id`` header of a failed response reaches ``EmbeddingError.request_id``."""
    _mock(
        respx_mock,
        side_effect=lambda request: httpx.Response(
            503, headers={"x-request-id": "req-header-42"}, json={"error": {"message": "down"}}
        ),
    )
    provider = _provider([], _settings(), max_retries=0)
    with pytest.raises(EmbeddingError) as exc_info:
        provider.embed(["hello"])
    assert exc_info.value.status == 503
    assert exc_info.value.request_id == "req-header-42"


def test_failure_carries_the_request_id_from_the_body(respx_mock: respx.MockRouter) -> None:
    """Without the header, the body's ``id`` (or ``request_id``) field is used instead."""
    state = {"calls": 0}

    def side_effect(request: httpx.Request) -> httpx.Response:
        state["calls"] += 1
        if state["calls"] == 1:
            return httpx.Response(400, json={"id": "req-body-42", "error": {"message": "bad"}})
        return httpx.Response(400, json={"request_id": "req-body-43", "error": {"message": "bad"}})

    _mock(respx_mock, side_effect=side_effect)
    provider = _provider([], _settings())
    with pytest.raises(EmbeddingError) as exc_info:
        provider.embed(["hello"])
    assert exc_info.value.request_id == "req-body-42"
    with pytest.raises(EmbeddingError) as exc_info:
        provider.embed(["hello"])
    assert exc_info.value.request_id == "req-body-43"


def test_request_shape_and_bearer_header(respx_mock: respx.MockRouter) -> None:
    """The request is a POST to ``{base_url}/embeddings`` with the documented body and header."""
    sleeps: list[float] = []
    route = _mock(respx_mock, side_effect=_success)
    provider = _provider(sleeps, _settings())
    provider.embed(["alpha", "beta"])
    call = route.calls[0]
    assert call.request.method == "POST"
    assert str(call.request.url) == ENDPOINT
    assert call.request.headers["authorization"] == f"Bearer {API_KEY}"
    payload: Any = json.loads(call.request.content)
    assert payload["model"] == "test-embedding"
    assert payload["input"] == ["alpha", "beta"]
    assert payload["encoding_format"] == "float"
    assert payload["dimensions"] == DIM


def test_dimensions_omitted_when_zero_and_discovered(respx_mock: respx.MockRouter) -> None:
    """With ``dimensions = 0`` the key is left out and the dimension comes from the response."""
    sleeps: list[float] = []
    route = _mock(respx_mock, side_effect=_success)
    provider = _provider(sleeps, _settings(dimensions=0))
    assert provider.dim == 0
    matrix = provider.embed(["hello"])
    payload: Any = json.loads(route.calls[0].request.content)
    assert "dimensions" not in payload
    assert provider.dim == DIM
    assert matrix.shape == (1, DIM)


def test_result_is_l2_normalized_float32_in_input_order(respx_mock: respx.MockRouter) -> None:
    """Rows follow the input order (``index`` decides), zero-norm rows stay zero."""
    sleeps: list[float] = []

    def side_effect(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "data": [
                    {"index": 1, "embedding": [0.0, 0.0, 0.0, 0.0]},
                    {"index": 0, "embedding": [3.0, 0.0, 4.0, 0.0]},
                ]
            },
        )

    _mock(respx_mock, side_effect=side_effect)
    provider = _provider(sleeps, _settings())
    matrix = provider.embed(["first", "second"])
    assert matrix.shape == (2, DIM)
    assert matrix.dtype == np.float32
    assert np.allclose(matrix[0], [0.6, 0.0, 0.8, 0.0])
    assert np.all(matrix[1] == 0.0)


def test_empty_input_makes_no_http_call(respx_mock: respx.MockRouter) -> None:
    """The empty input returns ``(0, dim)`` without contacting the service."""
    route = _mock(respx_mock, side_effect=_success)
    provider = _provider([], _settings())
    matrix = provider.embed([])
    assert matrix.shape == (0, DIM)
    assert matrix.dtype == np.float32
    assert len(route.calls) == 0


def test_fingerprint_is_stable_and_ignores_the_api_key() -> None:
    """The fingerprint is stable and distinct per model, base URL and dimension, and never
    sees the key."""
    provider = _provider([], _settings())
    other = _provider([], _settings())
    assert provider.fingerprint() == other.fingerprint()
    assert provider.fingerprint() == provider.fingerprint()
    keyed = _provider([], _settings(api_key=SecretStr("sk-a-different-one")))
    assert keyed.fingerprint() == provider.fingerprint()
    renamed = _provider([], _settings(model="other-model"))
    assert renamed.fingerprint() != provider.fingerprint()
    elsewhere = _provider([], _settings(base_url="https://other.test.example.com/v1"))
    assert elsewhere.fingerprint() != provider.fingerprint()
    resized = _provider([], _settings(dimensions=DIM + 1))
    assert resized.fingerprint() != provider.fingerprint()
    assert len(provider.fingerprint()) == 64


def test_api_key_never_appears_in_errors_or_logs(
    respx_mock: respx.MockRouter, caplog: pytest.LogCaptureFixture
) -> None:
    """A rejected request raises and logs without ever echoing the API key."""
    caplog.set_level(logging.INFO)
    route = _mock(
        respx_mock,
        side_effect=lambda request: httpx.Response(
            400, json={"error": {"message": "invalid model xyz"}}
        ),
    )
    provider = _provider([], _settings())
    with pytest.raises(EmbeddingError) as exc_info:
        provider.embed(["hello"])
    assert exc_info.value.status == 400
    assert "invalid model xyz" in exc_info.value.body_excerpt
    assert API_KEY not in str(exc_info.value)
    assert API_KEY not in caplog.text
    assert len(route.calls) == 1  # a 400 is not retriable


def test_count_tokens_uses_the_heuristic() -> None:
    """Token counts follow the heuristic of plan §5.6: one token per three characters."""
    provider = _provider([], _settings())
    assert provider.count_tokens(["abc", "", "x" * 30]) == [1, 0, 10]
    assert provider.count_tokens([]) == []


def test_dim_mismatch_with_settings_raises(respx_mock: respx.MockRouter) -> None:
    """Vectors whose width differs from ``embedding.openai_compatible.dimensions`` are refused."""
    sleeps: list[float] = []
    _mock(respx_mock, side_effect=lambda request: _success(request, dim=8))
    provider = _provider(sleeps, _settings(dimensions=DIM))
    with pytest.raises(EmbeddingError, match="dimension"):
        provider.embed(["hello"])


def test_malformed_success_response_raises(respx_mock: respx.MockRouter) -> None:
    """A 200 without a usable ``data`` list raises an ``EmbeddingError`` carrying the status."""
    sleeps: list[float] = []
    route = _mock(respx_mock, side_effect=lambda request: httpx.Response(200, json={"foo": 1}))
    provider = _provider(sleeps, _settings())
    with pytest.raises(EmbeddingError) as exc_info:
        provider.embed(["hello"])
    assert exc_info.value.status == 200
    assert "data" in str(exc_info.value)
    assert len(route.calls) == 1


def test_embedding_count_mismatch_raises(respx_mock: respx.MockRouter) -> None:
    """Fewer embeddings than inputs raises rather than returning a wrong-shaped matrix."""
    sleeps: list[float] = []

    def side_effect(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"data": [{"index": 0, "embedding": [1.0] * DIM}]})

    _mock(respx_mock, side_effect=side_effect)
    provider = _provider(sleeps, _settings())
    with pytest.raises(EmbeddingError, match="embeddings"):
        provider.embed(["first", "second"])


def test_close_releases_the_client(respx_mock: respx.MockRouter) -> None:
    """``close()`` closes the httpx client; the next call creates a fresh one."""
    sleeps: list[float] = []
    route = _mock(respx_mock, side_effect=_success)
    provider = _provider(sleeps, _settings())
    provider.embed(["hello"])
    assert provider._client is not None
    provider.close()
    assert provider._client is None
    provider.close()
    provider.embed(["hello"])
    assert provider._client is not None
    assert len(route.calls) == 2


def test_concurrent_first_embed_creates_exactly_one_client(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Concurrent first-use embeds build one httpx client: creation is locked (plan §7.4).

    Eight threads are released together by a barrier; the fake constructor holds the creation
    window open briefly so an unlocked check-then-act would build eight clients instead of one.
    """
    sleeps: list[float] = []
    route = _mock(respx_mock, side_effect=_success)
    provider = _provider(sleeps, _settings())
    real_client = httpx.Client
    created: list[httpx.Client] = []
    errors: list[Exception] = []
    gate = threading.Barrier(8)

    def counting_client(*args: Any, **kwargs: Any) -> httpx.Client:
        time.sleep(0.05)  # widen the creation window so the race is observable
        client = real_client(*args, **kwargs)
        created.append(client)
        return client

    def worker() -> None:
        try:
            gate.wait()
            provider.embed(["hello"])
        except Exception as exc:  # recorded and asserted on the main thread
            errors.append(exc)

    monkeypatch.setattr(httpx, "Client", counting_client)
    threads = [threading.Thread(target=worker) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)
        assert not thread.is_alive()
    assert not errors
    assert len(created) == 1
    assert provider._client is not None
    assert len(route.calls) == 8


def test_invalid_constructor_arguments_raise() -> None:
    """Negative retries and a non-positive timeout are rejected at construction."""
    settings = _settings()
    with pytest.raises(ValueError, match="max_retries"):
        OpenAICompatibleProvider(settings, max_retries=-1)
    with pytest.raises(ValueError, match="timeout_seconds"):
        OpenAICompatibleProvider(settings, timeout_seconds=0)
