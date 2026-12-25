"""Remote embeddings from an OpenAI-compatible ``/embeddings`` endpoint (plan §5.6; It8).

:class:`OpenAICompatibleProvider` posts batches of texts to ``{base_url}/embeddings`` with
a bearer token, batches by ``max_batch_size`` and ``max_batch_tokens`` (a single text always
goes in its own batch), retries connection errors, HTTP 429 (honouring ``Retry-After``) and
5xx with exponential backoff and jitter, and returns L2-normalized float32 ``[n, dim]``
embeddings in input order. The API key never reaches a log line or an error message. The
sleep callable and the monotonic clock are constructor arguments so tests wait for nothing.

The vector dimension is ``embedding.openai_compatible.dimensions`` when it is positive; when
it is ``0`` the dimension is discovered from the first response shape and cached — until
then :attr:`dim` reports ``0``. The caller owns the lifecycle: ``close()`` releases the
httpx client (It11 calls it on shutdown). Client creation, closing and the discovered
dimension are guarded by a lock, so concurrent first use creates exactly one client
(plan §7.4: shared state is immutable or locked).
"""

from __future__ import annotations

import hashlib
import logging
import random
import threading
import time
from collections.abc import Callable, Sequence
from typing import Any, Final

import httpx
import numpy as np

from dicom_docs_mcp.config import OpenAICompatibleSettings
from dicom_docs_mcp.embedding.base import EmbeddingError, HashTokenCounter, l2_normalize

__all__ = ["OpenAICompatibleProvider"]

logger = logging.getLogger(__name__)

_MAX_BACKOFF_SECONDS: Final = 30.0
"""Longest exponential backoff between two attempts, in seconds."""

_MAX_RETRY_AFTER_SECONDS: Final = 60.0
"""Longest ``Retry-After`` the provider waits out, in seconds; larger values are capped."""

_JITTER_LOW: Final = 0.5
"""Lower bound of the random factor applied to the backoff."""


class OpenAICompatibleProvider:
    """Embedding provider that calls an OpenAI-compatible ``/embeddings`` endpoint."""

    __slots__ = (
        "dim",
        "max_tokens",
        "model_name",
        "provider_id",
        "_client",
        "_counter",
        "_lock",
        "_max_retries",
        "_monotonic",
        "_random",
        "_settings",
        "_sleep",
        "_timeout_seconds",
    )

    provider_id: str
    """Stable provider id: ``"openai-compatible"``."""

    model_name: str
    """The configured remote model name."""

    dim: int
    """Vector dimension: ``embedding.openai_compatible.dimensions`` when positive, else the
    dimension discovered from the first response; ``0`` until a response has been seen."""

    max_tokens: int | None
    """Token window: ``None`` (the remote model's window is unknown here)."""

    _settings: OpenAICompatibleSettings
    _counter: HashTokenCounter
    _client: httpx.Client | None
    _lock: threading.Lock
    _max_retries: int
    _timeout_seconds: float
    _sleep: Callable[[float], None]
    _monotonic: Callable[[], float]
    _random: random.Random

    def __init__(
        self,
        settings: OpenAICompatibleSettings,
        *,
        max_retries: int = 5,
        timeout_seconds: float = 120.0,
        sleep: Callable[[float], None] = time.sleep,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        """Store the settings and the retry knobs; raise ``ValueError`` on impossible ones."""
        if max_retries < 0:
            raise ValueError(f"max_retries must be 0 or more, got {max_retries}")
        if timeout_seconds <= 0:
            raise ValueError(f"timeout_seconds must be positive, got {timeout_seconds}")
        self.provider_id = "openai-compatible"
        self.model_name = settings.model
        self.dim = settings.dimensions
        self.max_tokens = None
        self._settings = settings
        self._counter = HashTokenCounter()
        self._client = None
        self._lock = threading.Lock()
        self._max_retries = max_retries
        self._timeout_seconds = timeout_seconds
        self._sleep = sleep
        self._monotonic = monotonic
        self._random = random.Random()

    def fingerprint(self) -> str:
        """Return the sha256 of provider id, model, configured dimension and base URL.

        The API key is never part of the fingerprint, and the discovered dimension is not
        either: the fingerprint describes the configuration, so it is stable across runs.
        """
        payload = "|".join(
            (
                self.provider_id,
                self.model_name,
                str(self._settings.dimensions),
                self._settings.base_url,
            )
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def count_tokens(self, texts: Sequence[str]) -> list[int]:
        """Return the heuristic token counts of plan §5.6 (a remote model has no tokenizer)."""
        return self._counter.count_tokens(texts)

    def embed(self, texts: Sequence[str]) -> np.typing.NDArray[np.float32]:
        """Return the ``[n, dim]`` float32 L2-normalized embeddings of ``texts`` in order."""
        items = list(texts)
        if not items:
            return np.zeros((0, self.dim), dtype=np.float32)
        parts = [
            self._post_batch([items[index] for index in batch]) for batch in self._batches(items)
        ]
        matrix = parts[0] if len(parts) == 1 else np.concatenate(parts)
        return l2_normalize(matrix)

    def close(self) -> None:
        """Close the httpx client; the caller owns the provider and closes it on shutdown."""
        with self._lock:
            if self._client is not None:
                self._client.close()
                self._client = None

    def _batches(self, texts: Sequence[str]) -> list[list[int]]:
        """Group text indices into batches that respect both caps.

        A single text always forms its own batch, even when it exceeds the token budget.
        """
        counts = self._counter.count_tokens(texts)
        batches: list[list[int]] = []
        current: list[int] = []
        current_tokens = 0
        for index, count in enumerate(counts):
            if current and (
                len(current) >= self._settings.max_batch_size
                or current_tokens + count > self._settings.max_batch_tokens
            ):
                batches.append(current)
                current = []
                current_tokens = 0
            current.append(index)
            current_tokens += count
        if current:
            batches.append(current)
        return batches

    def _post_batch(self, texts: list[str]) -> np.typing.NDArray[np.float32]:
        """Post one batch with retries and return its ``[n, dim]`` float32 embeddings."""
        client = self._ensure_client()
        url = f"{self._settings.base_url}/embeddings"
        payload: dict[str, Any] = {
            "model": self.model_name,
            "input": texts,
            "encoding_format": "float",
        }
        if self._settings.dimensions > 0:
            payload["dimensions"] = self._settings.dimensions
        attempts = self._max_retries + 1
        started = self._monotonic()
        for attempt in range(attempts):
            try:
                response = client.post(url, json=payload)
            except httpx.TimeoutException as exc:
                raise EmbeddingError(
                    f"the embedding request to {url} timed out after "
                    f"{self._timeout_seconds:g} seconds; raise the timeout or check the "
                    "service"
                ) from exc
            except httpx.TransportError as exc:
                # NetworkError, ProtocolError, ProxyError, ... — everything below a timeout.
                if attempt + 1 >= attempts:
                    raise EmbeddingError(
                        f"the embedding request to {url} failed with a transport error "
                        f"after {attempts} attempt(s) over "
                        f"{self._monotonic() - started:.1f} seconds: {exc}"
                    ) from exc
                delay = self._backoff(attempt)
                logger.warning(
                    "the embedding request to %s hit a transport error, retrying in "
                    "%.1f s (attempt %d of %d)",
                    url,
                    delay,
                    attempt + 1,
                    attempts,
                )
                self._sleep(delay)
                continue
            if response.status_code == 429 or response.status_code >= 500:
                if attempt + 1 >= attempts:
                    raise self._failure(
                        response,
                        f"the embedding request to {url} got HTTP {response.status_code} "
                        f"after {attempts} attempt(s) over "
                        f"{self._monotonic() - started:.1f} seconds",
                    )
                delay = self._retry_delay(attempt, response)
                logger.warning(
                    "the embedding request to %s got HTTP %d, retrying in %.1f s "
                    "(attempt %d of %d)",
                    url,
                    response.status_code,
                    delay,
                    attempt + 1,
                    attempts,
                )
                self._sleep(delay)
                continue
            if not 200 <= response.status_code < 300:
                raise self._failure(
                    response,
                    f"the embedding request to {url} was rejected: HTTP {response.status_code}",
                )
            matrix = self._parse(response, len(texts))
            self._check_dim(matrix)
            return matrix
        raise EmbeddingError(f"the embedding request to {url} did not complete")

    def _parse(self, response: httpx.Response, expected: int) -> np.typing.NDArray[np.float32]:
        """Return the ``[expected, dim]`` float32 embeddings of a successful response."""
        try:
            body: Any = response.json()
        except ValueError as exc:
            raise self._failure(response, "the embedding response is not valid JSON") from exc
        data = body.get("data") if isinstance(body, dict) else None
        if not isinstance(data, list):
            raise self._failure(response, "the embedding response has no 'data' list")
        try:
            entries = sorted(data, key=lambda item: item["index"])
        except (KeyError, TypeError) as exc:
            raise self._failure(
                response, "the embedding response 'data' entries lack an 'index'"
            ) from exc
        vectors: list[Any] = []
        for entry in entries:
            vector = entry.get("embedding") if isinstance(entry, dict) else None
            if not isinstance(vector, list) or not vector:
                raise self._failure(
                    response,
                    "the embedding response has a 'data' entry without an 'embedding' list",
                )
            vectors.append(vector)
        if len(vectors) != expected:
            raise self._failure(
                response,
                f"the embedding response returned {len(vectors)} embeddings for {expected} inputs",
            )
        lengths = {len(vector) for vector in vectors}
        if len(lengths) != 1:
            raise self._failure(
                response, f"the embedding response mixes vector lengths {sorted(lengths)}"
            )
        try:
            return np.asarray(vectors, dtype=np.float32)
        except ValueError as exc:
            raise self._failure(
                response, f"the embedding response holds non-numeric vectors: {exc}"
            ) from exc

    def _check_dim(self, matrix: np.typing.NDArray[np.float32]) -> None:
        """Validate the response width against the settings and cache the discovered one.

        Locked: the discovered dimension is written exactly once, under the same lock that
        guards the client (plan §7.4).
        """
        width = int(matrix.shape[1])
        with self._lock:
            if self._settings.dimensions > 0:
                if width != self._settings.dimensions:
                    raise EmbeddingError(
                        f"the service returned {width}-dimensional vectors but "
                        f"embedding.openai_compatible.dimensions is "
                        f"{self._settings.dimensions}"
                    )
            elif self.dim == 0:
                self.dim = width
            elif width != self.dim:
                raise EmbeddingError(
                    f"the service changed its vector dimension from {self.dim} to {width} "
                    "between requests"
                )

    def _retry_delay(self, attempt: int, response: httpx.Response) -> float:
        """Seconds to wait before the next attempt: a capped ``Retry-After`` on a 429, else
        the backoff."""
        if response.status_code == 429:
            retry_after = response.headers.get("retry-after")
            if retry_after is not None:
                try:
                    seconds = float(retry_after.strip())
                except ValueError:
                    pass
                else:
                    if seconds >= 0:
                        return min(seconds, _MAX_RETRY_AFTER_SECONDS)
        return self._backoff(attempt)

    def _backoff(self, attempt: int) -> float:
        """Return ``min(2 ** attempt, 30)`` seconds times a random factor in [0.5, 1.0]."""
        return min(2.0**attempt, _MAX_BACKOFF_SECONDS) * self._random.uniform(_JITTER_LOW, 1.0)

    def _failure(self, response: httpx.Response, message: str) -> EmbeddingError:
        """Build the ``EmbeddingError`` of a failed response with its status, excerpt and id."""
        return EmbeddingError(
            message,
            status=response.status_code,
            body_excerpt=response.text,
            request_id=self._request_id(response),
        )

    def _request_id(self, response: httpx.Response) -> str | None:
        """Return the request id of a response: the ``x-request-id`` header, else the
        body's ``id`` or ``request_id`` field, else ``None``."""
        header = response.headers.get("x-request-id")
        if header:
            return header
        try:
            body: Any = response.json()
        except ValueError:
            return None
        if isinstance(body, dict):
            for key in ("id", "request_id"):
                value = body.get(key)
                if isinstance(value, str) and value:
                    return value
        return None

    def _ensure_client(self) -> httpx.Client:
        """Return the lazily created httpx client that carries the bearer token.

        Creation is locked: concurrent first use builds exactly one client, never two with
        one leaked.
        """
        with self._lock:
            if self._client is None:
                self._client = httpx.Client(
                    timeout=self._timeout_seconds,
                    headers={
                        "Authorization": f"Bearer {self._settings.api_key.get_secret_value()}"
                    },
                )
            return self._client
