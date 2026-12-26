"""Shared HTTP helpers of the source layer (plan §5.6, §7.4): request policy and retries.

Internal module: neither :mod:`dicom_docs_mcp.source.discovery` nor
:mod:`dicom_docs_mcp.source.downloader` owns the request headers or the retry loop.
"""

from __future__ import annotations

import random
import time
from collections.abc import Callable, Mapping
from types import MappingProxyType
from typing import Final

import httpx

__all__ = [
    "BASE_DELAY_SECONDS",
    "CHUNK_BYTES",
    "MAX_DELAY_SECONDS",
    "REQUEST_HEADERS",
    "RetryableError",
    "retry_after_seconds",
    "with_retries",
]

REQUEST_HEADERS: Final[Mapping[str, str]] = MappingProxyType(
    {
        "Cache-Control": "no-cache",
        "Pragma": "no-cache",
        "Accept-Encoding": "identity",
    }
)
"""Headers of every source request (plan §5.6, census check C5).

``Accept-Encoding: identity`` keeps the wire size equal to the real ``Content-Length`` so size
validation and resume work; httpx asks for gzip by default, which hides it. The no-cache headers
stop intermediate caches from serving a stale edition.
"""

CHUNK_BYTES: Final = 1 << 20
"""Read size of a streamed download."""

BASE_DELAY_SECONDS: Final = 1.0
"""First backoff delay; it doubles per retry up to :data:`MAX_DELAY_SECONDS`."""

MAX_DELAY_SECONDS: Final = 30.0
"""Upper bound of one backoff delay and of an honoured ``Retry-After``."""


class RetryableError(Exception):
    """A failure the retry helper tries again, e.g. a truncated download body."""


def retry_after_seconds(response: httpx.Response) -> float | None:
    """Return the ``Retry-After`` delay in seconds, or ``None`` when absent or not a number."""
    value = response.headers.get("retry-after")
    if value is None:
        return None
    try:
        return max(0.0, float(value))
    except ValueError:
        return None


def _is_retryable_status(status: int) -> bool:
    """True for the statuses worth retrying: rate limiting and server errors."""
    return status == 429 or status >= 500


def _backoff_delay(attempt: int, response: httpx.Response | None) -> float:
    """Return the delay before retry ``attempt``: ``Retry-After`` when present, else jittered
    exponential backoff."""
    if response is not None:
        retry_after = retry_after_seconds(response)
        if retry_after is not None:
            return min(retry_after, MAX_DELAY_SECONDS)
    base = min(BASE_DELAY_SECONDS * (2.0 ** (attempt - 1)), MAX_DELAY_SECONDS)
    return base * (0.5 + random.random() / 2.0)


def with_retries[T](
    action: Callable[[], T],
    *,
    max_retries: int,
    sleep: Callable[[float], None] = time.sleep,
) -> T:
    """Run ``action`` and retry transport errors, 429/5xx responses and :class:`RetryableError`.

    At most ``max_retries`` retries follow the first attempt, with exponential backoff and jitter,
    honouring ``Retry-After``. Every other exception propagates immediately. ``sleep`` is
    injectable so tests never wait.
    """
    attempt = 0
    while True:
        try:
            return action()
        except httpx.HTTPStatusError as exc:
            if not _is_retryable_status(exc.response.status_code):
                raise
            attempt += 1
            if attempt > max_retries:
                raise
            sleep(_backoff_delay(attempt, exc.response))
        except (httpx.TransportError, RetryableError):
            attempt += 1
            if attempt > max_retries:
                raise
            sleep(_backoff_delay(attempt, None))
