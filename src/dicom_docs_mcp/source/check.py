"""Edition check between manual updates (plan §5.12, It10).

:func:`check_remote_edition` never raises: a network or parse failure is reported through the
``error`` field so a server start or a background job is never blocked by an unreachable source. It
honours the update interval (a check younger than the interval is returned from the state without a
network call) and persists the result to ``state.json`` atomically.
"""

from __future__ import annotations

import json
import logging
import os
import threading
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Final

import httpx

from dicom_docs_mcp.config import LoadedConfig
from dicom_docs_mcp.source.discovery import discover
from dicom_docs_mcp.source.errors import SourceError

__all__ = [
    "EditionCheck",
    "check_remote_edition",
    "load_state",
    "merge_save_state",
    "save_state",
]

LOG = logging.getLogger("dicom_docs_mcp.source.check")

_STATE_LOCK: Final = threading.Lock()
"""Serializes the load-merge-save of ``state.json`` so an edition check and a build job writer
(:class:`dicom_docs_mcp.index.jobs.JobRunner`) cannot clobber each other's keys."""


def merge_save_state(path: Path, updates: Mapping[str, Any], *, drop: Sequence[str] = ()) -> None:
    """Merge ``updates`` into the state on disk and save it atomically, under :data:`_STATE_LOCK`.

    The read happens inside the lock, so a stale snapshot taken by a caller never overwrites keys
    another writer persisted meanwhile (the It15 interleaving of an edition check and a job state
    save); ``drop`` names keys the merge removes (``"error"`` after a successful check). Raises
    what :func:`save_state` raises; callers turn it into a warning or an ``error`` field.
    """
    with _STATE_LOCK:
        merged: dict[str, Any] = load_state(path)
        merged.update(updates)
        for key in drop:
            merged.pop(key, None)
        save_state(path, merged)


@dataclass(frozen=True)
class EditionCheck:
    """The outcome of one edition check."""

    remote_edition: str | None
    """Edition reported by the server, or the last known one when the check failed."""

    changed: bool
    """True when the remote edition differs from the edition recorded in the state."""

    checked_at: str
    """ISO-8601 timestamp of this check (the cached one on a TTL hit)."""

    error: str | None
    """Why the check failed, or ``None`` when it succeeded."""


def _as_utc(value: datetime) -> datetime:
    """Return ``value`` as a UTC-aware datetime, assuming UTC when it is naive."""
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)


def _iso(value: datetime) -> str:
    """Return the UTC ISO-8601 form of ``value``."""
    return _as_utc(value).isoformat()


def _parse_datetime(text: str) -> datetime | None:
    """Parse an ISO-8601 timestamp as UTC (a naive value is assumed UTC); ``None`` when invalid."""
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    return _as_utc(parsed)


def load_state(path: Path) -> dict[str, Any]:
    """Return the state dictionary at ``path``, or an empty one when it is absent or unreadable.

    A corrupt state file is treated as empty (the next check runs without a TTL hit); the reason is
    logged. The function never raises.
    """
    if not path.is_file():
        return {}
    try:
        data: object = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as exc:
        LOG.warning("state %s unreadable (%s); starting fresh", path, exc)
        return {}
    return data if isinstance(data, dict) else {}


def save_state(path: Path, state: Mapping[str, Any]) -> None:
    """Write the state dictionary to ``path`` atomically (a temporary file then ``os.replace``)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(dict(state), indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _cached_check(state: Mapping[str, Any]) -> EditionCheck | None:
    """Return the TTL-hit result from ``state`` when its ``checked_at`` is still fresh."""
    checked_at = state.get("checked_at")
    if not isinstance(checked_at, str):
        return None
    parsed = _parse_datetime(checked_at)
    if parsed is None:
        return None
    edition = state.get("edition")
    error = state.get("error")
    return EditionCheck(
        remote_edition=edition if isinstance(edition, str) else None,
        changed=False,
        checked_at=checked_at,
        error=error if isinstance(error, str) else None,
    )


def check_remote_edition(
    config: LoadedConfig,
    state: Mapping[str, Any],
    now: datetime,
    *,
    client: httpx.Client | None = None,
) -> EditionCheck:
    """Check the remote edition, honouring the update interval, and persist the result.

    ``state`` is the current state (the TTL hit source and the previous-edition base); ``now`` is
    the injected clock. The persist merges into the state ON DISK under the shared lock, so a
    concurrent job-state writer is never clobbered. When the cached ``checked_at`` is younger
    than ``update.check_interval_hours`` the cached result is returned without a network call.
    Otherwise the source is discovered; a failure is reported through ``error`` and never raised.
    ``client`` is an ``httpx.Client`` the caller owns (one is built and closed when it is ``None``).
    """
    interval = timedelta(hours=config.settings.update.check_interval_hours)
    checked_at = state.get("checked_at")
    if isinstance(checked_at, str):
        parsed = _parse_datetime(checked_at)
        if parsed is not None and _as_utc(now) - parsed < interval:
            cached = _cached_check(state)
            if cached is not None:
                return cached
    owns_client = client is None
    if client is None:
        client = httpx.Client(timeout=config.settings.source.timeout_seconds, follow_redirects=True)
    try:
        try:
            info = discover(config.settings.source.base_url, client)
        except (httpx.HTTPError, SourceError, OSError) as exc:
            LOG.warning("edition check failed: %s", exc)
            edition = state.get("edition")
            return EditionCheck(
                remote_edition=edition if isinstance(edition, str) else None,
                changed=False,
                checked_at=checked_at if isinstance(checked_at, str) else _iso(now),
                error=str(exc),
            )
        remote_edition = info.edition
    finally:
        if owns_client:
            client.close()
    previous = state.get("edition")
    changed = not isinstance(previous, str) or remote_edition != previous
    stamp = _iso(now)
    try:
        # The merge runs under the shared state lock against the state ON DISK, so a job state
        # persisted after the caller's snapshot survives (It15 reviewer finding #2).
        merge_save_state(
            config.state_path,
            {
                "edition": remote_edition,
                "checked_at": stamp,
                "base_url": config.settings.source.base_url,
            },
            drop=("error",),
        )
    except (OSError, TypeError, ValueError) as exc:
        return EditionCheck(
            remote_edition=remote_edition,
            changed=changed,
            checked_at=stamp,
            error=f"could not persist state: {exc}",
        )
    return EditionCheck(
        remote_edition=remote_edition, changed=changed, checked_at=stamp, error=None
    )
