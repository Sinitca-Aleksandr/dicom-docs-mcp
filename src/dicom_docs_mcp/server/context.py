"""The server context: configuration, the index manager and the embedding provider (plan §5.12).

:class:`ServerContext` is the immutable bundle every read tool closes over. It hands out refcounted
index leases (:meth:`ServerContext.acquire`), reports the not-ready state as a
:class:`~fastmcp.exceptions.ToolError` carrying the build stage and progress (§5.11), fills the
``edition`` / ``update_available`` fields of a result from the active index, and normalises the
``part`` notations of §5.1 — including the hyphen form ``PS3-3`` that :func:`parse_part` rejects.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from typing import Final, TypeVar

from fastmcp.exceptions import ToolError

from dicom_docs_mcp.config import LoadedConfig
from dicom_docs_mcp.domain.parts import PartParseError, parse_part
from dicom_docs_mcp.embedding.base import EmbeddingProvider
from dicom_docs_mcp.index.errors import IndexNotReadyError
from dicom_docs_mcp.index.jobs import load_job_state
from dicom_docs_mcp.index.manager import IndexHandle, IndexManager
from dicom_docs_mcp.models import ToolResult
from dicom_docs_mcp.source.check import load_state

__all__ = ["ServerContext", "canonical_part"]

logger: Final = logging.getLogger("dicom_docs_mcp.server.context")

ResultT = TypeVar("ResultT", bound=ToolResult)
"""A §5.11 result model, so :meth:`ServerContext.fill` preserves its concrete type."""

_HYPHEN_PART_RE: Final[re.Pattern[str]] = re.compile(r"(?i)^ps\s*3\s*-\s*(\d{1,2})$")
"""The hyphen part notation ``PS3-3`` that :func:`parse_part` does not accept (plan It14)."""

_NOT_READY_MESSAGE: Final = (
    "Documentation index is not ready: stage={stage} {done}/{total}. "
    "Call get_status to poll, or update_documentation with wait=true to block until ready."
)
"""The §5.11 not-ready message template, filled with the build stage and progress."""


def canonical_part(value: str) -> str:
    """Return the canonical Part id of ``value``, also accepting the hyphen notation ``PS3-3``.

    :func:`~dicom_docs_mcp.domain.parts.parse_part` accepts ``3``, ``03``, ``PS3.03``, ``ps3.3``,
    ``PS03`` and ``part03``; the It14 contract additionally accepts ``PS3-3`` (and any case or
    surrounding whitespace of it). Anything else raises :class:`PartParseError`.
    """
    try:
        return parse_part(value)
    except PartParseError:
        match = _HYPHEN_PART_RE.match(value.strip())
        if match is None:
            raise
        return parse_part(f"PS3.{int(match.group(1)):02d}")


@dataclass(frozen=True)
class ServerContext:
    """The configuration, the index manager and the provider a read tool runs against.

    The context is immutable; the manager is thread-safe (refcounted leases, thread-local readers),
    so a multi-worker server shares one context safely. :meth:`acquire` raises the §5.11
    :class:`ToolError` when no readable index is active.
    """

    config: LoadedConfig
    """The loaded configuration: settings and on-disk locations."""

    manager: IndexManager
    """The index manager that hands out leases and owns the readers."""

    @property
    def provider(self) -> EmbeddingProvider:
        """Return the embedding provider, built once from the manager's factory on first use."""
        return self.manager.provider

    def acquire(self) -> IndexHandle:
        """Return a refcounted lease on the active index, or raise the §5.11 not-ready error.

        Raises:
            ToolError: ``"Documentation index is not ready: stage=<stage> <done>/<total>. …"``
                when no readable index is active (§5.11, plan It14 acceptance).
        """
        try:
            return self.manager.acquire()
        except IndexNotReadyError:
            raise self.not_ready_error() from None

    def not_ready_error(self) -> ToolError:
        """Return the §5.11 not-ready :class:`ToolError` with the build stage and progress.

        The stage and progress come from the persisted job when one is running, else from the build
        reason (:class:`~dicom_docs_mcp.index.manager.BuildReason`) with ``0/0`` progress.
        """
        state = load_job_state(self.config.state_path)
        if state is not None and state.finished_at is None:
            stage, done, total = state.stage or "building", state.done, state.total
        else:
            reason = self.manager.needs_build()
            stage = str(reason) if reason is not None else "unknown"
            done, total = 0, 0
        return ToolError(_NOT_READY_MESSAGE.format(stage=stage, done=done, total=total))

    def edition(self) -> str | None:
        """Return the edition of the index ``CURRENT.json`` names, ``None`` when there is none."""
        path = self.config.current_pointer
        if not path.is_file():
            return None
        try:
            data: object = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            logger.warning("could not read the index pointer %s: %s", path, exc)
            return None
        if not isinstance(data, dict):
            return None
        key = data.get("key")
        if not isinstance(key, str) or not key:
            return None
        return key.split("-", 1)[0]

    def update_available(self, edition: str | None) -> bool:
        """Return whether the last remote edition check saw a newer edition than ``edition``."""
        remote = load_state(self.config.state_path).get("edition")
        remote = remote if isinstance(remote, str) and remote else None
        return remote is not None and edition is not None and remote != edition

    def fill(self, result: ResultT, key: str | None) -> ResultT:
        """Return ``result`` with ``edition`` and ``update_available`` set from the active index.

        ``key`` is the index key of the lease the result was produced from (``None`` when there is
        no index); the edition is the part before its first hyphen (§5.3). The concrete model type
        is preserved.
        """
        edition = key.split("-", 1)[0] if key else None
        return result.model_copy(
            update={"edition": edition, "update_available": self.update_available(edition)}
        )
