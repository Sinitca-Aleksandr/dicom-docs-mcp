"""The shared §5.11 status builder (plan §5.11; iteration It14).

:func:`build_status` assembles the :class:`~dicom_docs_mcp.models.StatusResult` from a
:class:`~dicom_docs_mcp.server.context.ServerContext` without touching the embedding provider.
Both the ``get_status`` tool (:mod:`dicom_docs_mcp.server.tools.status`) and the CLI ``status``
and ``check-update`` commands (:mod:`dicom_docs_mcp.cli`) consume it, so they report the
identical model. ``edition`` / ``update_available`` come from :meth:`ServerContext.fill`, the
single source of those fields.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Final

from dicom_docs_mcp.config import LoadedConfig
from dicom_docs_mcp.index.jobs import JobState, load_job_state
from dicom_docs_mcp.index.manager import IndexHandle
from dicom_docs_mcp.index.schema import READY_FILE_NAME
from dicom_docs_mcp.models import (
    StatusEmbedding,
    StatusIndex,
    StatusJob,
    StatusPart,
    StatusResult,
    StatusStorage,
)
from dicom_docs_mcp.server.context import ServerContext
from dicom_docs_mcp.source.check import load_state

__all__ = ["build_status"]

logger: Final = logging.getLogger("dicom_docs_mcp.server.status")


def _read_json(path: Path) -> object:
    """Return the JSON document at ``path``, or ``None`` when it is absent or unreadable.

    An absent file is silent; a present file that cannot be read or parsed is warned about so a
    corrupt ``CURRENT.json`` or ``READY`` is not mistaken for a missing one (§7.4: never swallow).
    """
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        logger.warning("could not read %s: %s", path, exc)
        return None
    except ValueError as exc:
        logger.warning("could not parse the JSON at %s: %s", path, exc)
        return None


def _pointer_key(config: LoadedConfig) -> str | None:
    """Return the index key of ``CURRENT.json``, or ``None`` when it is absent or unreadable."""
    data = _read_json(config.current_pointer)
    if isinstance(data, dict):
        key = data.get("key")
        if isinstance(key, str) and key:
            return key
    return None


def _status_job(state: JobState | None) -> StatusJob | None:
    """Return the §5.11 job model of a persisted job state, ``None`` when there is none."""
    if state is None:
        return None
    return StatusJob(
        stage=state.stage,
        done=state.done,
        total=state.total,
        message=state.message,
        started_at=state.started_at or None,
        error=state.error,
    )


def _warning_count(raw: object) -> int:
    """Return the number of build warnings of a ``parts`` row, 0 when absent or corrupt."""
    if not raw:
        return 0
    try:
        data: object = json.loads(str(raw))
    except ValueError:
        return 0
    return len(data) if isinstance(data, list) else 0


def _ready_index(config: LoadedConfig, handle: IndexHandle) -> StatusIndex:
    """Return the ready status of the leased index: its parts, chunk count and embedding."""
    reader = handle.reader
    ready = _read_json(config.index_dir / handle.key / READY_FILE_NAME)
    built_at = ready.get("built_at") if isinstance(ready, dict) else None
    built_at = built_at if isinstance(built_at, str) else None
    conn = reader.connection()
    counts = {
        str(row[0]): int(row[1])
        for row in conn.execute("SELECT part, COUNT(*) FROM chunks GROUP BY part")
    }
    parts = [
        StatusPart(
            part=str(row[0]),
            title=str(row[1]) if row[1] else "",
            status=str(row[2]) if row[2] else "",
            chunk_count=counts.get(str(row[0]), 0),
            warning_count=_warning_count(row[3]),
        )
        for row in conn.execute(
            "SELECT part, title, status, warnings_json FROM parts ORDER BY part"
        )
    ]
    meta = handle.meta
    provider = meta.get("embedding_provider")
    model = meta.get("embedding_model")
    dim = meta.get("embedding_dim")
    embedding: StatusEmbedding | None = None
    if provider and model and dim is not None and str(dim).isdigit():
        embedding = StatusEmbedding(provider=provider, model=model, dim=int(dim))
    return StatusIndex(
        status="ready",
        key=handle.key,
        built_at=built_at,
        chunk_count=reader.chunk_count,
        parts=parts,
        embedding=embedding,
    )


def _unmapped_iods(handle: IndexHandle | None) -> list[str]:
    """Return the IOD names the modality mapping does not cover (§5.9), ``[]`` without an index."""
    if handle is None:
        return []
    return [
        str(row[0])
        for row in handle.reader.connection().execute(
            "SELECT name FROM iods WHERE mapped = 0 ORDER BY name"
        )
    ]


def build_status(ctx: ServerContext) -> StatusResult:
    """Build the §5.11 status model from ``ctx`` without touching the embedding provider.

    The index status is ``building`` while a job runs, ``ready`` for the active lease, ``error``
    for a pointer whose index directory is gone and ``missing`` otherwise. ``edition`` and
    ``update_available`` are filled by :meth:`ServerContext.fill`, the single source of those
    fields (§5.11 is ambiguous when a remote edition is known but no local index exists:
    ``update_available`` stays ``False`` because there is no installed edition to update;
    It15's ``get_status`` owns the semantics and should decide).
    """
    config = ctx.config
    state = load_state(config.state_path)
    job_state = load_job_state(config.state_path)
    handle = ctx.manager.active()
    key = _pointer_key(config)
    remote = state.get("edition")
    remote = remote if isinstance(remote, str) and remote else None
    checked_at = state.get("checked_at")
    checked_at = checked_at if isinstance(checked_at, str) else None
    if job_state is not None and job_state.finished_at is None:
        index = StatusIndex(status="building", key=key)
    elif handle is not None:
        index = _ready_index(config, handle)
    elif key is not None:
        index = StatusIndex(status="error", key=key)
    else:
        index = StatusIndex(status="missing")
    result = StatusResult(
        index=index,
        job=_status_job(job_state),
        storage=StatusStorage(
            xml_dir=str(config.xml_dir),
            cache_dir=str(config.cache_dir),
            config_path=str(config.config_path) if config.config_path is not None else None,
        ),
        last_edition_check_at=checked_at,
        remote_edition=remote,
        unmapped_iods=_unmapped_iods(handle),
    )
    return ctx.fill(result, key)
