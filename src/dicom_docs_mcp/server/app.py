"""The FastMCP application factory and the server logging setup (plan §5.11, §5.12; It14, It15).

:func:`create_app` builds the :class:`~fastmcp.FastMCP` server with the §5.12 ``instructions``
string and registers the read tools and the ``update_documentation`` tool.
:func:`setup_server_logging` routes the ``dicom_docs_mcp`` logs to stderr plus a rotating file
under ``.cache/logs/`` so nothing but the MCP protocol ever touches stdout (§5.12).
"""

from __future__ import annotations

import logging
import logging.handlers
import sys
from pathlib import Path
from typing import Final

from fastmcp import FastMCP

from dicom_docs_mcp.server.context import ServerContext
from dicom_docs_mcp.server.lifecycle import ServerLifecycle
from dicom_docs_mcp.server.tools import catalog, lookup, read, search, status, update

__all__ = ["build_instructions", "create_app", "setup_server_logging"]

SERVER_NAME: Final = "dicom-docs-mcp"
"""The MCP server name reported to clients."""

_LOG_FORMAT: Final = "%(asctime)s %(levelname)s %(name)s: %(message)s"
"""Format of the stderr and rotating-file log lines."""

_LOG_MAX_BYTES: Final = 1_000_000
"""Size at which the rotating log file rolls over."""

_LOG_BACKUP_COUNT: Final = 3
"""Number of rotated log files kept."""


def build_instructions(edition: str | None) -> str:
    """Return the §5.12 MCP ``instructions`` string with ``edition`` substituted.

    The string is verbatim from plan §5.12; an unknown edition renders as ``unknown``.
    """
    return (
        f"DICOM Standard documentation (edition {edition or 'unknown'}). "
        "Use lookup_tag for data elements by tag or keyword, lookup_uid for UIDs, "
        "search_docs for natural-language questions (English or Russian; optional filters part, "
        "modality, iod) and read_section to read a whole section returned by a hit. "
        "Cite the url field."
    )


def create_app(ctx: ServerContext, *, lifecycle: ServerLifecycle | None = None) -> FastMCP:
    """Return the FastMCP server with the §5.12 instructions, the read tools and the update tool.

    The tools close over ``ctx``; the instructions carry the edition of the active index (or
    ``unknown`` when there is none). When ``lifecycle`` is ``None`` a default one is created (the
    caller may pass one with an injected clock for tests). The lifecycle is bound to the app so
    :meth:`ServerLifecycle.refresh_instructions` can update the instructions after a rebuild. The
    caller is responsible for calling :meth:`ServerLifecycle.start` to run the startup sequence.
    """
    if lifecycle is None:
        lifecycle = ServerLifecycle(ctx)
    mcp = FastMCP(SERVER_NAME, instructions=build_instructions(ctx.edition()))
    lookup.register(mcp, ctx)
    search.register(mcp, ctx)
    read.register(mcp, ctx)
    catalog.register(mcp, ctx)
    status.register(mcp, ctx)
    update.register(mcp, ctx, lifecycle)
    lifecycle.bind_app(mcp)
    return mcp


def setup_server_logging(log_dir: Path) -> None:
    """Route the ``dicom_docs_mcp`` logs to stderr and a rotating file under ``log_dir`` (§5.12).

    Idempotent: a stderr stream handler and a rotating file handler for ``log_dir`` are added once.
    Nothing is added that writes to stdout, which is the MCP channel in stdio mode. Propagation to
    the root logger is stopped so the root handlers (e.g. the CLI ``RichHandler``) do not log every
    record a second time.
    """
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("dicom_docs_mcp")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    formatter = logging.Formatter(_LOG_FORMAT)
    has_stream = any(
        isinstance(handler, logging.StreamHandler)
        and not isinstance(handler, logging.handlers.RotatingFileHandler)
        for handler in logger.handlers
    )
    if not has_stream:
        stream = logging.StreamHandler(sys.stderr)
        stream.setFormatter(formatter)
        logger.addHandler(stream)
    log_file = log_dir / "dicom-docs-mcp.log"
    has_file = any(
        isinstance(handler, logging.handlers.RotatingFileHandler)
        and getattr(handler, "baseFilename", None) == str(log_file)
        for handler in logger.handlers
    )
    if not has_file:
        file_handler = logging.handlers.RotatingFileHandler(
            log_file, maxBytes=_LOG_MAX_BYTES, backupCount=_LOG_BACKUP_COUNT, encoding="utf-8"
        )
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
