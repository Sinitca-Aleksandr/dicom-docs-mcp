"""The ``update_documentation`` tool (plan §5.11, §5.12; iteration It15).

The tool checks the remote edition (best-effort, TTL-cached), starts a background build job when
the index is not current, and optionally waits for the job with progress notifications. Annotations:
``readOnlyHint=False``, ``idempotentHint=True``, ``destructiveHint=False``, ``openWorldHint=True``.

The wait loop (:func:`_await_job`) is a standalone async function taking injectable ``now``,
``sleep`` and ``report`` callables, so tests drive it with a fake clock and a recording progress
callback without real sleeps or network.
"""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable
from datetime import datetime
from typing import Annotated, Final

import anyio
from fastmcp import FastMCP
from fastmcp.server.context import Context
from mcp.types import CallToolResult, TextContent, ToolAnnotations
from pydantic import Field

from dicom_docs_mcp.index.jobs import Job, JobState
from dicom_docs_mcp.models import StatusJob, UpdateChanged, UpdateResult
from dicom_docs_mcp.server import formatting
from dicom_docs_mcp.server.context import ServerContext
from dicom_docs_mcp.server.lifecycle import ServerLifecycle

__all__ = ["register"]

logger: Final = logging.getLogger("dicom_docs_mcp.server.tools.update")

_PROGRESS_INTERVAL: Final = 1.0
"""Seconds between progress notifications during a wait (plan §5.12: at most once per second)."""

NowFn = Callable[[], datetime]
"""The injectable clock: returns the current time."""

SleepFn = Callable[[float], Awaitable[None]]
"""The injectable sleep: awaits for ``seconds`` without blocking the event loop."""

ReportFn = Callable[[int, int, str], Awaitable[None]]
"""The injectable progress reporter: ``(done, total, message)``."""


def _update_annotations(title: str) -> ToolAnnotations:
    """Return the §5.11 update-tool annotations: not read-only, non-destructive, idempotent."""
    return ToolAnnotations(
        title=title,
        read_only_hint=False,
        destructive_hint=False,
        idempotent_hint=True,
        open_world_hint=True,
    )


def _job_model(state: JobState) -> StatusJob:
    """Convert a :class:`JobState` to the §5.11 :class:`StatusJob` model."""
    return StatusJob(
        stage=state.stage,
        done=state.done,
        total=state.total,
        message=state.message,
        started_at=state.started_at or None,
        error=state.error,
    )


def _active_key(ctx: ServerContext) -> str | None:
    """Return the active index key, or ``None`` when there is no readable index."""
    handle = ctx.manager.active()
    if handle is None:
        return None
    key = handle.key
    handle.close()
    return key


def _render(result: UpdateResult) -> CallToolResult:
    """Render an :class:`UpdateResult` as a :class:`CallToolResult` with Markdown and JSON."""
    return CallToolResult(
        content=[TextContent(type="text", text=formatting.render_update(result))],
        structured_content=result.model_dump(mode="json"),
    )


async def _await_job(
    job: Job,
    *,
    now: NowFn,
    sleep: SleepFn,
    timeout: int,
    report: ReportFn,
) -> bool:
    """Poll ``job`` until it finishes or ``timeout`` elapses, reporting progress as it goes.

    Reports progress at most once per :data:`_PROGRESS_INTERVAL` second of job time. Uses the
    injectable ``now`` / ``sleep`` so a fake clock drives the loop without real time. Returns
    ``True`` when the job finished within the timeout, ``False`` when it timed out.
    """
    start = now()
    last_report = 0.0
    while not job.finished:
        elapsed = (now() - start).total_seconds()
        if elapsed >= timeout:
            return False
        if elapsed - last_report >= _PROGRESS_INTERVAL:
            state = job.state
            await report(state.done, state.total, state.message)
            last_report = elapsed
        await sleep(_PROGRESS_INTERVAL)
    return True


def _make_sleep(lifecycle: ServerLifecycle) -> SleepFn:
    """Return an async sleep that runs the lifecycle's blocking sleep in a worker thread."""

    async def sleep(seconds: float) -> None:
        await anyio.to_thread.run_sync(lifecycle.sleep, seconds)

    return sleep


def _make_report(mcp_ctx: Context) -> ReportFn:
    """Return a progress reporter that forwards to the MCP ``Context.report_progress``."""

    async def report(done: int, total: int, message: str) -> None:
        await mcp_ctx.report_progress(done, total, message)

    return report


def register(mcp: FastMCP, ctx: ServerContext, lifecycle: ServerLifecycle) -> None:
    """Register ``update_documentation`` on ``mcp`` against ``ctx`` and ``lifecycle``."""

    @mcp.tool(
        title="Update the documentation index",
        annotations=_update_annotations("Update the documentation index"),
        output_schema=UpdateResult.model_json_schema(),
    )
    async def update_documentation(
        mcp_ctx: Context,
        force: Annotated[
            bool,
            Field(description="Rebuild even when the index is already up to date."),
        ] = False,
        wait: Annotated[
            bool,
            Field(description="Block until the build finishes or the timeout expires."),
        ] = False,
        wait_timeout_seconds: Annotated[
            int,
            Field(ge=1, le=1800, description="Max seconds to wait when wait=true (1..1800)."),
        ] = 240,
    ) -> CallToolResult:
        """Check the remote edition and rebuild the index when it changed (plan §5.12).

        With ``force=false``, when the remote edition equals the active edition and the index is
        valid, the result is ``up_to_date=true`` and nothing is downloaded. Otherwise a build job
        starts. With ``wait=true`` the call blocks until the job ends or the timeout, sending
        progress notifications at most once per second. A second call while a job runs returns
        ``already_running=true``.
        """
        existing = lifecycle.job
        if existing is not None and not existing.finished:
            result = UpdateResult(
                already_running=True,
                job=_job_model(existing.state),
                edition=ctx.edition(),
            )
            return _render(ctx.fill(result, _active_key(ctx)))

        # Best-effort edition check (updates the state file; never raises, §5.12). It runs on a
        # worker thread so a slow or failing network call never blocks the event loop.
        await anyio.to_thread.run_sync(lifecycle.check_edition)
        previous_edition = ctx.edition()

        job, outcome, error = lifecycle.start_build(force=force)
        if job is None:
            if error is None:
                result = UpdateResult(
                    up_to_date=True,
                    edition=previous_edition,
                    previous_edition=previous_edition,
                )
            else:
                result = UpdateResult(
                    already_running=True,
                    error=error,
                    edition=previous_edition,
                )
            return _render(ctx.fill(result, _active_key(ctx)))

        if not wait:
            result = UpdateResult(
                started=True,
                job=_job_model(job.state),
                previous_edition=previous_edition,
                edition=previous_edition,
            )
            return _render(ctx.fill(result, _active_key(ctx)))

        finished = await _await_job(
            job,
            now=lifecycle.now,
            sleep=_make_sleep(lifecycle),
            timeout=wait_timeout_seconds,
            report=_make_report(mcp_ctx),
        )
        final_state = job.state
        if not finished:
            result = UpdateResult(
                started=True,
                job=_job_model(final_state),
                previous_edition=previous_edition,
                edition=previous_edition,
                retry_after_seconds=wait_timeout_seconds,
            )
            return _render(ctx.fill(result, _active_key(ctx)))

        # The holder captured at start: a forced second build started meanwhile would have
        # replaced ``lifecycle.build_outcome``, silently losing ``changed`` (It15 reviewer #7).
        changed: UpdateChanged | None = None
        if outcome is not None and outcome.result is not None:
            build_result = outcome.result
            changed = UpdateChanged(
                downloaded_files=build_result.downloaded,
                reused_files=build_result.reused,
                chunks_embedded=build_result.embedded,
            )
        result = UpdateResult(
            started=True,
            job=_job_model(final_state),
            previous_edition=previous_edition,
            changed=changed,
            error=final_state.error,
            edition=ctx.edition(),
        )
        return _render(ctx.fill(result, _active_key(ctx)))
