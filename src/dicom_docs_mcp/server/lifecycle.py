"""Server lifecycle: the non-blocking startup sequence and background build jobs (plan §5.12; It15).

:class:`ServerLifecycle` owns the startup steps of §5.12 (open the valid active index or start the
build job, queue the edition check when the TTL expired, warm up the embedding provider) and the
:class:`~dicom_docs_mcp.index.jobs.JobRunner` that the ``update_documentation`` tool shares. Every
step runs on a daemon thread so ``initialize`` is answered immediately. The clock and sleep are
injectable for tests.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Final

from dicom_docs_mcp.index.jobs import (
    JOB_STATE_KEY,
    Job,
    JobBusyError,
    JobRunner,
    ProgressFn,
    load_job_state,
)
from dicom_docs_mcp.index.manager import BuildReason
from dicom_docs_mcp.index.pipeline import BuildResult
from dicom_docs_mcp.server.context import ServerContext
from dicom_docs_mcp.source.check import (
    EditionCheck,
    check_remote_edition,
    load_state,
    merge_save_state,
)

if TYPE_CHECKING:
    from fastmcp import FastMCP

__all__ = ["ServerLifecycle"]

logger: Final = logging.getLogger("dicom_docs_mcp.server.lifecycle")

_STALE_JOB_ERROR: Final = "interrupted: the previous process ended before the job finished"
"""Error recorded when :meth:`ServerLifecycle._reconcile_stale_job` finalizes a crashed job."""


@dataclass(slots=True)
class _BuildOutcome:
    """Thread-safe holder for the :class:`BuildResult` of one background job."""

    result: BuildResult | None = None


class ServerLifecycle:
    """The startup sequence, the background build job and the edition checks (plan §5.12).

    :meth:`start` runs every step on a daemon thread and returns immediately. The
    :meth:`start_build` and :meth:`check_edition` methods are used by the ``update_documentation``
    tool. The clock (:attr:`now`) and sleep (:attr:`sleep`) are injectable for tests.
    """

    __slots__ = (
        "_ctx",
        "_job",
        "_lock",
        "_mcp",
        "_now",
        "_outcome",
        "_runner",
        "_sleep",
        "_startup_done",
    )

    _ctx: ServerContext
    _runner: JobRunner
    _now: Callable[[], datetime]
    _sleep: Callable[[float], None]
    _lock: threading.Lock
    _job: Job | None
    _outcome: _BuildOutcome | None
    _mcp: FastMCP | None
    _startup_done: threading.Event

    def __init__(
        self,
        ctx: ServerContext,
        *,
        runner: JobRunner | None = None,
        now: Callable[[], datetime] | None = None,
        sleep: Callable[[float], None] | None = None,
    ) -> None:
        """Bind the lifecycle to ``ctx``; ``now`` and ``sleep`` are injectable for tests."""
        self._ctx = ctx
        self._runner = runner if runner is not None else JobRunner(ctx.config.state_path)
        self._now: Callable[[], datetime] = now if now is not None else (lambda: datetime.now(UTC))
        self._sleep: Callable[[float], None] = sleep if sleep is not None else time.sleep
        self._lock = threading.Lock()
        self._job = None
        self._outcome = None
        self._mcp = None
        self._startup_done = threading.Event()

    @property
    def now(self) -> Callable[[], datetime]:
        """The injectable clock used for TTL and timeout calculations."""
        return self._now

    @property
    def sleep(self) -> Callable[[float], None]:
        """The injectable sleep used for progress polling."""
        return self._sleep

    @property
    def job(self) -> Job | None:
        """The current or last background job, ``None`` when none was started by this lifecycle."""
        with self._lock:
            return self._job

    @property
    def build_outcome(self) -> _BuildOutcome | None:
        """The outcome holder of the last build started by this lifecycle; a later build replaces
        it, so callers that started a build should keep the holder :meth:`start_build` returned."""
        with self._lock:
            return self._outcome

    def bind_app(self, mcp: FastMCP) -> None:
        """Bind the FastMCP app so :meth:`refresh_instructions` can update it after a rebuild."""
        self._mcp = mcp

    def start(self) -> None:
        """Run the §5.12 startup sequence; every step is non-blocking.

        The whole sequence runs on a startup daemon thread: reconcile a stale job state, check
        :meth:`~dicom_docs_mcp.index.manager.IndexManager.needs_build` (whose first call may hash
        the model cache and must not push ``initialize`` past the 2 s budget, §5.12), start the
        build job when one is due (including ``config_changed``), queue the edition check when
        ``update.check_on_start`` is set, and warm up the embedding provider.
        """
        threading.Thread(target=self._startup, name="dicom-docs-startup", daemon=True).start()

    def wait_for_startup(self, timeout: float | None = None) -> bool:
        """Return whether the startup sequence finished within ``timeout`` seconds."""
        return self._startup_done.wait(timeout)

    def _startup(self) -> None:
        """The §5.12 startup sequence on the startup thread; it never raises."""
        try:
            self._reconcile_stale_job()
            reason = self._ctx.manager.needs_build()
            if reason is not None:
                logger.info("startup: build due (%s); starting in the background", reason)
                self._start_build(reason)
            self._queue_edition_check()
        except Exception:
            logger.exception("the startup sequence failed")
        finally:
            self._startup_done.set()
        threading.Thread(target=self._warm_up, name="dicom-docs-warmup", daemon=True).start()

    def _reconcile_stale_job(self) -> None:
        """Finalize a job state a crashed process left unfinished (``finished_at=None``).

        Such a state would make :meth:`ServerContext.not_ready_error` and ``get_status`` report a
        phantom ``building`` job forever. A fresh :class:`JobRunner` holds no in-memory job, so an
        unfinished persisted state at startup can only come from a previous process; it is finalized
        with an ``interrupted`` error through the shared locked merge-save.

        Cross-process *staging* exclusivity (``serve`` plus a concurrent ``init --no-wait`` or a
        second server building into the same ``<key>.staging``) stays a deferred larger effort —
        It13 already deferred real cross-process background builds — so only the stale state is
        reconciled here, not the staging directory.
        """
        live = self._runner.job
        if live is not None and not live.finished:
            return
        try:
            persisted = load_job_state(self._ctx.config.state_path)
            if persisted is None or persisted.finished_at is not None:
                return
            reconciled = replace(
                persisted, finished_at=self._now().isoformat(), error=_STALE_JOB_ERROR
            )
            merge_save_state(self._ctx.config.state_path, {JOB_STATE_KEY: reconciled.to_json()})
            logger.warning("reconciled a build job a previous process left unfinished")
        except Exception:
            logger.warning("could not reconcile the stale job state", exc_info=True)

    def stop(self, timeout: float = 10.0) -> None:
        """Best-effort shutdown: wait for the in-flight build job so its daemon thread stops
        using the manager before ``IndexManager.close()`` retires the readers; never raises."""
        job = self.job
        if job is None or job.finished:
            return
        logger.info("waiting up to %.0f s for the build job before shutdown", timeout)
        if not job.wait(timeout):
            logger.warning(
                "the build job is still running after %.0f s; its daemon thread ends with the "
                "process",
                timeout,
            )

    def _start_build(
        self, reason: BuildReason | None, *, force: bool = False
    ) -> tuple[Job | None, _BuildOutcome | None]:
        """Start the build on the job runner; returns ``(job, outcome)``, ``(None, None)`` when a
        job is already running."""
        outcome = _BuildOutcome()

        def run(progress: ProgressFn) -> None:
            try:
                outcome.result = self._ctx.manager.build(
                    reason=reason, force=force, progress=progress
                )
            finally:
                self._refresh_instructions()

        try:
            job = self._runner.run(run)
        except JobBusyError:
            logger.info("a build job is already running; skipping the startup build")
            return None, None
        with self._lock:
            self._job = job
            self._outcome = outcome
        return job, outcome

    def _queue_edition_check(self) -> None:
        """Queue the edition check on a daemon thread when ``update.check_on_start`` is set.

        The TTL is handled inside :func:`check_remote_edition`: a check younger than
        ``update.check_interval_hours`` is returned from the state without a network call.
        """
        if not self._ctx.config.settings.update.check_on_start:
            return
        threading.Thread(
            target=self._run_edition_check, name="dicom-docs-edition", daemon=True
        ).start()

    def _run_edition_check(self) -> None:
        """Run the edition check, best-effort; never raises (§5.12: a failing check must not
        block or crash the server)."""
        try:
            check = check_remote_edition(
                self._ctx.config, load_state(self._ctx.config.state_path), self._now()
            )
            if check.error is not None:
                logger.warning("the startup edition check failed: %s", check.error)
            else:
                logger.info("the remote edition is %s", check.remote_edition)
        except Exception:
            logger.exception("the startup edition check raised unexpectedly")

    def _warm_up(self) -> None:
        """Build the embedding provider on a daemon thread so the first query is fast."""
        try:
            _ = self._ctx.provider
            logger.debug("the embedding provider is ready")
        except Exception:
            logger.exception("the embedding provider warm-up failed")

    def _refresh_instructions(self) -> None:
        """Update the MCP ``instructions`` from the active index edition (plan §5.12).

        Called after every build (success or failure) so the instructions reflect the current
        index. No-op when no app is bound.
        """
        mcp = self._mcp
        if mcp is None:
            return
        try:
            from dicom_docs_mcp.server.app import build_instructions

            mcp.instructions = build_instructions(self._ctx.edition())
        except Exception:
            logger.exception("could not refresh the MCP instructions")

    def check_edition(self) -> EditionCheck | None:
        """Run the edition check synchronously, best-effort; ``None`` when it raised.

        The TTL is handled inside :func:`check_remote_edition`. Used by the
        ``update_documentation`` tool to decide whether the index is up to date.
        """
        try:
            return check_remote_edition(
                self._ctx.config, load_state(self._ctx.config.state_path), self._now()
            )
        except Exception:
            logger.exception("the edition check raised unexpectedly")
            return None

    def start_build(
        self, *, force: bool = False
    ) -> tuple[Job | None, _BuildOutcome | None, str | None]:
        """Start a background build; returns ``(job, outcome, error_message)``.

        ``job`` is ``None`` when a job is already running or no build is due (and ``force`` is
        false). ``outcome`` is the holder of THIS build's :class:`BuildResult` — callers should
        read it instead of :attr:`build_outcome`, which a later build replaces. ``error_message``
        describes why no job was started, or ``None`` on success.
        """
        reason = self._ctx.manager.needs_build()
        if reason is None and not force:
            return None, None, None
        job, outcome = self._start_build(reason, force=force)
        if job is None:
            return None, None, "a build job is already running"
        return job, outcome, None
