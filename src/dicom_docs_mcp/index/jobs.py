"""The background job runner of the build (plan §5.3; iteration It11).

:class:`JobRunner` runs one build function on a daemon thread and reports its progress through a
:class:`Job`: the current stage, a monotonic ``done`` count, the total, the last message, the start
and finish times and the error when the function raised. One job runs at a time — a second
:meth:`JobRunner.run` raises :class:`JobBusyError`. The state is persisted to ``state.json`` under
the distinct key ``"job"`` through :func:`dicom_docs_mcp.source.check.load_state` /
:func:`~dicom_docs_mcp.source.check.save_state`, so an edition check and a build share the file;
the job read-modify-write runs under :data:`_PERSIST_LOCK` and the file is written atomically.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Final

from dicom_docs_mcp.source.check import load_state, save_state

__all__ = ["ProgressFn", "JobBusyError", "Job", "JobRunner", "JobState", "load_job_state"]

logger: Final = logging.getLogger("dicom_docs_mcp.index.jobs")

ProgressFn = Callable[[int, int, str], None]
"""A build progress callback ``(done, total, message)``; ``message`` is ``"<stage>: <detail>"``."""

JOB_STATE_KEY: Final = "job"
"""Key of the job state inside ``state.json`` (distinct from the edition-check keys)."""

_PERSIST_LOCK: Final = threading.Lock()
"""Serializes the load-merge-save of ``state.json`` so two job writers cannot clobber each other;
:func:`dicom_docs_mcp.source.check.save_state` callers share the file but not this lock."""


def _utc_now() -> str:
    """Return the current UTC time as an ISO-8601 string."""
    return datetime.now(UTC).isoformat()


class JobBusyError(RuntimeError):
    """Raised when a second job is started while one is still running."""


@dataclass(frozen=True, slots=True)
class JobState:
    """One snapshot of a job's progress; every field survives a JSON round trip."""

    stage: str = ""
    """Stage name parsed from the message before the first ``":"``; ``""`` before any progress."""

    done: int = 0
    """Units completed so far; never decreases within one job."""

    total: int = 0
    """Units the job plans to complete; it may grow when a stage discovers more work."""

    message: str = ""
    """The last progress message, ``"<stage>: <detail>"``."""

    started_at: str = ""
    """ISO-8601 time the job started."""

    finished_at: str | None = None
    """ISO-8601 time the job finished, or ``None`` while it runs."""

    error: str | None = None
    """``"<ExceptionType>: <message>"`` of the failure, or ``None`` on success."""

    def to_json(self) -> dict[str, object]:
        """Return the JSON-ready form stored under the ``"job"`` key of ``state.json``."""
        return {
            "stage": self.stage,
            "done": self.done,
            "total": self.total,
            "message": self.message,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "error": self.error,
        }

    @classmethod
    def from_json(cls, data: Mapping[str, object]) -> JobState:
        """Return a state from its JSON form; a missing or wrong-typed field falls back to a
        default instead of raising."""
        return cls(
            stage=_text(data, "stage"),
            done=_number(data, "done"),
            total=_number(data, "total"),
            message=_text(data, "message"),
            started_at=_text(data, "started_at"),
            finished_at=_text(data, "finished_at") or None,
            error=_text(data, "error") or None,
        )


def _text(data: Mapping[str, object], key: str) -> str:
    """Return ``data[key]`` as a string, or ``""`` when it is absent or not a string."""
    value = data.get(key)
    return value if isinstance(value, str) else ""


def _number(data: Mapping[str, object], key: str) -> int:
    """Return ``data[key]`` as an int, or ``0`` when it is absent or not an integer."""
    value = data.get(key)
    if isinstance(value, bool) or not isinstance(value, int):
        return 0
    return value


class Job:
    """The handle of one running or finished job; its state is snapshotted under a lock."""

    __slots__ = ("_event", "_lock", "_on_update", "_state")

    _lock: threading.Lock
    _event: threading.Event
    _state: JobState
    _on_update: Callable[[Job], None] | None

    def __init__(self, on_update: Callable[[Job], None] | None = None) -> None:
        """Start a job at the current time; ``on_update`` runs on every state change and finish."""
        self._lock = threading.Lock()
        self._event = threading.Event()
        self._state = JobState(started_at=_utc_now())
        self._on_update = on_update

    @property
    def state(self) -> JobState:
        """Return the current state snapshot."""
        with self._lock:
            return self._state

    @property
    def finished(self) -> bool:
        """Return True once the job function returned or raised."""
        return self._event.is_set()

    def wait(self, timeout: float | None = None) -> bool:
        """Block until the job finishes; return whether it finished within ``timeout``."""
        return self._event.wait(timeout)

    def _progress(self, done: int, total: int, message: str) -> None:
        """Apply one progress report; ``done`` never goes back and every change persists."""
        with self._lock:
            previous = self._state
            stage, _, _detail = message.partition(":")
            stage = stage.strip()
            state = replace(
                previous,
                stage=stage,
                done=max(previous.done, done),
                total=max(previous.total, total),
                message=message,
            )
            self._state = state
            changed = state != previous
        if changed and self._on_update is not None:
            self._on_update(self)

    def _finish(self, error: str | None) -> None:
        """Record the finish time and the error, persist the final state and wake the waiters;
        the event is set even when the state update or the callback fails, so the runner never
        stays busy."""
        try:
            with self._lock:
                self._state = replace(self._state, finished_at=_utc_now(), error=error)
            if self._on_update is not None:
                self._on_update(self)
        finally:
            self._event.set()


class JobRunner:
    """Runs one build function at a time on a daemon thread and persists its state."""

    __slots__ = ("_job", "_lock", "_persist", "_state_path")

    _state_path: Path
    _persist: bool
    _lock: threading.Lock
    _job: Job | None

    def __init__(self, state_path: Path, *, persist: bool = True) -> None:
        """Bind the runner to ``state_path``; ``persist=False`` keeps the state in memory only."""
        self._state_path = Path(state_path)
        self._persist = persist
        self._lock = threading.Lock()
        self._job = None

    def run(self, fn: Callable[[ProgressFn], None]) -> Job:
        """Start ``fn(progress)`` on a daemon thread and return its :class:`Job`.

        Raises:
            JobBusyError: when a previous job of this runner has not finished yet.
        """
        with self._lock:
            if self._job is not None and not self._job.finished:
                raise JobBusyError(
                    "a build job is already running; wait for it with job.wait() or check its "
                    "state before starting another one"
                )
            job = Job(on_update=self._persist_job)
            self._job = job
        self._persist_job(job)
        threading.Thread(
            target=self._work, args=(fn, job), name="dicom-docs-job", daemon=True
        ).start()
        return job

    def _work(self, fn: Callable[[ProgressFn], None], job: Job) -> None:
        """Run the job function, turning any exception into the ``error`` of the state; the job
        finishes even on a ``BaseException`` so the runner never stays busy."""
        error: str | None = None
        try:
            fn(job._progress)
        except Exception as exc:
            logger.error("the build job failed: %s", exc, exc_info=True)
            error = f"{type(exc).__name__}: {exc}"
        finally:
            job._finish(error)

    def _persist_job(self, job: Job) -> None:
        """Write the job state under the ``"job"`` key of ``state.json``, keeping other keys;
        the read-modify-write runs under :data:`_PERSIST_LOCK` so concurrent job writers merge
        instead of clobbering."""
        if not self._persist:
            return
        with _PERSIST_LOCK:
            try:
                state = load_state(self._state_path)
                state[JOB_STATE_KEY] = job.state.to_json()
                save_state(self._state_path, state)
            except (OSError, TypeError, ValueError) as exc:
                logger.warning("could not persist the job state to %s: %s", self._state_path, exc)


def load_job_state(path: Path) -> JobState | None:
    """Return the persisted job state at ``path``, or ``None`` when there is none."""
    data = load_state(path).get(JOB_STATE_KEY)
    if not isinstance(data, Mapping):
        return None
    try:
        return JobState.from_json(data)
    except (TypeError, ValueError):
        return None
