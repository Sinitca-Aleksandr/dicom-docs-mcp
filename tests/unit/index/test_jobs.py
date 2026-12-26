"""Unit tests of the It11 job runner (plan §5.3).

The job functions block on ``threading.Event`` gates instead of sleeping, so the tests never
depend on timing; the state assertions run after ``Job.wait`` or after a gate the worker set.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Final

import pytest

from dicom_docs_mcp.index.jobs import Job, JobBusyError, JobRunner, ProgressFn, load_job_state

TIMEOUT: Final = 5.0
"""Generous wait bound; the gates make the real waits instantaneous."""


def test_run_reports_progress_and_finishes(tmp_path: Path) -> None:
    """A job reports its stages and finishes with ``error = None`` and a finish time."""
    runner = JobRunner(tmp_path / "state.json", persist=False)
    gate = threading.Event()
    progressed = threading.Event()

    def work(progress: ProgressFn) -> None:
        progress(0, 2, "download: part06")
        progressed.set()
        gate.wait(TIMEOUT)
        progress(1, 2, "finalize: ready")

    job = runner.run(work)
    assert progressed.wait(TIMEOUT)
    assert job.state.stage == "download"
    assert job.state.done == 0
    gate.set()
    assert job.wait(TIMEOUT)
    state = job.state
    assert state.stage == "finalize"
    assert state.done == 1
    assert state.total == 2
    assert state.message == "finalize: ready"
    assert state.error is None
    assert state.started_at
    assert state.finished_at


def test_done_is_monotonic(tmp_path: Path) -> None:
    """A late report with a lower ``done`` never moves the counter back."""
    runner = JobRunner(tmp_path / "state.json", persist=False)
    gate = threading.Event()
    progressed = threading.Event()

    def work(progress: ProgressFn) -> None:
        progress(5, 10, "embed: batch 5")
        progressed.set()
        gate.wait(TIMEOUT)
        progress(3, 10, "embed: batch 3")

    job = runner.run(work)
    assert progressed.wait(TIMEOUT)
    gate.set()
    assert job.wait(TIMEOUT)
    assert job.state.done == 5


def test_busy_runner_raises_job_busy_error(tmp_path: Path) -> None:
    """A second run while one is active raises ``JobBusyError``; after the finish a new job
    starts."""
    runner = JobRunner(tmp_path / "state.json", persist=False)
    gate = threading.Event()
    started = threading.Event()

    def work(progress: ProgressFn) -> None:
        started.set()
        gate.wait(TIMEOUT)

    job = runner.run(work)
    assert started.wait(TIMEOUT)
    with pytest.raises(JobBusyError):
        runner.run(lambda progress: None)
    gate.set()
    assert job.wait(TIMEOUT)
    second = runner.run(lambda progress: None)
    assert second.wait(TIMEOUT)


def test_failure_is_recorded_in_the_state(tmp_path: Path) -> None:
    """A raising job finishes with the exception type and message in ``error``."""
    runner = JobRunner(tmp_path / "state.json", persist=False)
    gate = threading.Event()

    def work(progress: ProgressFn) -> None:
        gate.wait(TIMEOUT)
        raise RuntimeError("the source exploded")

    job = runner.run(work)
    gate.set()
    assert job.wait(TIMEOUT)
    state = job.state
    assert state.error is not None
    assert "RuntimeError" in state.error
    assert "the source exploded" in state.error
    assert state.finished_at is not None


def test_state_is_persisted_under_the_job_key(tmp_path: Path) -> None:
    """The state lands in ``state.json`` under ``"job"`` and reloads with ``load_job_state``."""
    state_path = tmp_path / "state.json"
    runner = JobRunner(state_path, persist=True)
    gate = threading.Event()
    progressed = threading.Event()

    def work(progress: ProgressFn) -> None:
        progress(1, 3, "extract: PS3.06")
        progressed.set()
        gate.wait(TIMEOUT)

    job = runner.run(work)
    assert progressed.wait(TIMEOUT)
    loaded = load_job_state(state_path)
    assert loaded is not None
    assert loaded.stage == "extract"
    assert loaded.done == 1
    assert loaded.total == 3
    assert loaded.error is None
    assert loaded.finished_at is None
    gate.set()
    assert job.wait(TIMEOUT)
    loaded = load_job_state(state_path)
    assert loaded is not None
    assert loaded.error is None
    assert loaded.finished_at is not None


def test_persistence_keeps_the_other_state_keys(tmp_path: Path) -> None:
    """The edition-check keys of ``state.json`` survive a job run."""
    state_path = tmp_path / "state.json"
    state_path.write_text(
        json.dumps({"edition": "2026e", "checked_at": "2026-01-01T00:00:00+00:00"}),
        encoding="utf-8",
    )
    runner = JobRunner(state_path, persist=True)
    job = runner.run(lambda progress: None)
    assert job.wait(TIMEOUT)
    data = json.loads(state_path.read_text(encoding="utf-8"))
    assert data["edition"] == "2026e"
    assert data["checked_at"] == "2026-01-01T00:00:00+00:00"
    assert "job" in data


def test_load_job_state_returns_none_without_a_job(tmp_path: Path) -> None:
    """A missing or job-less state file gives ``None`` instead of raising."""
    assert load_job_state(tmp_path / "absent.json") is None
    state_path = tmp_path / "state.json"
    state_path.write_text(json.dumps({"edition": "2026e"}), encoding="utf-8")
    assert load_job_state(state_path) is None


def test_base_exception_still_finishes_the_job(tmp_path: Path) -> None:
    """A ``BaseException`` in the job function still marks the job finished, so the runner never
    stays busy; only ``Exception`` failures are recorded in ``error``."""

    class Boom(BaseException):
        """Stands in for an interpreter-level shutdown."""

    runner = JobRunner(tmp_path / "state.json", persist=False)
    gate = threading.Event()

    def work(progress: ProgressFn) -> None:
        gate.wait(TIMEOUT)
        raise Boom()

    def swallow(args: threading.ExceptHookArgs) -> None:
        """Drop the escaped ``Boom``; the thread crash is the point of the test, not noise."""

    original = threading.excepthook
    threading.excepthook = swallow
    try:
        job = runner.run(work)
        gate.set()
        assert job.wait(TIMEOUT)
        assert job.state.finished_at is not None
        assert job.state.error is None
        second = runner.run(lambda progress: None)
        assert second.wait(TIMEOUT)
    finally:
        threading.excepthook = original


def test_finish_wakes_waiters_when_the_callback_fails() -> None:
    """A raising ``on_update`` callback still sets the finish event, so the runner never stays
    busy with a job whose final persistence exploded."""

    def boom(job: Job) -> None:
        raise RuntimeError("the callback exploded")

    job = Job(on_update=boom)
    with pytest.raises(RuntimeError):
        job._finish(None)
    assert job.finished
