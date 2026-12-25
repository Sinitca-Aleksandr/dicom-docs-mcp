"""Tests of the It15 lifecycle and ``update_documentation`` tool (plan §5.12; iteration It15).

Every test uses a fake clock (injectable ``now``/``sleep``), an in-memory :class:`Client` and a
fake-provider index in ``tmp_path`` — no real sleeps, no network, and never the real active index
under ``.cache/index/``. The wait loop (:func:`~dicom_docs_mcp.server.tools.update._await_job`) is
driven with a controllable fake job and a recording progress callback, so ``report_progress`` calls
are asserted directly.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Final

import pytest
from fastmcp import Client
from pydantic import SecretStr

from dicom_docs_mcp.index.jobs import Job, JobRunner, JobState, ProgressFn
from dicom_docs_mcp.index.manager import BuildReason, IndexManager
from dicom_docs_mcp.index.pipeline import BuildResult
from dicom_docs_mcp.server.app import create_app
from dicom_docs_mcp.server.context import ServerContext
from dicom_docs_mcp.server.http import BearerAuthMiddleware, register_health_route
from dicom_docs_mcp.server.lifecycle import ServerLifecycle
from dicom_docs_mcp.server.tools.update import _await_job
from dicom_docs_mcp.source.check import save_state
from tests.unit.server.conftest import EDITION

_NEW_EDITION: Final = "2027b"
"""Edition a rewritten pointer names in the instructions-refresh test."""


class FakeClock:
    """A controllable clock: :meth:`sleep` advances the time without any real waiting."""

    def __init__(self, start: datetime | None = None) -> None:
        self._now = start if start is not None else datetime(2026, 1, 1, tzinfo=UTC)
        self.sleep_calls: list[float] = []

    def now(self) -> datetime:
        return self._now

    def sleep(self, seconds: float) -> None:
        self.sleep_calls.append(seconds)
        self._now += timedelta(seconds=seconds)

    async def async_sleep(self, seconds: float) -> None:
        self.sleep(seconds)


class FakeJob(Job):
    """A :class:`Job` whose :attr:`finished` flips only after ``finish_after`` polls."""

    def __init__(self, finish_after: int, state: JobState | None = None) -> None:
        super().__init__()
        self._finish_after = finish_after
        self._polls = 0
        self._state = (
            state
            if state is not None
            else JobState(
                stage="extract",
                done=0,
                total=10,
                message="extract: 0/10",
                started_at="2026-01-01T00:00:00+00:00",
            )
        )

    @property
    def finished(self) -> bool:
        self._polls += 1
        return self._polls > self._finish_after


class FakeRunner(JobRunner):
    """A :class:`JobRunner` that returns one fixed :class:`FakeJob` instead of running anything."""

    def __init__(self, job: FakeJob) -> None:
        super().__init__(Path("fake-state.json"), persist=False)
        self._fake_job = job
        self.runs: list[Any] = []

    def run(self, fn: Callable[[ProgressFn], None]) -> Job:
        self.runs.append(fn)
        return self._fake_job


class RecordingReport:
    """An async progress reporter that records every ``(done, total, message)`` call."""

    def __init__(self) -> None:
        self.calls: list[tuple[int, int, str]] = []

    async def __call__(self, done: int, total: int, message: str) -> None:
        self.calls.append((done, total, message))


# --- _await_job: the wait loop (fake clock, fake job, recording report) --------------------------


async def test_await_job_finishes_and_reports_progress() -> None:
    """A job that finishes is awaited; progress is reported at least once (§5.12)."""
    clock = FakeClock()
    job = FakeJob(finish_after=2)
    report = RecordingReport()
    finished = await _await_job(
        job, now=clock.now, sleep=clock.async_sleep, timeout=30, report=report
    )
    assert finished is True
    assert len(report.calls) >= 1, "progress must be reported while waiting"
    assert all(0 <= c[0] for c in report.calls)


async def test_await_job_times_out_and_reports_progress() -> None:
    """A job that never finishes times out; progress is still reported (§5.12)."""
    clock = FakeClock()
    job = FakeJob(finish_after=10_000)
    report = RecordingReport()
    finished = await _await_job(
        job, now=clock.now, sleep=clock.async_sleep, timeout=5, report=report
    )
    assert finished is False
    assert len(report.calls) >= 1
    # The fake clock advanced by the poll interval each iteration; no real time passed.
    assert clock.sleep_calls and all(s == 1.0 for s in clock.sleep_calls)


# --- lifecycle: startup, build decisions, edition checks ----------------------------------------


def test_lifecycle_start_is_nonblocking(
    empty_ctx: ServerContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``start()`` returns immediately; it spawns daemon threads instead of blocking (§5.12)."""
    # No build is due and the edition check is stubbed, so start() only warms up the fake
    # provider on a daemon thread and returns without blocking or touching the network.
    monkeypatch.setattr(IndexManager, "needs_build", lambda self: None)
    monkeypatch.setattr(ServerLifecycle, "_queue_edition_check", lambda self: None)
    lifecycle = ServerLifecycle(empty_ctx)
    lifecycle.start()
    assert lifecycle.job is None, "no build is due, so no job is started"


def test_start_build_up_to_date_returns_no_job(
    empty_ctx: ServerContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With no build due and ``force=False``, ``start_build`` reports up to date (no job)."""
    monkeypatch.setattr(IndexManager, "needs_build", lambda self: None)
    lifecycle = ServerLifecycle(empty_ctx)
    job, error = lifecycle.start_build(force=False)
    assert job is None
    assert error is None


def test_start_build_force_starts_job(
    empty_ctx: ServerContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With ``force=True`` a job starts even when no build is due (§5.12 force semantics)."""
    monkeypatch.setattr(IndexManager, "needs_build", lambda self: None)
    runner = FakeRunner(FakeJob(finish_after=1))
    lifecycle = ServerLifecycle(empty_ctx, runner=runner)
    job, error = lifecycle.start_build(force=True)
    assert job is not None
    assert error is None
    assert len(runner.runs) == 1


def test_config_changed_starts_background_rebuild(
    empty_ctx: ServerContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A ``config_changed`` reason makes ``start()`` kick off a background rebuild (§5.3, §5.12)."""
    monkeypatch.setattr(IndexManager, "needs_build", lambda self: BuildReason.CONFIG_CHANGED)

    def fake_build(
        self: IndexManager,
        reason: BuildReason | None = None,
        *,
        force: bool = False,
        progress: Any = None,
    ) -> BuildResult:
        return BuildResult(
            key="k",
            edition="e",
            downloaded=0,
            reused=0,
            extracted=0,
            chunked=0,
            embedded=0,
            chunks=0,
            duration_seconds=0.0,
        )

    monkeypatch.setattr(IndexManager, "build", fake_build)
    monkeypatch.setattr(IndexManager, "active", lambda self: None)
    # Avoid the edition-check daemon thread (and any network) during this test.
    monkeypatch.setattr(ServerLifecycle, "_queue_edition_check", lambda self: None)
    lifecycle = ServerLifecycle(empty_ctx)
    lifecycle.start()
    # The job handle is set synchronously; the build runs on a daemon thread.
    assert lifecycle.job is not None


def test_check_edition_honours_ttl(empty_ctx: ServerContext) -> None:
    """A cached check younger than the interval is returned without a network call (§5.12)."""
    clock = FakeClock(start=datetime(2026, 6, 1, 12, 0, 0, tzinfo=UTC))
    # A state file whose checked_at is one hour old (inside the 24 h default interval).
    checked_at = (clock.now() - timedelta(hours=1)).isoformat()
    save_state(empty_ctx.config.state_path, {"edition": "2026a", "checked_at": checked_at})
    lifecycle = ServerLifecycle(empty_ctx, now=clock.now)
    check = lifecycle.check_edition()
    assert check is not None
    assert check.error is None, "a TTL hit must not attempt the network"
    assert check.remote_edition == "2026a"
    assert check.changed is False


def test_check_edition_never_raises(
    empty_ctx: ServerContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failing edition check is best-effort and never propagates an exception (§5.12)."""

    def boom(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("network down")

    monkeypatch.setattr("dicom_docs_mcp.server.lifecycle.check_remote_edition", boom)
    lifecycle = ServerLifecycle(empty_ctx)
    # check_edition swallows the failure and returns None; it must not raise.
    result = lifecycle.check_edition()
    assert result is None


# --- update_documentation tool end-to-end (in-memory Client) -------------------------------------


async def test_update_tool_up_to_date_and_reports_update_available(
    empty_ctx: ServerContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With a current index the tool returns ``up_to_date`` and carries ``update_available``."""
    monkeypatch.setattr(IndexManager, "needs_build", lambda self: None)
    # The edition check is best-effort; stub it so the test never touches the network.
    monkeypatch.setattr(ServerLifecycle, "check_edition", lambda self: None)
    lifecycle = ServerLifecycle(empty_ctx)
    app = create_app(empty_ctx, lifecycle=lifecycle)
    async with Client(app) as client:
        result = await client.call_tool("update_documentation", {"force": False})
    assert result.structured_content is not None
    data = result.structured_content
    assert data["up_to_date"] is True
    assert data["started"] is False
    assert "update_available" in data, "update_available must be present in the result"


async def test_update_tool_already_running(
    empty_ctx: ServerContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A second call while a job runs returns ``already_running`` (§5.12)."""
    runner = FakeRunner(FakeJob(finish_after=10_000))  # never finishes within the test
    # empty_ctx has no index, so needs_build() naturally reports NO_INDEX and a job starts.
    monkeypatch.setattr(ServerLifecycle, "check_edition", lambda self: None)
    lifecycle = ServerLifecycle(empty_ctx, runner=runner)
    app = create_app(empty_ctx, lifecycle=lifecycle)
    async with Client(app) as client:
        first = await client.call_tool("update_documentation", {"wait": False})
        second = await client.call_tool("update_documentation", {"wait": False})
    assert first.structured_content is not None
    assert first.structured_content["started"] is True
    assert second.structured_content is not None
    assert second.structured_content["already_running"] is True


# --- instructions refresh ------------------------------------------------------------------------


def test_instructions_refreshed_after_edition_change(ctx: ServerContext) -> None:
    """The MCP ``instructions`` are refreshed from the active edition after a change (§5.12)."""
    lifecycle = ServerLifecycle(ctx)
    app = create_app(ctx, lifecycle=lifecycle)
    assert app.instructions is not None
    assert EDITION in app.instructions
    # Point CURRENT.json at a different edition, then refresh.
    ctx.config.current_pointer.write_text(
        json.dumps({"key": f"{_NEW_EDITION}-deadbeef"}), encoding="utf-8"
    )
    lifecycle._refresh_instructions()
    assert app.instructions is not None
    assert _NEW_EDITION in app.instructions
    assert EDITION not in app.instructions


# --- health endpoint + bearer auth --------------------------------------------------------------


async def test_health_route_returns_status_json(ctx: ServerContext) -> None:
    """``GET /health`` returns the §5.11 ``get_status`` JSON built by :func:`build_status`."""
    import httpx

    app = create_app(ctx)
    register_health_route(app, ctx)
    starlette_app = app.http_app()
    transport = httpx.ASGITransport(app=starlette_app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        response = await client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert "index" in data
    assert data["index"]["status"] in ("ready", "building", "missing", "error")


async def _call_middleware(mw: BearerAuthMiddleware, path: str, auth: str | None) -> int | None:
    """Call ``mw`` with one HTTP scope; return the response status, or ``None`` when it passed
    through to the inner app without sending a response."""

    async def receive() -> Any:
        return {"type": "http.request"}

    sent: list[dict[str, Any]] = []

    async def send(message: Any) -> None:
        sent.append(message)

    headers: list[tuple[bytes, bytes]] = []
    if auth is not None:
        headers.append((b"authorization", auth.encode("utf-8")))
    scope: dict[str, Any] = {"type": "http", "path": path, "headers": headers}
    await mw(scope, receive, send)
    return next((m["status"] for m in sent if m.get("type") == "http.response.start"), None)


async def test_bearer_auth_passes_when_token_empty() -> None:
    """With an empty token the middleware is a pass-through (no auth configured)."""
    reached: list[str] = []

    async def app(scope: Any, receive: Any, send: Any) -> None:
        reached.append(scope.get("path", ""))

    mw = BearerAuthMiddleware(app, SecretStr(""))
    status = await _call_middleware(mw, "/mcp", None)
    assert status is None
    assert reached == ["/mcp"]


async def test_bearer_auth_rejects_missing_and_wrong_token() -> None:
    """A configured token challenges requests without a matching ``Bearer`` header (401)."""
    reached: list[str] = []

    async def app(scope: Any, receive: Any, send: Any) -> None:
        reached.append(scope.get("path", ""))

    mw = BearerAuthMiddleware(app, SecretStr("s3cret"))
    assert await _call_middleware(mw, "/mcp", None) == 401
    assert await _call_middleware(mw, "/mcp", "Bearer wrong") == 401
    assert reached == [], "the inner app must not be reached on a rejected request"


async def test_bearer_auth_accepts_correct_token_and_health() -> None:
    """The correct token passes; ``/health`` is never challenged (§5.12)."""
    reached: list[str] = []

    async def app(scope: Any, receive: Any, send: Any) -> None:
        reached.append(scope.get("path", ""))

    mw = BearerAuthMiddleware(app, SecretStr("s3cret"))
    assert await _call_middleware(mw, "/mcp", "Bearer s3cret") is None
    assert await _call_middleware(mw, "/health", None) is None
    assert reached == ["/mcp", "/health"]
