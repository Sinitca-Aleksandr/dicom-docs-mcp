"""Tests of the It15 lifecycle and ``update_documentation`` tool (plan §5.12; iteration It15).

Every test uses a fake clock (injectable ``now``/``sleep``), an in-memory :class:`Client` and a
fake-provider index in ``tmp_path`` — no real sleeps, no network, and never the real active index
under ``.cache/index/``. The wait loop (:func:`~dicom_docs_mcp.server.tools.update._await_job`) is
driven with a controllable fake job and a recording progress callback, so ``report_progress`` calls
are asserted directly.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from collections.abc import Callable
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Final

import pytest
from fastmcp import Client
from pydantic import SecretStr

from dicom_docs_mcp.config import LoadedConfig, load_config
from dicom_docs_mcp.embedding.fake import FakeEmbedding
from dicom_docs_mcp.index.jobs import (
    Job,
    JobBusyError,
    JobRunner,
    JobState,
    ProgressFn,
    load_job_state,
)
from dicom_docs_mcp.index.manager import BuildReason, IndexManager
from dicom_docs_mcp.index.pipeline import BuildResult, IndexSpec
from dicom_docs_mcp.server.app import create_app
from dicom_docs_mcp.server.context import ServerContext
from dicom_docs_mcp.server.http import BearerAuthMiddleware, register_health_route
from dicom_docs_mcp.server.lifecycle import ServerLifecycle, _BuildOutcome
from dicom_docs_mcp.server.tools.update import _await_job
from dicom_docs_mcp.source import check as check_module
from dicom_docs_mcp.source.check import (
    check_remote_edition,
    load_state,
    merge_save_state,
    save_state,
)
from dicom_docs_mcp.source.discovery import EditionInfo
from tests.unit.server.conftest import DIM, EDITION, PART, _isolated_env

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

    def wait(self, timeout: float | None = None) -> bool:
        """Settle the job like :attr:`finished` does and set the event; return ``True``.

        The fake job has no real time, so the wait never blocks and ``timeout`` is accepted only
        for signature compatibility; a job that must TIME OUT is driven through
        :func:`~dicom_docs_mcp.server.tools.update._await_job` with the fake clock instead.
        """
        while self._polls <= self._finish_after:
            self._polls += 1
        self._event.set()
        return True


class FakeRunner(JobRunner):
    """A :class:`JobRunner` that returns one fixed :class:`FakeJob` instead of running anything.

    With ``raise_busy=True`` every :meth:`run` raises :class:`JobBusyError`, exercising the
    busy-catch of :meth:`ServerLifecycle._start_build` (It15 reviewer finding #9d).
    """

    def __init__(self, job: FakeJob, *, raise_busy: bool = False) -> None:
        super().__init__(Path("fake-state.json"), persist=False)
        self._fake_job = job
        self._raise_busy = raise_busy
        self.runs: list[Any] = []

    def run(self, fn: Callable[[ProgressFn], None]) -> Job:
        if self._raise_busy:
            raise JobBusyError("a build job is already running")
        self.runs.append(fn)
        return self._fake_job


class RecordingReport:
    """An async progress reporter that records every ``(done, total, message)`` call."""

    def __init__(self) -> None:
        self.calls: list[tuple[int, int, str]] = []

    async def __call__(self, done: int, total: int, message: str) -> None:
        self.calls.append((done, total, message))


def _seed_config_hash(ctx: ServerContext) -> None:
    """Write the ``config_hash`` of the active index into its ``meta`` table.

    The real build seeds it in ``_seed_spec_meta``; the conftest corpus builder skips it, so the
    tests that need a *current* index (``needs_build() is None``) seed it here (plan §5.3).
    """
    handle = ctx.manager.active()
    assert handle is not None, "the ctx fixture must hold a readable index"
    key = handle.key
    handle.close()
    spec = IndexSpec.from_config(
        ctx.config,
        edition=key.split("-", 1)[0],
        embedding_fingerprint=ctx.provider.fingerprint(),
    )
    conn = sqlite3.connect(ctx.config.index_dir / key / "index.db")
    try:
        conn.execute(
            "INSERT INTO meta(key, value) VALUES(?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            ("config_hash", spec.config_hash),
        )
        conn.commit()
    finally:
        conn.close()


def _write_fresh_state(ctx: ServerContext) -> None:
    """Record a just-checked remote edition equal to the active one (a TTL hit, no network)."""
    save_state(
        ctx.config.state_path,
        {"edition": EDITION, "checked_at": datetime.now(UTC).isoformat()},
    )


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
    """``start()`` returns while the startup thread is still deciding (§5.12; It15 reviewer #9c).

    ``needs_build`` is gated on an event the test holds: a synchronous ``start()`` would block
    here until the gate times out, so the elapsed-time assertion below only passes when the whole
    startup sequence — including the build decision — runs on a daemon thread.
    """
    decided = threading.Event()
    gate = threading.Event()

    def gated_needs_build(self: IndexManager) -> BuildReason | None:
        decided.set()
        gate.wait(timeout=5)
        return None

    monkeypatch.setattr(IndexManager, "needs_build", gated_needs_build)
    monkeypatch.setattr(ServerLifecycle, "_queue_edition_check", lambda self: None)
    lifecycle = ServerLifecycle(empty_ctx)
    began = time.monotonic()
    lifecycle.start()
    elapsed = time.monotonic() - began
    assert elapsed < 1.0, "start() must not wait for the build decision"
    assert decided.wait(timeout=5), "the startup thread must run needs_build"
    assert not lifecycle.wait_for_startup(timeout=0.0), "the decision is still gated"
    gate.set()
    assert lifecycle.wait_for_startup(timeout=5), "the startup sequence must finish"
    assert lifecycle.job is None, "no build is due, so no job is started"


def test_start_build_up_to_date_returns_no_job(
    empty_ctx: ServerContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With no build due and ``force=False``, ``start_build`` reports up to date (no job)."""
    monkeypatch.setattr(IndexManager, "needs_build", lambda self: None)
    lifecycle = ServerLifecycle(empty_ctx)
    job, outcome, error = lifecycle.start_build(force=False)
    assert job is None
    assert outcome is None
    assert error is None


def test_start_build_force_starts_job(
    empty_ctx: ServerContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With ``force=True`` a job starts even when no build is due (§5.12 force semantics)."""
    monkeypatch.setattr(IndexManager, "needs_build", lambda self: None)
    runner = FakeRunner(FakeJob(finish_after=1))
    lifecycle = ServerLifecycle(empty_ctx, runner=runner)
    job, outcome, error = lifecycle.start_build(force=True)
    assert job is not None
    assert outcome is not None, "start_build must hand out the captured outcome holder (#7)"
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
    # The startup thread decides and starts the job; wait for it instead of sleeping.
    assert lifecycle.wait_for_startup(timeout=5), "the startup thread must finish the decision"
    job = lifecycle.job
    assert job is not None
    assert job.wait(timeout=10), "the fake build must finish promptly"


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
    # No separator at all: the whole header is one (wrong) token, not a scheme.
    assert await _call_middleware(mw, "/mcp", "Bearers3cret") == 401
    assert reached == [], "the inner app must not be reached on a rejected request"


async def test_bearer_auth_accepts_correct_token_and_health() -> None:
    """The correct token passes; the scheme is case-insensitive (RFC 7235); ``/health`` is
    never challenged (§5.12; It15 reviewer finding #5)."""
    reached: list[str] = []

    async def app(scope: Any, receive: Any, send: Any) -> None:
        reached.append(scope.get("path", ""))

    mw = BearerAuthMiddleware(app, SecretStr("s3cret"))
    assert await _call_middleware(mw, "/mcp", "Bearer s3cret") is None
    assert await _call_middleware(mw, "/mcp", "bearer s3cret") is None
    assert await _call_middleware(mw, "/mcp", "BEARER s3cret") is None
    assert await _call_middleware(mw, "/health", None) is None
    assert reached == ["/mcp", "/mcp", "/mcp", "/health"]


# --- end-to-end contract checks: the real needs_build, the real http_app, the tool wait loop ------


async def test_http_app_bearer_gate_end_to_end(ctx: ServerContext) -> None:
    """The bearer middleware gates a real ``http_app`` at runtime, not only in isolation.

    ``serve`` hands ``[Middleware(BearerAuthMiddleware, token=...)]`` to ``mcp.run``, which
    forwards it to ``http_app``; this drives that app through ASGI: ``/health`` stays exempt and
    returns the status JSON, the MCP path challenges a missing or wrong token with 401, and a
    correct token reaches the router (§5.12; It15 open issue (e)).
    """
    import httpx
    from starlette.middleware import Middleware

    app = create_app(ctx)
    register_health_route(app, ctx)
    middleware = [Middleware(BearerAuthMiddleware, token=SecretStr("s3cret"))]
    starlette_app = app.http_app(middleware=middleware)
    mcp_path = str(starlette_app.state.path)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=starlette_app), base_url="http://testserver"
    ) as client:
        health = await client.get("/health")
        assert health.status_code == 200
        assert "index" in health.json()
        assert (await client.get(mcp_path)).status_code == 401
        wrong = await client.get(mcp_path, headers={"Authorization": "Bearer wrong"})
        assert wrong.status_code == 401
        passed = await client.get("/no-such-route", headers={"Authorization": "Bearer s3cret"})
        assert passed.status_code == 404, "a correct token must reach the router, not the gate"
        with_token = await client.get("/health", headers={"Authorization": "Bearer s3cret"})
        assert with_token.status_code == 200


async def test_update_tool_up_to_date_natural_path(ctx: ServerContext) -> None:
    """With a current index and a fresh edition check the tool reports ``up_to_date`` — without
    stubbing ``needs_build`` (the real manager decides; plan §5.11, §5.12)."""
    _seed_config_hash(ctx)
    _write_fresh_state(ctx)
    assert ctx.manager.needs_build() is None, "the seeded index must be current"
    lifecycle = ServerLifecycle(ctx)
    app = create_app(ctx, lifecycle=lifecycle)
    async with Client(app) as client:
        result = await client.call_tool("update_documentation", {"force": False})
    assert result.structured_content is not None
    data = result.structured_content
    assert data["up_to_date"] is True
    assert data["started"] is False
    assert data["job"] is None
    assert data["previous_edition"] == EDITION
    assert data["update_available"] is False, "the remote edition equals the active one"
    assert lifecycle.job is None, "no job may start when the index is up to date"


async def test_update_tool_force_rebuilds_when_up_to_date(
    ctx: ServerContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``force=true`` starts a rebuild even when the index is current (§5.11 force semantics)."""
    _seed_config_hash(ctx)
    _write_fresh_state(ctx)
    calls: list[tuple[BuildReason | None, bool]] = []

    def fake_build(
        self: IndexManager,
        reason: BuildReason | None = None,
        *,
        force: bool = False,
        progress: Any = None,
    ) -> BuildResult:
        calls.append((reason, force))
        return BuildResult(
            key="2026z-aaaaaaaa",
            edition=EDITION,
            downloaded=0,
            reused=1,
            extracted=1,
            chunked=1,
            embedded=0,
            chunks=5,
            duration_seconds=0.0,
        )

    monkeypatch.setattr(IndexManager, "build", fake_build)
    lifecycle = ServerLifecycle(ctx)
    app = create_app(ctx, lifecycle=lifecycle)
    async with Client(app) as client:
        result = await client.call_tool("update_documentation", {"force": True, "wait": False})
    assert result.structured_content is not None
    data = result.structured_content
    assert data["started"] is True
    assert data["up_to_date"] is False
    assert data["job"] is not None
    job = lifecycle.job
    assert job is not None
    assert job.wait(timeout=10), "the fake build must finish promptly"
    assert calls == [(None, True)], "force must rebuild with no build reason due"


def test_config_changed_background_rebuild_and_instruction_refresh(
    ctx: ServerContext, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A changed ``source.base_url`` makes the IndexSpec key differ; ``start()`` then rebuilds in
    the background and refreshes the instructions afterwards (plan §5.3, §5.12; It15)."""
    _seed_config_hash(ctx)
    assert ctx.manager.needs_build() is None, "the seeded index is current for its config"
    config_b: LoadedConfig = load_config(
        env=_isolated_env(tmp_path),
        cwd=tmp_path,
        overrides={"index.parts": [PART], "source.base_url": "https://other.invalid/std"},
    )
    manager_b = IndexManager(config_b, lambda: FakeEmbedding(dim=DIM, seed=1))
    try:
        assert manager_b.needs_build() == BuildReason.CONFIG_CHANGED, (
            "a different source base_url must change the validity hash"
        )
        calls: list[tuple[BuildReason | None, bool]] = []

        def fake_build(
            self: IndexManager,
            reason: BuildReason | None = None,
            *,
            force: bool = False,
            progress: Any = None,
        ) -> BuildResult:
            calls.append((reason, force))
            (config_b.index_dir / "CURRENT.json").write_text(
                json.dumps({"key": "2027b-cccccccc", "schema_version": 1}), encoding="utf-8"
            )
            return BuildResult(
                key="2027b-cccccccc",
                edition="2027b",
                downloaded=1,
                reused=0,
                extracted=1,
                chunked=1,
                embedded=5,
                chunks=5,
                duration_seconds=0.0,
            )

        monkeypatch.setattr(IndexManager, "build", fake_build)
        # No edition-check daemon thread (and no network) in this test.
        monkeypatch.setattr(ServerLifecycle, "_queue_edition_check", lambda self: None)
        ctx_b = ServerContext(config_b, manager_b)
        lifecycle = ServerLifecycle(ctx_b)
        app = create_app(ctx_b, lifecycle=lifecycle)
        assert app.instructions is not None and EDITION in app.instructions
        lifecycle.start()
        assert lifecycle.wait_for_startup(timeout=5), "the startup thread must finish"
        job = lifecycle.job
        assert job is not None, "config_changed must start a background build"
        assert job.wait(timeout=10), "the fake build must finish promptly"
        assert calls == [(BuildReason.CONFIG_CHANGED, False)]
        assert app.instructions is not None
        assert "2027b" in app.instructions, "the instructions must follow the rebuilt edition"
        assert EDITION not in app.instructions
    finally:
        manager_b.close()


async def test_update_tool_wait_timeout_returns_retry_after(
    empty_ctx: ServerContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``wait=true`` blocks on the fake clock until the timeout and reports ``retry_after_seconds``
    (plan §5.11: the call blocks until the job ends or the timeout)."""
    clock = FakeClock()
    runner = FakeRunner(FakeJob(finish_after=10_000))  # never finishes within the timeout
    monkeypatch.setattr(ServerLifecycle, "check_edition", lambda self: None)
    lifecycle = ServerLifecycle(empty_ctx, runner=runner, now=clock.now, sleep=clock.sleep)
    app = create_app(empty_ctx, lifecycle=lifecycle)
    async with Client(app) as client:
        result = await client.call_tool(
            "update_documentation", {"wait": True, "wait_timeout_seconds": 5}
        )
    assert result.structured_content is not None
    data = result.structured_content
    assert data["started"] is True
    assert data["retry_after_seconds"] == 5
    assert data["job"] is not None
    assert clock.sleep_calls, "the wait loop must poll through the injected sleep"


async def test_update_tool_wait_blocks_until_ready(
    empty_ctx: ServerContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``wait=true`` returns as soon as the job finishes, with the final job state and no retry
    hint (plan §5.11)."""
    clock = FakeClock()
    runner = FakeRunner(FakeJob(finish_after=2))
    monkeypatch.setattr(ServerLifecycle, "check_edition", lambda self: None)
    lifecycle = ServerLifecycle(empty_ctx, runner=runner, now=clock.now, sleep=clock.sleep)
    app = create_app(empty_ctx, lifecycle=lifecycle)
    async with Client(app) as client:
        result = await client.call_tool(
            "update_documentation", {"wait": True, "wait_timeout_seconds": 30}
        )
    assert result.structured_content is not None
    data = result.structured_content
    assert data["started"] is True
    assert data["retry_after_seconds"] is None
    assert data["error"] is None
    assert data["job"] is not None
    assert data["job"]["stage"] == "extract"


# --- state.json interleaving, stale-job reconciliation, busy runner, shutdown --------------------


def _running_job_state() -> JobState:
    """Return a job state persisted while a build runs (``finished_at=None``)."""
    return JobState(
        stage="extract",
        done=1,
        total=9,
        message="extract: 1/9",
        started_at="2026-01-01T00:00:00+00:00",
        finished_at=None,
    )


def test_edition_check_does_not_clobber_job_state(
    empty_ctx: ServerContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An edition check persisting from a stale snapshot keeps a job state saved meanwhile.

    The It15 interleaving (reviewer finding #2): the lifecycle reads ``state.json`` for the TTL,
    the job finishes and persists ``finished_at`` under the shared lock, and only then the edition
    check saves — its merge must run against the state ON DISK, never resurrect the stale job.
    """
    stale = {"edition": EDITION, "job": _running_job_state().to_json()}
    save_state(empty_ctx.config.state_path, stale)
    final = replace(_running_job_state(), finished_at="2026-01-01T00:05:00+00:00")
    merge_save_state(empty_ctx.config.state_path, {"job": final.to_json()})

    def discover(base_url: str, client: Any) -> EditionInfo:
        return EditionInfo(
            edition=_NEW_EDITION,
            base_url=base_url,
            files=(),
            release_notes_file=f"releasenotes_{_NEW_EDITION}.xml",
            source="listing",
        )

    monkeypatch.setattr(check_module, "discover", discover)
    clock = FakeClock(start=datetime(2026, 6, 1, tzinfo=UTC))
    check = check_remote_edition(empty_ctx.config, stale, clock.now())
    assert check.error is None
    persisted = load_job_state(empty_ctx.config.state_path)
    assert persisted is not None
    assert persisted.finished_at == "2026-01-01T00:05:00+00:00", (
        "the edition-check save must not resurrect the stale finished_at=None job"
    )
    assert load_state(empty_ctx.config.state_path)["edition"] == _NEW_EDITION


def test_start_reconciles_stale_job_state(
    empty_ctx: ServerContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A ``finished_at=None`` job state left by a crashed process is finalized at startup (#3)."""
    merge_save_state(empty_ctx.config.state_path, {"job": _running_job_state().to_json()})
    monkeypatch.setattr(IndexManager, "needs_build", lambda self: None)
    monkeypatch.setattr(ServerLifecycle, "_queue_edition_check", lambda self: None)
    lifecycle = ServerLifecycle(empty_ctx)
    lifecycle.start()
    assert lifecycle.wait_for_startup(timeout=5)
    state = load_job_state(empty_ctx.config.state_path)
    assert state is not None
    assert state.finished_at is not None, "the stale job must be finalized, not left building"
    assert state.error is not None and "interrupted" in state.error


def test_startup_keeps_a_live_job_state(
    empty_ctx: ServerContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A job this process still runs is NOT reconciled at startup (the crash heuristic guard)."""
    live = FakeJob(finish_after=10_000)
    runner = FakeRunner(live)
    runner._job = live  # the runner believes a job is still running
    merge_save_state(empty_ctx.config.state_path, {"job": _running_job_state().to_json()})
    monkeypatch.setattr(IndexManager, "needs_build", lambda self: None)
    monkeypatch.setattr(ServerLifecycle, "_queue_edition_check", lambda self: None)
    lifecycle = ServerLifecycle(empty_ctx, runner=runner)
    lifecycle.start()
    assert lifecycle.wait_for_startup(timeout=5)
    state = load_job_state(empty_ctx.config.state_path)
    assert state is not None
    assert state.finished_at is None, "a live job must not be finalized"


def test_start_build_busy_runner_reports_already_running(
    empty_ctx: ServerContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A busy runner makes ``start_build`` report the conflict (the #9d busy-catch path)."""
    monkeypatch.setattr(IndexManager, "needs_build", lambda self: BuildReason.CONFIG_CHANGED)
    runner = FakeRunner(FakeJob(finish_after=1), raise_busy=True)
    lifecycle = ServerLifecycle(empty_ctx, runner=runner)
    job, outcome, error = lifecycle.start_build(force=True)
    assert job is None
    assert outcome is None
    assert error == "a build job is already running"
    assert runner.runs == []


def test_startup_survives_a_busy_runner(
    empty_ctx: ServerContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``start()`` with a busy runner finishes the startup sequence without a job (§5.12)."""
    monkeypatch.setattr(IndexManager, "needs_build", lambda self: BuildReason.NO_INDEX)
    runner = FakeRunner(FakeJob(finish_after=1), raise_busy=True)
    monkeypatch.setattr(ServerLifecycle, "_queue_edition_check", lambda self: None)
    lifecycle = ServerLifecycle(empty_ctx, runner=runner)
    lifecycle.start()
    assert lifecycle.wait_for_startup(timeout=5), "a busy runner must not stall the startup"
    assert lifecycle.job is None


async def test_update_tool_wait_uses_the_captured_outcome(
    empty_ctx: ServerContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The wait path reads the outcome ``start_build`` captured, not the replaceable holder (#7).

    A forced second build started while waiting replaces ``lifecycle.build_outcome``; the tool
    must still report ``changed`` from the holder of the job it waited on.
    """
    clock = FakeClock()
    runner = FakeRunner(FakeJob(finish_after=2))
    monkeypatch.setattr(ServerLifecycle, "check_edition", lambda self: None)
    lifecycle = ServerLifecycle(empty_ctx, runner=runner, now=clock.now, sleep=clock.sleep)
    real_start = ServerLifecycle.start_build

    def start_build(self: ServerLifecycle, *, force: bool = False) -> tuple[Any, Any, Any]:
        job, outcome, error = real_start(self, force=force)
        if outcome is not None:
            outcome.result = BuildResult(
                key="k",
                edition="e",
                downloaded=1,
                reused=2,
                extracted=1,
                chunked=1,
                embedded=3,
                chunks=5,
                duration_seconds=0.0,
            )
        self._outcome = _BuildOutcome()  # a second build replaced the lifecycle holder
        return job, outcome, error

    monkeypatch.setattr(ServerLifecycle, "start_build", start_build)
    app = create_app(empty_ctx, lifecycle=lifecycle)
    async with Client(app) as client:
        result = await client.call_tool(
            "update_documentation", {"wait": True, "wait_timeout_seconds": 30}
        )
    assert result.structured_content is not None
    assert result.structured_content["changed"] == {
        "downloaded_files": 1,
        "reused_files": 2,
        "chunks_embedded": 3,
    }


def test_stop_without_a_job_is_a_noop(empty_ctx: ServerContext) -> None:
    """``stop()`` with no job returns immediately and never raises (cli serve shutdown, #8)."""
    ServerLifecycle(empty_ctx).stop()


def test_stop_tolerates_a_still_running_job(empty_ctx: ServerContext) -> None:
    """``stop()`` waits at most ``timeout`` for a live job, logs and returns; never raises (#8)."""
    runner = FakeRunner(FakeJob(finish_after=1))
    runner._job = Job()  # a real job whose event is never set
    lifecycle = ServerLifecycle(empty_ctx, runner=runner)
    lifecycle.stop(timeout=0)
