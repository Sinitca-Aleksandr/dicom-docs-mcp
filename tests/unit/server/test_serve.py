"""Tests of the It14 ``serve`` command (plan §5.12).

``FastMCP.run`` is monkeypatched so the command is exercised without binding a socket: the tests
assert that ``serve`` forwards the transport, host, port and path to ``mcp.run`` and that the
listener options fall back on the ``[server]`` settings. One test binds the recorded kwargs
against the signatures of the locked FastMCP run methods, so a kwarg the library does not accept
fails the test instead of the server. The logging setup and the lifecycle start are stubbed out so
no rotating log file is opened under ``tmp_path`` and no network download is triggered.
"""

from __future__ import annotations

import inspect
from pathlib import Path
from typing import Any, Final

import pytest
from fastmcp import FastMCP
from typer.testing import CliRunner, Result

from dicom_docs_mcp import cli
from dicom_docs_mcp.server.http import BearerAuthMiddleware
from dicom_docs_mcp.server.lifecycle import ServerLifecycle

CONFIG_TOML: Final = """\
[source]
xml_dir = "dicom_standart"

[storage]
cache_dir = ".cache"

[index]
parts = ["PS3.03"]
"""
"""A minimal configuration whose relative paths resolve under the temporary directory."""


@pytest.fixture
def runner() -> CliRunner:
    """Return a Typer ``CliRunner``."""
    return CliRunner()


@pytest.fixture
def recorded_run(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """Patch ``FastMCP.run`` to record kwargs; stub logging and lifecycle start."""
    recorded: list[dict[str, Any]] = []

    def fake_run(self: FastMCP, *args: Any, **kwargs: Any) -> None:
        recorded.append(kwargs)

    monkeypatch.setattr(FastMCP, "run", fake_run)
    monkeypatch.setattr(cli, "setup_server_logging", lambda log_dir: None)
    monkeypatch.setattr(ServerLifecycle, "start", lambda self: None)
    return recorded


def _write_config(tmp_path: Path) -> Path:
    """Write the test configuration under ``tmp_path`` and return its path."""
    config_path = tmp_path / "dicom-docs-mcp.toml"
    config_path.write_text(CONFIG_TOML, encoding="utf-8")
    return config_path


def _serve(runner: CliRunner, config_path: Path, *args: str) -> Result:
    """Invoke ``serve`` with the test configuration and the given arguments."""
    return runner.invoke(cli.app, ["--config", str(config_path), "serve", *args])


def test_serve_http_passes_host_port_path(
    runner: CliRunner, tmp_path: Path, recorded_run: list[dict[str, Any]]
) -> None:
    """``serve --transport http`` forwards host, port and path to ``mcp.run`` (It14 acceptance)."""
    config_path = _write_config(tmp_path)
    result = _serve(
        runner,
        config_path,
        "--transport",
        "http",
        "--host",
        "10.0.0.5",
        "--port",
        "9001",
        "--path",
        "/dicom",
    )
    assert result.exit_code == 0, result.stderr
    assert len(recorded_run) == 1
    kwargs = recorded_run[0]
    assert kwargs["transport"] == "http"
    assert kwargs["host"] == "10.0.0.5"
    assert kwargs["port"] == 9001
    assert kwargs["path"] == "/dicom"


def test_serve_http_falls_back_on_settings(
    runner: CliRunner, tmp_path: Path, recorded_run: list[dict[str, Any]]
) -> None:
    """Without listener options, ``serve`` uses the ``[server]`` settings defaults."""
    config_path = _write_config(tmp_path)
    result = _serve(runner, config_path, "--transport", "http")
    assert result.exit_code == 0, result.stderr
    kwargs = recorded_run[0]
    assert kwargs["host"] == "127.0.0.1"
    assert kwargs["port"] == 8765
    assert kwargs["path"] == "/mcp"


def test_serve_stdio_passes_transport_only(
    runner: CliRunner, tmp_path: Path, recorded_run: list[dict[str, Any]]
) -> None:
    """``serve --transport stdio`` calls ``mcp.run`` with the transport and no listener options."""
    config_path = _write_config(tmp_path)
    result = _serve(runner, config_path, "--transport", "stdio")
    assert result.exit_code == 0, result.stderr
    kwargs = recorded_run[0]
    assert kwargs["transport"] == "stdio"
    assert "host" not in kwargs
    assert "port" not in kwargs
    assert "path" not in kwargs


def test_serve_default_transport_is_stdio(
    runner: CliRunner, tmp_path: Path, recorded_run: list[dict[str, Any]]
) -> None:
    """With no ``--transport``, the configured default (stdio) is used."""
    config_path = _write_config(tmp_path)
    result = _serve(runner, config_path)
    assert result.exit_code == 0, result.stderr
    assert recorded_run[0]["transport"] == "stdio"


def test_serve_invalid_transport_is_a_usage_error(
    runner: CliRunner, tmp_path: Path, recorded_run: list[dict[str, Any]]
) -> None:
    """An unknown ``--transport`` is a usage error (exit code 2) and never runs the server."""
    config_path = _write_config(tmp_path)
    result = _serve(runner, config_path, "--transport", "carrier-pigeon")
    assert result.exit_code == 2
    assert recorded_run == []


def test_serve_http_without_a_token_passes_no_middleware(
    runner: CliRunner, tmp_path: Path, recorded_run: list[dict[str, Any]]
) -> None:
    """Without ``server.auth_token`` the http transport gets no middleware (It15 reviewer #9b)."""
    config_path = _write_config(tmp_path)
    result = _serve(runner, config_path, "--transport", "http")
    assert result.exit_code == 0, result.stderr
    assert recorded_run[0]["middleware"] is None


def test_serve_http_passes_bearer_middleware_with_a_token(
    runner: CliRunner, tmp_path: Path, recorded_run: list[dict[str, Any]]
) -> None:
    """With ``server.auth_token`` set, ``serve`` passes the bearer middleware to ``mcp.run``.

    The http-level 401 for a missing or wrong token is covered end-to-end by
    ``test_http_app_bearer_gate_end_to_end`` in ``test_lifecycle.py``; this asserts the wiring
    of the middleware kwarg itself (It15 reviewer #9b).
    """
    config_path = tmp_path / "dicom-docs-mcp.toml"
    config_path.write_text(CONFIG_TOML + '\n[server]\nauth_token = "s3cret"\n', encoding="utf-8")
    result = _serve(runner, config_path, "--transport", "http")
    assert result.exit_code == 0, result.stderr
    middleware = recorded_run[0]["middleware"]
    assert isinstance(middleware, list) and len(middleware) == 1
    wrapped = middleware[0]
    assert wrapped.cls is BearerAuthMiddleware
    assert wrapped.kwargs["token"].get_secret_value() == "s3cret"


def test_serve_kwargs_are_accepted_by_the_locked_fastmcp(
    runner: CliRunner, tmp_path: Path, recorded_run: list[dict[str, Any]]
) -> None:
    """Every kwarg ``serve`` passes is a parameter of the locked FastMCP run methods (It14)."""
    config_path = _write_config(tmp_path)
    http = _serve(runner, config_path, "--transport", "http", "--port", "9001")
    assert http.exit_code == 0, http.stderr
    stdio = _serve(runner, config_path, "--transport", "stdio")
    assert stdio.exit_code == 0, stdio.stderr
    http_kwargs, stdio_kwargs = recorded_run
    try:
        # ``run`` forwards transport_kwargs to run_http_async, which declares host/port/path.
        inspect.signature(FastMCP.run_http_async).bind(None, **http_kwargs)
        inspect.signature(FastMCP.run_async).bind(None, **stdio_kwargs)
    except TypeError as exc:
        pytest.fail(f"serve passes kwargs the locked FastMCP does not accept: {exc}")
