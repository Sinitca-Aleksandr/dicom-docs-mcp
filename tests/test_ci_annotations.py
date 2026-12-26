"""Unit tests of the failure annotation that ``tests/conftest.py`` prints on GitHub Actions (D11).

The annotation is the debugging channel of a red CI run: the Actions log needs a GitHub login,
annotations do not, so the failed test ids must appear in one ``::error::`` workflow command.
"""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Final

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFTEST_PATH = PROJECT_ROOT / "tests" / "conftest.py"
FAILING_SESSION: Final = """\
def test_passes() -> None:
    assert True


def test_boom() -> None:
    assert 1 == 2
"""
BOOM: Final = "AssertionError: assert 1 == 2"
"""An invented crash message, class name included, as a raised error carries it."""
REAL_BOOM: Final = "assert 1 == 2"
"""The crash message pytest 9 writes for a rewritten ``assert``: no class name."""


@pytest.fixture(scope="module")
def conftest() -> Any:
    """Load ``tests/conftest.py`` as a plain module, apart from the pytest plugin it also is."""
    spec = importlib.util.spec_from_file_location("dicom_docs_mcp_ci_conftest", CONFTEST_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _report(nodeid: str, message: object = BOOM) -> SimpleNamespace:
    """Return an object shaped like a failed ``TestReport``: a node id and a crash message."""
    crash = SimpleNamespace(message=message)
    return SimpleNamespace(nodeid=nodeid, longrepr=SimpleNamespace(reprcrash=crash))


def _reporter(reports: list[object], written: list[str]) -> SimpleNamespace:
    """Return an object shaped like a ``TerminalReporter`` whose stats count ``reports``."""
    failed: list[object] = list(reports)
    passed: list[object] = [_report("tests/unit/test_ok.py::test_ok")]
    stats: dict[str, list[object]] = {"failed": failed, "passed": passed}
    return SimpleNamespace(stats=stats, write_line=written.append)


def test_no_reports_give_no_command(conftest: Any) -> None:
    assert conftest.failure_annotation([]) is None


def test_command_is_one_error_annotation_with_nodeid_and_first_message_line(conftest: Any) -> None:
    report = _report("tests/unit/test_a.py::test_one", f"{BOOM}\nsecond line of the traceback")
    assert conftest.failure_annotation([report]) == (
        f"::error title=pytest failures (1)::tests/unit/test_a.py::test_one - {BOOM}"
    )


def test_reports_are_joined_with_encoded_line_feeds(conftest: Any) -> None:
    reports = [
        _report("tests/unit/test_a.py::test_one"),
        _report("tests/unit/test_a.py::test_two", "OSError: disk"),
    ]
    assert conftest.failure_annotation(reports) == (
        "::error title=pytest failures (2)::"
        f"tests/unit/test_a.py::test_one - {BOOM}"
        "%0Atests/unit/test_a.py::test_two - OSError: disk"
    )


def test_percent_cr_and_lf_are_escaped(conftest: Any) -> None:
    """``%`` opens an escape and a raw line break would end the command: both are encoded."""
    command = conftest.failure_annotation(
        [_report("tests/test_a.py::test_one", "AssertionError: 100% of the budget\r\nlost")]
    )
    assert command == (
        "::error title=pytest failures (1)::"
        "tests/test_a.py::test_one - AssertionError: 100%25 of the budget"
    )
    assert conftest.failure_annotation([_report("tests/test_a.py::test[x\ny]\rz")]) == (
        f"::error title=pytest failures (1)::tests/test_a.py::test[x%0Ay]%0Dz - {BOOM}"
    )


def test_non_ascii_is_escaped_so_print_cannot_fail(conftest: Any) -> None:
    """A runner whose console is not UTF-8 must not turn the annotation into a hook error."""
    command = conftest.failure_annotation(
        [
            _report(
                "tests/test_a.py::test_one", "AssertionError: \u0440\u0430\u0437\u043c\u0435\u0440"
            )
        ]
    )
    assert command == (
        "::error title=pytest failures (1)::"
        "tests/test_a.py::test_one - AssertionError: \\u0440\\u0430\\u0437\\u043c\\u0435\\u0440"
    )
    assert command.isascii()


def test_reports_without_a_crash_message_keep_their_node_id(conftest: Any) -> None:
    reports = [
        SimpleNamespace(nodeid="tests/test_a.py::test_text", longrepr="plain text"),
        SimpleNamespace(nodeid="tests/test_a.py::test_none", longrepr=None),
    ]
    assert conftest.failure_annotation(reports) == (
        "::error title=pytest failures (2)::"
        "tests/test_a.py::test_text - plain text"
        "%0Atests/test_a.py::test_none"
    )


def test_long_commands_keep_whole_entries_inside_the_limit(conftest: Any) -> None:
    """Whole entries only, inside ``ANNOTATION_MAX``: a cut node id would read like another test."""
    reports = [
        _report(f"tests/test_x.py::test_{number:03d}", f"AssertionError: boom {number:03d}")
        for number in range(200)
    ]
    command = conftest.failure_annotation(reports)
    assert command is not None
    assert len(command) <= conftest.ANNOTATION_MAX
    title, _, body = command.removeprefix("::error title=").partition("::")
    listed = body.split("%0A")
    assert 0 < len(listed) < len(reports)
    assert title == f"pytest failures: {len(listed)} of {len(reports)}"
    for entry in listed:
        nodeid, _, message = entry.rpartition(" - ")
        assert message == f"AssertionError: boom {nodeid[-3:]}"


def test_one_oversized_message_is_cut_to_a_short_entry(conftest: Any) -> None:
    command = conftest.failure_annotation([_report("tests/test_a.py::test_one", "x" * 5000)])
    assert command is not None
    assert command == (
        f"::error title=pytest failures (1)::tests/test_a.py::test_one - "
        f"{'x' * (conftest.ENTRY_MAX - 3)}..."
    )


@pytest.mark.parametrize("exitstatus", [0, 1])
def test_hook_writes_only_on_github_actions_after_a_failed_session(
    conftest: Any, monkeypatch: pytest.MonkeyPatch, exitstatus: int
) -> None:
    written: list[str] = []
    reporter = _reporter([_report("tests/unit/test_a.py::test_one")], written)
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
    conftest.pytest_terminal_summary(reporter, exitstatus)
    assert written == []
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    conftest.pytest_terminal_summary(reporter, exitstatus)
    expected = (
        []
        if exitstatus == 0
        else [f"::error title=pytest failures (1)::tests/unit/test_a.py::test_one - {BOOM}"]
    )
    assert written == expected


def test_hook_writes_nothing_without_failures(
    conftest: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exit status 5 (nothing collected) is not a test failure: no annotation, no empty command."""
    written: list[str] = []
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    conftest.pytest_terminal_summary(_reporter([], written), 5)
    assert written == []


def test_hook_lists_collection_errors_next_to_failed_tests(
    conftest: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    written: list[str] = []
    reporter = _reporter([_report("tests/unit/test_a.py::test_one")], written)
    reporter.stats["error"] = [_report("tests/test_broken.py", "SyntaxError: oops")]
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    conftest.pytest_terminal_summary(reporter, 2)
    assert written == [
        "::error title=pytest failures (2)::"
        f"tests/unit/test_a.py::test_one - {BOOM}"
        "%0Atests/test_broken.py - SyntaxError: oops"
    ]


def test_a_real_session_prints_the_annotation_on_its_own_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The command reaches the real stdout of a failing session after the summary: the terminal
    reporter writes it while pytest has suspended its own output capture, at the start of a line."""
    (tmp_path / "conftest.py").write_text(
        CONFTEST_PATH.read_text(encoding="utf-8"), encoding="utf-8"
    )
    (tmp_path / "test_session.py").write_text(FAILING_SESSION, encoding="utf-8")
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "test_session.py"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        cwd=tmp_path,
        env={**os.environ, "PYTHONIOENCODING": "utf-8"},
        timeout=120,
        check=False,
    )
    assert proc.returncode == 1, proc.stderr
    commands = [line for line in proc.stdout.splitlines() if line.startswith("::error ")]
    assert commands == [
        f"::error title=pytest failures (1)::test_session.py::test_boom - {REAL_BOOM}"
    ]
    summary = [line for line in proc.stdout.splitlines() if line.startswith("FAILED ")]
    assert summary == [f"FAILED test_session.py::test_boom - {REAL_BOOM}"]
