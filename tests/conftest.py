"""Shared pytest configuration: the ``network`` marker gate of AGENTS.md and the failure
annotation that lists failed tests publicly, because the Actions log needs a GitHub login
while annotations do not (release plan 1798281478812, decision D11)."""

from __future__ import annotations

import os
from collections.abc import Sequence
from typing import Final

import pytest

NETWORK_ENV: Final = "DICOM_DOCS_TEST_NETWORK"
NETWORK_SKIP_REASON: Final = f"needs internet access; set {NETWORK_ENV}=1 to run it"
ANNOTATION_MAX: Final = 4000
"""Length cap of the whole annotation command: one line, short enough for GitHub to keep it."""
ENTRY_MAX: Final = 300
"""Length cap of the failure message quoted for one test."""


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Skip tests marked ``network`` unless ``DICOM_DOCS_TEST_NETWORK=1`` is set."""
    if os.environ.get(NETWORK_ENV) == "1":
        return
    skip_network = pytest.mark.skip(reason=NETWORK_SKIP_REASON)
    for item in items:
        if "network" in item.keywords:
            item.add_marker(skip_network)


def _escape(text: str) -> str:
    """Return ``text`` as one ASCII line of a workflow command.

    ``%``, CR and LF become ``%25``, ``%0D`` and ``%0A``; non-ASCII characters become their
    ``\\uXXXX`` escapes, so writing the command cannot fail on a runner whose console encoding is
    not UTF-8.
    """
    escaped = text.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")
    return escaped.encode("ascii", "backslashreplace").decode("ascii")


def _crash_message(report: object) -> str:
    """Return the failure message of ``report`` the way the short test summary prints it."""
    longrepr = getattr(report, "longrepr", None)
    crash = getattr(longrepr, "reprcrash", None)
    message = getattr(crash, "message", None)
    if message is None:
        message = str(crash) if crash is not None else str(longrepr or "")
    return str(message)


def _entry(report: object) -> str:
    """Return ``nodeid - first line of the message`` of one failed report."""
    nodeid = str(getattr(report, "nodeid", "") or "")
    lines = _crash_message(report).splitlines()
    first = lines[0].strip() if lines else ""
    if len(first) > ENTRY_MAX:
        first = first[: ENTRY_MAX - 3] + "..."
    return f"{nodeid} - {first}" if first else nodeid


def failure_annotation(reports: Sequence[object]) -> str | None:
    """Return one ``::error::`` workflow command listing ``nodeid - first line of the message``.

    The result is ``None`` without reports. Entries are joined with ``%0A`` and only whole entries
    are kept, inside ``ANNOTATION_MAX``: a cut node id would read like another test. The title
    counts the failures that did not fit.
    """
    entries = [_escape(_entry(report)) for report in reports]
    if not entries:
        return None
    # The longest title reserves the room; the real one below is never longer.
    budget = ANNOTATION_MAX - len(
        f"::error title=pytest failures: {len(entries)} of {len(entries)}::"
    )
    kept: list[str] = []
    length = 0
    for entry in entries:
        length += len(entry) + (3 if kept else 0)
        if length > budget:
            break
        kept.append(entry)
    title = f"pytest failures ({len(entries)})"
    if len(kept) != len(entries):
        title = f"pytest failures: {len(kept)} of {len(entries)}"
    return f"::error title={title}::" + "%0A".join(kept)


def pytest_terminal_summary(terminalreporter: pytest.TerminalReporter, exitstatus: int) -> None:
    """Repeat failed test ids as a GitHub annotation, which is public without a GitHub login.

    The hook runs once the terminal reporter has written the summary and stands at the start of a
    line: GitHub parses a workflow command only at the start of a line.
    """
    if os.environ.get("GITHUB_ACTIONS") != "true" or exitstatus == 0:
        return
    stats = terminalreporter.stats
    command = failure_annotation([*stats.get("failed", []), *stats.get("error", [])])
    if command:
        terminalreporter.write_line(command)
