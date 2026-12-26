"""Structural tests of the GitHub Actions workflows: triggers, permissions and action pins.

The workflows gate the PyPI release (plan ``1798281478812-pypi-prerelease-release.md``); these
tests pin its decisions D6 (least privilege), D10 (CI on the working branch) and D13 (SHA pins).
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Final

import pytest
import yaml

PROJECT_ROOT: Final = Path(__file__).resolve().parents[2]
WORKFLOWS_DIR: Final = PROJECT_ROOT / ".github" / "workflows"
WORKFLOW_NAMES: Final = sorted(path.name for path in WORKFLOWS_DIR.glob("*.y*ml"))
"""Every workflow file: GitHub runs ``.yml`` and ``.yaml`` alike, so both are checked."""
PINNED_ACTION: Final = re.compile(r"^[\w.-]+/[\w.-]+@[0-9a-f]{40}$")
VERSION_COMMENT: Final = re.compile(r"^v\d+\.\d+\.\d+$")
USES_LINE: Final = re.compile(r"^\s*(?:- )?uses:\s*(\S+)(?:\s+#\s*(\S+))?\s*$", re.MULTILINE)
CHECKOUT_SHA: Final = "3d3c42e5aac5ba805825da76410c181273ba90b1"


def _text(name: str) -> str:
    """Return the text of the workflow ``name``."""
    return (WORKFLOWS_DIR / name).read_text(encoding="utf-8")


def _workflow(name: str = "ci.yml") -> dict[str, Any]:
    """Parse a workflow with ``BaseLoader``: every scalar stays a string and ``on`` stays a key.

    The default loader follows YAML 1.1 and turns the key ``on`` into the boolean ``True``.
    """
    document = yaml.load(_text(name), Loader=yaml.BaseLoader)
    assert isinstance(document, dict), f"{name} is not a mapping"
    return document


def _uses(workflow: dict[str, Any]) -> list[str]:
    """Return every ``uses`` value: jobs that call a workflow and steps that run an action."""
    jobs: list[dict[str, Any]] = list(workflow.get("jobs", {}).values())
    values = [job["uses"] for job in jobs if "uses" in job]
    for job in jobs:
        values += [step["uses"] for step in job.get("steps", []) if "uses" in step]
    return values


def _unpinned_uses(text: str, workflow: dict[str, Any]) -> list[str]:
    """Return what is wrong with every remote ``uses`` of a workflow: nothing when all are pinned.

    The targets come from the parsed YAML, so no ``uses`` line can escape the check. The version
    comment is read from the text and its absence is an error.
    """
    comments = dict(USES_LINE.findall(text))
    problems: list[str] = []
    for target in _uses(workflow):
        if target.startswith("./"):
            continue
        if not PINNED_ACTION.match(target):
            problems.append(f"{target}: expected owner/repo@<40 hex digits>")
        elif not VERSION_COMMENT.match(comments.get(target, "")):
            problems.append(f"{target}: expected a version comment like # v1.2.3")
    return problems


def _strings(value: Any) -> set[str]:
    """Return every string scalar (keys and values) of a parsed workflow."""
    if isinstance(value, str):
        return {value}
    if isinstance(value, dict):
        parts = [_strings(key) | _strings(item) for key, item in value.items()]
    elif isinstance(value, list):
        parts = [_strings(item) for item in value]
    else:
        parts = []
    return set().union(*parts) if parts else set()


def _widens(job: dict[str, Any]) -> bool:
    """Return True when the permissions of ``job`` grant more than ``contents: read``.

    ``none`` grants nothing: an empty mapping, ``contents: none`` or ``id-token: none`` narrow the
    permissions of the workflow instead of widening them.
    """
    declared = job.get("permissions")
    if declared is None:
        return False
    if isinstance(declared, str):
        return declared != "none"
    return any(
        value != "none" and (scope != "contents" or value != "read")
        for scope, value in declared.items()
    )


RELEASE_JOBS_ORDER: Final = (("build", "ci"), ("publish", "build"), ("github-release", "publish"))
RELEASE_TAG_GLOBS: Final = (
    "v[0-9]+.[0-9]+.[0-9]+",
    "v[0-9]+.[0-9]+.[0-9]+rc[0-9]+",
    "v[0-9]+.[0-9]+.[0-9]+[ab][0-9]+",
)


@pytest.mark.parametrize("name", WORKFLOW_NAMES)
def test_every_workflow_is_a_mapping_with_triggers_and_jobs(name: str) -> None:
    """GitHub refuses a workflow without jobs; ``on`` must be a key, not the boolean ``True``."""
    workflow = _workflow(name)
    assert isinstance(workflow["name"], str) and workflow["name"]
    assert workflow["on"] not in (None, "", [], {})
    assert workflow["jobs"]


def test_ci_runs_on_pushes_to_main_and_init_repo_and_on_pull_requests() -> None:
    """D10: the working branch gets CI too; ``workflow_call`` serves the release workflow (D1)."""
    triggers = _workflow()["on"]
    assert triggers["push"] == {"branches": ["main", "init-repo"]}
    assert triggers["pull_request"] == {"branches": ["main"]}
    assert "workflow_call" in triggers
    assert set(triggers) == {"push", "pull_request", "workflow_call"}


def test_ci_keeps_read_only_permissions_in_every_job() -> None:
    """D6: the workflow grants ``contents: read`` at the top and no job widens it."""
    workflow = _workflow()
    assert workflow["permissions"] == {"contents": "read"}
    widening = [name for name, job in workflow["jobs"].items() if _widens(job)]
    assert widening == []


@pytest.mark.parametrize(
    ("declared", "widens"),
    [
        (None, False),
        ({}, False),
        ({"contents": "read"}, False),
        ({"contents": "none"}, False),
        ({"id-token": "none"}, False),
        ({"contents": "write"}, True),
        ({"contents": "read", "id-token": "write"}, True),
        ("read", True),
        ("none", False),
        ("write-all", True),
    ],
)
def test_only_a_real_increase_widens_the_permissions(declared: object, widens: bool) -> None:
    assert _widens({"permissions": declared}) is widens


@pytest.mark.parametrize("name", WORKFLOW_NAMES)
def test_no_workflow_requests_write_all(name: str) -> None:
    assert "write-all" not in _strings(_workflow(name))


@pytest.mark.parametrize("name", WORKFLOW_NAMES)
def test_remote_actions_are_pinned_to_a_commit_sha_with_a_version_comment(name: str) -> None:
    """D13: no floating tags. A local ``uses: ./.github/workflows/...`` is not a remote action."""
    workflow = _workflow(name)
    assert any(not target.startswith("./") for target in _uses(workflow)), (
        f"{name} uses no remote action"
    )
    assert _unpinned_uses(_text(name), workflow) == []


def test_pin_guard_cannot_be_skipped_by_a_comment_it_cannot_parse() -> None:
    """The targets come from the YAML: a floating tag is caught whatever follows it on the line,
    a local reusable workflow is left alone, and a missing version comment is an error."""
    text = "\n".join(
        [
            "jobs:",
            "  build:",
            "    steps:",
            f"      - uses: actions/checkout@{CHECKOUT_SHA} # v7.0.1",
            "      - uses: actions/upload-artifact@v4 # tracked in #123",
            "      - uses: ./.github/workflows/ci.yml",
            f"      - uses: astral-sh/setup-uv@{CHECKOUT_SHA}",
        ]
    )
    workflow = yaml.load(text, Loader=yaml.BaseLoader)
    assert _unpinned_uses(text, workflow) == [
        "actions/upload-artifact@v4: expected owner/repo@<40 hex digits>",
        f"astral-sh/setup-uv@{CHECKOUT_SHA}: expected a version comment like # v1.2.3",
    ]


def test_release_triggers_only_on_version_tags() -> None:
    """D7: tag pushes only, with exactly the three globs of the uv guide."""
    triggers = _workflow("release.yml")["on"]
    assert set(triggers) == {"push"}
    assert triggers["push"] == {"tags": list(RELEASE_TAG_GLOBS)}


@pytest.mark.parametrize(("job", "needs"), RELEASE_JOBS_ORDER)
def test_release_jobs_run_in_order(job: str, needs: str) -> None:
    """D1/D6: CI gates the build, the build gates publishing, publishing gates the release."""
    assert _workflow("release.yml")["jobs"][job]["needs"] == needs


def test_release_publishes_with_least_privilege() -> None:
    """D6: publish holds `id-token: write` under `pypi`; github-release holds `contents: write`."""
    jobs = _workflow("release.yml")["jobs"]
    assert jobs["publish"]["environment"]["name"] == "pypi"
    for name, job in jobs.items():
        permissions = job.get("permissions", {})
        if "id-token" in permissions:
            assert name == "publish" and permissions["id-token"] == "write"
        if "contents" in permissions:
            assert permissions["contents"] == ("write" if name == "github-release" else "read")


def test_every_release_job_declares_permissions_or_calls_a_workflow() -> None:
    jobs = _workflow("release.yml")["jobs"]
    undeclared = [
        name for name, job in jobs.items() if "uses" not in job and "permissions" not in job
    ]
    assert undeclared == []
