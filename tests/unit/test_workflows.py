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


RELEASE_JOBS_ORDER: Final = (
    ("build", "ci"),
    ("publish", "build"),
    ("docker", "publish"),
    ("github-release", "publish"),
)
RELEASE_TAG_GLOBS: Final = (
    "v[0-9]+.[0-9]+.[0-9]+",
    "v[0-9]+.[0-9]+.[0-9]+rc[0-9]+",
    "v[0-9]+.[0-9]+.[0-9]+[ab][0-9]+",
)
DOCKER_WORKFLOW: Final = "docker.yml"
PLATFORMS: Final = ["linux/amd64", "linux/arm64"]


@pytest.mark.parametrize("name", WORKFLOW_NAMES)
def test_every_workflow_is_a_mapping_with_triggers_and_jobs(name: str) -> None:
    """GitHub refuses a workflow without jobs; ``on`` must be a key, not the boolean ``True``."""
    workflow = _workflow(name)
    assert isinstance(workflow["name"], str) and workflow["name"]
    assert workflow["on"] not in (None, "", [], {})
    assert workflow["jobs"]


def test_ci_runs_on_pushes_to_main_and_on_pull_requests() -> None:
    """After the release, CI runs on pushes to `main`; workflow_call serves the release workflow."""
    triggers = _workflow()["on"]
    assert triggers["push"] == {"branches": ["main"]}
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


def _mentions_secrets(value: Any) -> bool:
    """Return True when any string scalar of ``value`` contains ``secrets.``."""
    return any("secrets." in item for item in _strings(value))


def test_docker_triggers_cover_pull_requests_and_release_calls() -> None:
    """PRs build and smoke-test the image; the release workflow calls the workflow after
    publishing the package, so the image is never built directly from tag pushes."""
    triggers = _workflow(DOCKER_WORKFLOW)["on"]
    assert "push" not in triggers, "the image is no longer built directly from tag pushes"
    assert triggers["pull_request"] == {"branches": ["main"]}
    call = triggers["workflow_call"]
    assert call["inputs"]["version"]["required"] == "true"
    assert call["secrets"]["DOCKERHUB_TOKEN"]["required"] == "true"


@pytest.mark.parametrize("name", WORKFLOW_NAMES)
def test_workflow_call_secrets_declare_only_supported_keys(name: str) -> None:
    """A secret declaration accepts only ``description`` and ``required``: GitHub rejects the
    whole workflow file as invalid on any other key (``type`` belongs to inputs only), and the
    run then fails at startup without ever reaching a job."""
    on_block = _workflow(name)["on"]
    if not isinstance(on_block, dict):
        return
    for trigger in on_block.values():
        if not isinstance(trigger, dict):
            continue
        for secret in trigger.get("secrets", {}).values():
            assert set(secret) <= {"description", "required"}, f"{name}: invalid secret keys"


def test_docker_publish_runs_only_when_called_by_the_release() -> None:
    """Pull requests build and smoke-test the image but never publish it. The gate is the call
    input, not the event name: on a re-run GitHub reports the caller's original event, and an
    event-name gate would wrongly skip the publish."""
    jobs = _workflow(DOCKER_WORKFLOW)["jobs"]
    assert jobs["publish"]["needs"] == "build"
    assert jobs["publish"]["if"] == "inputs.version != ''"


def test_docker_publish_uses_the_docker_hub_environment() -> None:
    """Only ``publish`` carries the ``docker-hub`` environment; ``build`` has none."""
    jobs = _workflow(DOCKER_WORKFLOW)["jobs"]
    assert jobs["publish"]["environment"]["name"] == "docker-hub"
    assert "environment" not in jobs["build"]


def test_docker_jobs_are_read_only() -> None:
    """Least privilege: every job declares ``contents: read`` and nothing widens it."""
    jobs = _workflow(DOCKER_WORKFLOW)["jobs"]
    for name, job in jobs.items():
        assert job.get("permissions") == {"contents": "read"}, f"{name} is not read-only"


def test_docker_secrets_are_used_only_by_the_publish_login() -> None:
    """No build step sees a secret; exactly one publish step uses both, before the push."""
    jobs = _workflow(DOCKER_WORKFLOW)["jobs"]
    assert not any(_mentions_secrets(step) for step in jobs["build"].get("steps", []))
    publish_steps: list[dict[str, Any]] = jobs["publish"]["steps"]
    logins = [step for step in publish_steps if _mentions_secrets(step)]
    assert len(logins) == 1, f"expected exactly one step using secrets, got {len(logins)}"
    strings = _strings(logins[0])
    assert any("secrets.DOCKERHUB_TOKEN" in item for item in strings)
    assert any("vars.DOCKERHUB_USERNAME" in item for item in strings)
    pushes = [step for step in publish_steps if step.get("with", {}).get("push") == "true"]
    assert len(pushes) == 1
    assert publish_steps.index(logins[0]) < publish_steps.index(pushes[0])


def test_docker_serializes_tag_publishes_and_never_cancels_a_tag_run() -> None:
    """Two tags must not race the floating tags: tag runs share one concurrency group and are
    never canceled; branch and PR runs keep their per-ref groups."""
    concurrency = _workflow(DOCKER_WORKFLOW)["concurrency"]
    assert "ref_type == 'tag'" in concurrency["group"]
    assert "'docker-tags'" in concurrency["group"]
    assert concurrency["cancel-in-progress"] == "${{ github.ref_type != 'tag' }}"


def test_docker_builds_both_platforms_and_pushes_a_multi_platform_manifest() -> None:
    """Push and tag builds cover both platforms; PR builds only the amd64 the smoke tests run on.
    Publish pushes one manifest for both."""
    jobs = _workflow(DOCKER_WORKFLOW)["jobs"]
    matrix = jobs["build"]["strategy"]["matrix"]["platform"]
    for platform in PLATFORMS:
        assert platform in matrix, f"{platform} is not in the build matrix"
    assert "pull_request" in matrix, "the matrix does not narrow PR builds"
    publish_steps: list[dict[str, Any]] = jobs["publish"]["steps"]
    pushes = [step for step in publish_steps if step.get("with", {}).get("push") == "true"]
    assert len(pushes) == 1
    assert pushes[0]["with"]["platforms"] == "linux/amd64,linux/arm64"
    assert not any(
        step.get("with", {}).get("push") == "true" for step in jobs["build"].get("steps", [])
    )


def test_release_builds_the_docker_image_after_publishing() -> None:
    """The image is built from exactly the published package: release calls the docker workflow
    after the PyPI publish, with the tag's version. The Docker Hub token lives in the docker-hub
    environment and must still be passed to the call by name, or it resolves to an empty
    string."""
    jobs = _workflow("release.yml")["jobs"]
    docker_job = jobs["docker"]
    assert docker_job["needs"] == "publish"
    assert docker_job["uses"] == "./.github/workflows/docker.yml"
    assert docker_job["with"] == {"version": "${{ github.ref_name }}"}
    assert docker_job["secrets"] == {"DOCKERHUB_TOKEN": "${{ secrets.DOCKERHUB_TOKEN }}"}


def test_docker_checks_the_version_before_publishing() -> None:
    """A release build must report exactly the release's version, or the job fails early."""
    steps: list[dict[str, Any]] = _workflow(DOCKER_WORKFLOW)["jobs"]["build"]["steps"]
    versioned = [step for step in steps if step.get("name") == "Tag must equal the package version"]
    assert len(versioned) == 1
    assert "inputs.version != ''" in versioned[0]["if"]
    assert versioned[0]["env"]["VERSION"] == "${{ steps.package.outputs.version }}"


def test_docker_build_resolves_the_version_and_publish_reuses_it() -> None:
    """The release workflow pins the version it published; PR builds pin the latest PyPI stable;
    publish never re-resolves, so the pushed image contains the version the smoke tests ran
    against."""
    jobs = _workflow(DOCKER_WORKFLOW)["jobs"]
    build_steps: list[dict[str, Any]] = jobs["build"]["steps"]
    resolvers = [step for step in build_steps if step.get("id") == "package"]
    assert len(resolvers) == 1, "build has no PyPI version resolver"
    assert resolvers[0]["env"]["RELEASE_VERSION"] == "${{ inputs.version }}"
    outputs = jobs["build"]["outputs"]
    assert outputs["version"] == "${{ steps.package.outputs.version }}"
    assert outputs["newest_stable"] == "${{ steps.package.outputs.newest_stable }}"
    publish_steps: list[dict[str, Any]] = jobs["publish"]["steps"]
    assert not any(step.get("id") == "package" for step in publish_steps)
    builders = [step for step in publish_steps if "build-args" in step.get("with", {})]
    assert len(builders) == 1, "publish has no build passing build-args"
    assert builders[0]["with"]["build-args"] == (
        "DICOM_DOCS_MCP_VERSION=${{ needs.build.outputs.version }}"
    )
    build_builders = [step for step in build_steps if "build-args" in step.get("with", {})]
    assert build_builders[0]["with"]["build-args"] == (
        "DICOM_DOCS_MCP_VERSION=${{ steps.package.outputs.version }}"
    )


def test_docker_never_moves_the_floating_tags_backwards() -> None:
    """``X.Y`` and ``latest`` are added only when the tag equals the newest stable PyPI release,
    so a re-run of an older tag keeps them untouched."""
    steps: list[dict[str, Any]] = _workflow(DOCKER_WORKFLOW)["jobs"]["publish"]["steps"]
    meta = [step for step in steps if step.get("id") == "meta"]
    assert len(meta) == 1, "publish has no tag-derivation step"
    assert meta[0]["env"]["VERSION"] == "${{ needs.build.outputs.version }}"
    assert meta[0]["env"]["NEWEST_STABLE"] == "${{ needs.build.outputs.newest_stable }}"
    script = meta[0]["run"]
    assert 'tags+=("${IMAGE}:${version%.*}" "${IMAGE}:latest")' in script
    guard = script.index('"${version}" == "${NEWEST_STABLE}"')
    assert guard < script.index("IMAGE}:latest"), "floating tags are not behind the newest check"
