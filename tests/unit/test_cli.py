"""Unit tests of the It13 CLI (plan §5.6, §5.11, §5.12).

Every command runs against a fake-provider index built offline in ``tmp_path`` from an invented
corpus: no DICOM Standard text, no network and no real embedding model are involved. The tests
cover the contract of It13 — the exit codes 0/1/2, the ``--json`` output matching the §5.11
models and stdout purity (rich logs and progress stay on stderr).
"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final

import pytest
from typer.testing import CliRunner, Result

from dicom_docs_mcp import cli
from dicom_docs_mcp.config import EmbeddingSettings, LoadedConfig, load_config
from dicom_docs_mcp.embedding.base import EmbeddingProvider
from dicom_docs_mcp.embedding.fake import FakeEmbedding
from dicom_docs_mcp.index.jobs import JOB_STATE_KEY, Job, ProgressFn
from dicom_docs_mcp.index.manager import IndexManager
from dicom_docs_mcp.models import StatusResult
from dicom_docs_mcp.source.check import load_state, save_state
from dicom_docs_mcp.source.discovery import EditionInfo, RemoteFile
from dicom_docs_mcp.source.downloader import DownloadReport

DIM: Final = 8
"""Dimension of the fake provider vectors of the tests."""

EDITION: Final = "2026z"
"""Edition code of the invented corpus."""

CONFIG_TOML: Final = """\
[source]
xml_dir = "dicom_standart"

[storage]
cache_dir = ".cache"

[index]
parts = ["PS3.03", "PS3.06"]
"""
"""Configuration of the tests: both corpus parts, all locations below the config directory."""


# --- the invented corpus --------------------------------------------------------------------------


def _isolated_env(base: Path) -> dict[str, str]:
    """Return an environment that finds no real configuration file outside ``base``."""
    return {
        "APPDATA": str(base / "appdata"),
        "XDG_CONFIG_HOME": str(base / "xdg"),
        "HOME": str(base / "home"),
        "USERPROFILE": str(base / "home"),
    }


def _registry_xml(rows: int) -> str:
    """Return an invented registry part with ``rows`` data element rows, ``(0010,0001)`` up."""
    body = "\n".join(
        f'        <tr valign="top">'
        f'<td align="left" colspan="1" rowspan="1"><para>(0010,{element:04x})</para></td>'
        f'<td align="left"><para>Invented Element {element}</para></td>'
        f'<td align="left"><para>InventedElement{element}</para></td>'
        f'<td align="left"><para>LO</para></td>'
        f'<td align="left"><para>1</para></td>'
        f'<td align="left"/></tr>'
        for element in range(1, rows + 1)
    )
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<book xmlns="http://docbook.org/ns/docbook" label="PS3.06" version="5.0" xml:id="PS3.06">
  <title>PS3.06</title>
  <subtitle>DICOM PS3.06 2026z - Data Dictionary</subtitle>
  <chapter label="6" status="1" xml:id="chapter_6">
    <title>Invented Data Element Registry</title>
    <para xml:id="para_registry_intro">An invented paragraph before the registry table.</para>
    <table frame="box" label="6-1" rules="all" xml:id="table_6-1">
      <caption>Registry of Invented Data Elements</caption>
      <thead>
        <tr><th><para>Tag</para></th><th><para>Name</para></th><th><para>Keyword</para></th><th><para>VR</para></th><th><para>VM</para></th><th><para/></th></tr>
      </thead>
      <tbody>
{body}
      </tbody>
    </table>
    <para xml:id="para_registry_outro">An invented paragraph after the registry table.</para>
    <table frame="box" label="6-2" rules="all" xml:id="table_6-2">
      <caption>Invented UID Table</caption>
      <thead>
        <tr>
          <th><para>UID Value</para></th>
          <th><para>UID Name</para></th>
          <th><para>UID Type</para></th>
        </tr>
      </thead>
      <tbody>
        <tr>
          <td><para>1.2.840.10008.1.1</para></td>
          <td><para>Invented Verification</para></td>
          <td><para>SOP Class UID</para></td>
        </tr>
      </tbody>
    </table>
  </chapter>
</book>
"""


def _iod_xml() -> str:
    """Return an invented IOD part with one module table, one IOD modules table, a SOP table."""
    return """<?xml version="1.0" encoding="UTF-8"?>
<book xmlns="http://docbook.org/ns/docbook" label="PS3.03" version="5.0" xml:id="PS3.03">
  <title>PS3.03</title>
  <subtitle>DICOM PS3.03 2026z - Information Object Definitions</subtitle>
  <chapter label="C" status="1" xml:id="chapter_C">
    <title>Invented Modules and Macros</title>
    <section label="C.7.6" status="3" xml:id="sect_C.7.6">
      <title>Invented Image Modules</title>
      <section label="C.7.6.2" status="4" xml:id="sect_C.7.6.2">
        <title>Image Plane Module</title>
        <para xml:id="para_module_intro">An invented introduction to the image plane module.</para>
        <table frame="box" label="C.7-10" rules="all" xml:id="table_C.7-10">
          <caption>Image Plane Module Attributes</caption>
          <thead>
            <tr>
              <th><para>Attribute Name</para></th>
              <th><para>Tag</para></th>
              <th><para>Type</para></th>
              <th><para>Attribute Description</para></th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td><para>Invented Pixel Spacing</para></td>
              <td><para>(0028,0030)</para></td>
              <td><para>1</para></td>
              <td><para>An invented description of the pixel spacing.</para></td>
            </tr>
            <tr>
              <td><para>Invented Patient Name</para></td>
              <td><para>(0010,0010)</para></td>
              <td><para>1</para></td>
              <td><para>An invented description of the patient name.</para></td>
            </tr>
          </tbody>
        </table>
      </section>
    </section>
  </chapter>
  <chapter label="A" status="1" xml:id="chapter_A">
    <title>Invented Composite IODs</title>
    <section label="A.1" status="2" xml:id="sect_A.1">
      <title>Invented IOD 1</title>
      <section label="A.1.3" status="3" xml:id="sect_A.1.3">
        <title>Invented IOD 1 IOD Modules</title>
        <para xml:id="para_A.1.3">An invented introduction that cites the modules table.</para>
        <table frame="box" label="A.1-1" rules="all" xml:id="table_A.1-1">
          <caption>Invented IOD 1 IOD Modules</caption>
          <thead>
            <tr>
              <th><para>IE</para></th>
              <th><para>Module</para></th>
              <th><para>Reference</para></th>
              <th><para>Usage</para></th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td><para>Invented Patient</para></td>
              <td><para>Image Plane Module</para></td>
              <td><para><xref linkend="sect_C.7.6.2" xrefstyle="select: labelnumber"/></para></td>
              <td><para>M</para></td>
            </tr>
          </tbody>
        </table>
      </section>
    </section>
  </chapter>
  <chapter label="B" status="1" xml:id="chapter_B">
    <title>Invented Service Classes</title>
    <section label="B.5" status="2" xml:id="sect_B.5">
      <title>Invented Service Classes</title>
      <para xml:id="para_sop_intro">An invented introduction to the SOP classes table.</para>
      <table frame="box" label="B.5-1" rules="all" xml:id="table_B.5-1">
        <caption>Standard SOP Classes</caption>
        <thead>
          <tr>
            <th><para>SOP Class Name</para></th>
            <th><para>SOP Class UID</para></th>
            <th><para>IOD Specification (defined in )</para></th>
            <th><para>Specialization</para></th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td><para>Invented Verification SOP Class</para></td>
            <td><para>1.2.840.10008.1.1</para></td>
            <td>
              <para>
                <olink targetdoc="PS3.3" targetptr="sect_A.1" xrefstyle="select: labelnumber"/>
              </para>
            </td>
            <td><para>1</para></td>
          </tr>
        </tbody>
      </table>
    </section>
  </chapter>
</book>
"""


@dataclass(frozen=True)
class _Corpus:
    """The invented corpus: its directory and its (part, rel_path) pairs."""

    directory: Path
    files: tuple[tuple[str, str], ...]


def _write_corpus(directory: Path) -> _Corpus:
    """Write the invented corpus into ``directory`` and return its file list."""
    registry = directory / "part06" / "part06.xml"
    registry.parent.mkdir(parents=True, exist_ok=True)
    registry.write_text(_registry_xml(60), encoding="utf-8")
    iods = directory / "part03" / "part03.xml"
    iods.parent.mkdir(parents=True, exist_ok=True)
    iods.write_text(_iod_xml(), encoding="utf-8")
    return _Corpus(directory, (("PS3.06", "part06/part06.xml"), ("PS3.03", "part03/part03.xml")))


def _hooks(corpus: _Corpus, *, fail_download: bool = False) -> tuple[Any, Any]:
    """Return offline ``(discover, download)`` hooks serving ``corpus`` into the source dir."""

    def discover() -> EditionInfo:
        files = tuple(
            RemoteFile(
                name=Path(rel).stem,
                part=part,
                url=f"https://source.invalid/{rel}",
                rel_path=rel,
            )
            for part, rel in corpus.files
        )
        return EditionInfo(
            edition=EDITION,
            base_url="https://source.invalid",
            files=files,
            release_notes_file=f"releasenotes_{EDITION}.xml",
            source="catalog",
        )

    def download(
        info: EditionInfo, xml_dir: Path, force: bool, progress: ProgressFn | None
    ) -> DownloadReport:
        if fail_download:
            raise RuntimeError("the source is unreachable")
        edition_dir = Path(xml_dir) / info.edition
        for _part, rel in corpus.files:
            dest = edition_dir / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(corpus.directory / rel, dest)
        if progress is not None:
            for index, (_part, rel) in enumerate(corpus.files):
                progress(index + 1, len(corpus.files), Path(rel).stem)
        return DownloadReport(
            downloaded=[Path(rel).stem for _part, rel in corpus.files],
            bytes_downloaded=len(corpus.files),
        )

    return discover, download


def _lenient_validate(directory: Path) -> list[str]:
    """Return a validate hook that always passes (the small corpus is below the §5.3 sizes)."""
    return []


def _build_index(config_path: Path, base: Path) -> LoadedConfig:
    """Build a fake-provider index over the invented corpus under ``base`` and freshen the state."""
    config = load_config(config_path, env=_isolated_env(base), cwd=base)
    corpus = _write_corpus(base / "corpus")
    discover, download = _hooks(corpus)
    manager = IndexManager(
        config,
        lambda: FakeEmbedding(dim=DIM),
        discover=discover,
        download=download,
        validate=_lenient_validate,
    )
    try:
        manager.build()
    finally:
        manager.close()
    save_state(
        config.state_path,
        {
            "edition": EDITION,
            "checked_at": datetime.now(UTC).isoformat(),
            "base_url": "https://source.invalid",
        },
    )
    return config


# --- fixtures and helpers ------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Remove every ``DICOM_DOCS_*`` variable so the environment cannot influence a test."""
    for name in list(os.environ):
        if name.startswith("DICOM_DOCS_"):
            monkeypatch.delenv(name, raising=False)


@pytest.fixture
def runner() -> CliRunner:
    """Return the Typer CLI runner of the tests."""
    return CliRunner()


@pytest.fixture
def fake_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make the CLI provider factory return the fake provider instead of a real one."""

    def provider(settings: EmbeddingSettings, **kwargs: Any) -> EmbeddingProvider:
        return FakeEmbedding(dim=DIM)

    monkeypatch.setattr(cli, "create_provider", provider)


@pytest.fixture
def hooked(monkeypatch: pytest.MonkeyPatch) -> Callable[[_Corpus], None]:
    """Return a factory wiring the CLI builds to offline corpus hooks and the fake provider."""

    def _make(corpus: _Corpus, *, fail_download: bool = False) -> None:
        discover, download = _hooks(corpus, fail_download=fail_download)

        def manager(config: LoadedConfig, factory: Callable[[], EmbeddingProvider]) -> IndexManager:
            return IndexManager(
                config, factory, discover=discover, download=download, validate=_lenient_validate
            )

        def provider(settings: EmbeddingSettings, **kwargs: Any) -> EmbeddingProvider:
            return FakeEmbedding(dim=DIM)

        monkeypatch.setattr(cli, "IndexManager", manager)
        monkeypatch.setattr(cli, "create_provider", provider)

    return _make


@pytest.fixture
def ready_base(tmp_path: Path) -> tuple[Path, LoadedConfig]:
    """Write the config, build a fake-provider index and a fresh state under ``tmp_path``."""
    config_path = tmp_path / "dicom-docs-mcp.toml"
    config_path.write_text(CONFIG_TOML, encoding="utf-8")
    return config_path, _build_index(config_path, tmp_path)


def _invoke(runner: CliRunner, config_path: Path, *args: str) -> Result:
    """Invoke the CLI with the given config file and arguments."""
    return runner.invoke(cli.app, ["--config", str(config_path), *args])


def _noop_progress(done: int, total: int, message: str) -> None:
    """A progress callback that ignores every report."""


class _InlineJobRunner:
    """A JobRunner stand-in that runs the build inline so the tests stay deterministic."""

    def __init__(self, state_path: Path) -> None:
        self.state_path = state_path

    def run(self, fn: Callable[[ProgressFn], None]) -> Job:
        fn(_noop_progress)
        return Job()


class _KilledBuildJobRunner:
    """A JobRunner stand-in that leaves an unfinished job state, as a build killed by the CLI
    process exiting would: the state is persisted with ``finished_at=None`` and never finalized."""

    def __init__(self, state_path: Path) -> None:
        self.state_path = state_path

    def run(self, fn: Callable[[ProgressFn], None]) -> Job:
        job = Job()
        data = load_state(self.state_path)
        data[JOB_STATE_KEY] = job.state.to_json()
        save_state(self.state_path, data)
        return job


# --- usage errors and help ------------------------------------------------------------------------


def test_no_command_is_a_usage_error(runner: CliRunner) -> None:
    """Without a command the CLI reports a usage error on stderr with exit code 2."""
    result = runner.invoke(cli.app, [])
    assert result.exit_code == 2
    assert "Missing command" in result.stderr


def test_unknown_command_is_a_usage_error(runner: CliRunner) -> None:
    """An unknown command is a usage error with exit code 2 and a clear message."""
    result = runner.invoke(cli.app, ["bogus"])
    assert result.exit_code == 2
    assert "No such command" in result.stderr


def test_help_lists_every_command_but_serve(runner: CliRunner) -> None:
    """The help lists the eight It13 commands and no ``serve`` (It14)."""
    result = runner.invoke(cli.app, ["--help"])
    assert result.exit_code == 0
    for name in (
        "init",
        "update",
        "status",
        "check-update",
        "search",
        "lookup-tag",
        "lookup-uid",
        "read-section",
    ):
        assert name in result.stdout
    # ``serve`` is It14: invoking it must be a usage error (the help text says "server").
    assert runner.invoke(cli.app, ["serve"]).exit_code == 2


def test_missing_config_file_is_an_error(runner: CliRunner, tmp_path: Path) -> None:
    """A ``--config`` that names no existing file is an error with exit code 1."""
    result = runner.invoke(cli.app, ["--config", str(tmp_path / "missing.toml"), "status"])
    assert result.exit_code == 1
    assert "error:" in result.stderr
    assert result.stdout == ""


# --- init -----------------------------------------------------------------------------------------


def test_init_builds_the_index(runner: CliRunner, tmp_path: Path, hooked: Any) -> None:
    """``init`` downloads the corpus, builds the index and prints one summary line on stdout."""
    config_path = tmp_path / "dicom-docs-mcp.toml"
    config_path.write_text(CONFIG_TOML, encoding="utf-8")
    hooked(_write_corpus(tmp_path / "corpus"))
    result = runner.invoke(cli.app, ["--config", str(config_path), "init"])
    assert result.exit_code == 0, result.stderr
    assert result.stdout.strip().startswith("Built index")
    assert (tmp_path / ".cache" / "index").is_dir()
    assert list((tmp_path / ".cache" / "index").glob("*/READY"))


def test_init_second_run_is_up_to_date(runner: CliRunner, tmp_path: Path, hooked: Any) -> None:
    """A second ``init`` over a current index builds nothing and says so."""
    config_path = tmp_path / "dicom-docs-mcp.toml"
    config_path.write_text(CONFIG_TOML, encoding="utf-8")
    hooked(_write_corpus(tmp_path / "corpus"))
    first = runner.invoke(cli.app, ["--config", str(config_path), "init"])
    assert first.exit_code == 0, first.stderr
    second = runner.invoke(cli.app, ["--config", str(config_path), "init"])
    assert second.exit_code == 0, second.stderr
    assert "up to date" in second.stdout


def test_init_force_rebuilds(runner: CliRunner, tmp_path: Path, hooked: Any) -> None:
    """``init --force`` rebuilds even when the index is current."""
    config_path = tmp_path / "dicom-docs-mcp.toml"
    config_path.write_text(CONFIG_TOML, encoding="utf-8")
    hooked(_write_corpus(tmp_path / "corpus"))
    assert runner.invoke(cli.app, ["--config", str(config_path), "init"]).exit_code == 0
    forced = runner.invoke(cli.app, ["--config", str(config_path), "init", "--force"])
    assert forced.exit_code == 0, forced.stderr
    assert forced.stdout.strip().startswith("Built index")


def test_init_no_wait_builds_in_the_background(
    runner: CliRunner, tmp_path: Path, hooked: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``init --no-wait`` starts the job, reports it and builds the index (inline stand-in)."""
    config_path = tmp_path / "dicom-docs-mcp.toml"
    config_path.write_text(CONFIG_TOML, encoding="utf-8")
    hooked(_write_corpus(tmp_path / "corpus"))
    monkeypatch.setattr(cli, "JobRunner", _InlineJobRunner)
    result = runner.invoke(cli.app, ["--config", str(config_path), "init", "--no-wait"])
    assert result.exit_code == 0, result.stderr
    assert "background" in result.stdout
    assert list((tmp_path / ".cache" / "index").glob("*/READY"))


def test_init_no_wait_does_not_leave_status_building(
    runner: CliRunner, tmp_path: Path, hooked: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """After a ``--no-wait`` build and a CLI exit, ``status`` must not report a dead job building.

    The killed build leaves ``finished_at=None``; the CLI registers an ``atexit`` hook that
    finalizes the job state on exit, so a later ``status`` no longer reports ``building``.
    """
    config_path = tmp_path / "dicom-docs-mcp.toml"
    config_path.write_text(CONFIG_TOML, encoding="utf-8")
    hooked(_write_corpus(tmp_path / "corpus"))
    monkeypatch.setattr(cli, "JobRunner", _KilledBuildJobRunner)

    cleanup: list[Callable[[], None]] = []
    monkeypatch.setattr(cli.atexit, "register", lambda fn, *args: cleanup.append(fn))

    result = runner.invoke(cli.app, ["--config", str(config_path), "init", "--no-wait"])
    assert result.exit_code == 0, result.stderr

    # While the killed job is still recorded as unfinished, status reports "building".
    before = _invoke(runner, config_path, "status", "--json")
    assert json.loads(before.stdout)["index"]["status"] == "building"

    # Simulate the CLI process exiting by running the registered atexit finalizer.
    assert cleanup, "the CLI must register an atexit hook to finalize an interrupted job"
    for finalize in cleanup:
        finalize()

    after = _invoke(runner, config_path, "status", "--json")
    assert after.exit_code == 0, after.stderr
    assert json.loads(after.stdout)["index"]["status"] != "building"


def test_init_download_failure_is_an_error(runner: CliRunner, tmp_path: Path, hooked: Any) -> None:
    """A failing download stage raises ``BuildError``: exit code 1 and nothing on stdout."""
    config_path = tmp_path / "dicom-docs-mcp.toml"
    config_path.write_text(CONFIG_TOML, encoding="utf-8")
    hooked(_write_corpus(tmp_path / "corpus"), fail_download=True)
    result = runner.invoke(cli.app, ["--config", str(config_path), "init"])
    assert result.exit_code == 1
    assert "error:" in result.stderr
    assert result.stdout == ""


# --- update ---------------------------------------------------------------------------------------


def test_update_is_up_to_date(
    runner: CliRunner, ready_base: tuple[Path, LoadedConfig], fake_provider: None
) -> None:
    """``update`` over a current index with a fresh edition check reports no work to do."""
    config_path, config = ready_base
    result = _invoke(runner, config_path, "update", "--yes")
    assert result.exit_code == 0, result.stderr
    assert "up to date" in result.stdout
    assert list(config.index_dir.glob("*/READY"))


def test_update_builds_a_missing_index(runner: CliRunner, tmp_path: Path, hooked: Any) -> None:
    """``update`` builds the index when none exists, with a fresh cached edition check."""
    config_path = tmp_path / "dicom-docs-mcp.toml"
    config_path.write_text(CONFIG_TOML, encoding="utf-8")
    config = load_config(config_path, env=_isolated_env(tmp_path), cwd=tmp_path)
    save_state(
        config.state_path,
        {
            "edition": EDITION,
            "checked_at": datetime.now(UTC).isoformat(),
            "base_url": "https://source.invalid",
        },
    )
    hooked(_write_corpus(tmp_path / "corpus"))
    result = runner.invoke(cli.app, ["--config", str(config_path), "update", "--yes"])
    assert result.exit_code == 0, result.stderr
    assert result.stdout.strip().startswith("Built index")
    assert list(config.index_dir.glob("*/READY"))


# --- status ---------------------------------------------------------------------------------------


def test_status_ready_json_matches_the_model(
    runner: CliRunner, ready_base: tuple[Path, LoadedConfig]
) -> None:
    """``status --json`` prints the whole §5.11 model and nothing else on stdout."""
    config_path, config = ready_base
    result = _invoke(runner, config_path, "status", "--json")
    assert result.exit_code == 0, result.stderr
    data = json.loads(result.stdout)
    model = StatusResult.model_validate(data)
    assert model.index.status == "ready"
    assert model.index.key is not None and model.index.key.startswith(EDITION)
    assert model.index.chunk_count > 0
    assert model.index.embedding is not None
    assert model.index.embedding.provider == "fake"
    assert {part.part for part in model.index.parts} == {"PS3.03", "PS3.06"}
    assert model.storage.config_path == str(config_path)
    assert model.remote_edition == EDITION
    assert model.update_available is False


def test_status_human_output(runner: CliRunner, ready_base: tuple[Path, LoadedConfig]) -> None:
    """The human ``status`` reports the ready index, its parts and the storage on stdout."""
    config_path, _config = ready_base
    result = _invoke(runner, config_path, "status")
    assert result.exit_code == 0, result.stderr
    assert "Index: ready" in result.stdout
    assert "PS3.06" in result.stdout
    assert "fake" in result.stdout


def test_status_missing_index(runner: CliRunner, tmp_path: Path) -> None:
    """``status`` over a fresh directory reports a missing index and exits 0."""
    config_path = tmp_path / "dicom-docs-mcp.toml"
    config_path.write_text(CONFIG_TOML, encoding="utf-8")
    result = _invoke(runner, config_path, "status", "--json")
    assert result.exit_code == 0, result.stderr
    data = json.loads(result.stdout)
    assert data["index"]["status"] == "missing"
    assert data["remote_edition"] is None


def test_status_error_when_the_index_directory_is_gone(
    runner: CliRunner, ready_base: tuple[Path, LoadedConfig]
) -> None:
    """A pointer without its index directory reports the error status and exits 0."""
    config_path, config = ready_base
    key = json.loads(config.current_pointer.read_text(encoding="utf-8"))["key"]
    shutil.rmtree(config.index_dir / str(key))
    result = _invoke(runner, config_path, "status", "--json")
    assert result.exit_code == 0, result.stderr
    assert json.loads(result.stdout)["index"]["status"] == "error"


def test_status_warns_on_a_corrupt_pointer(
    runner: CliRunner, ready_base: tuple[Path, LoadedConfig], caplog: pytest.LogCaptureFixture
) -> None:
    """A present-but-corrupt ``CURRENT.json`` is warned about, not silently read as missing."""
    config_path, config = ready_base
    config.current_pointer.write_text("{not valid json", encoding="utf-8")
    with caplog.at_level(logging.WARNING):
        result = _invoke(runner, config_path, "status")
    assert result.exit_code == 0, result.stderr
    cli_messages = [
        record.getMessage() for record in caplog.records if record.name == "dicom_docs_mcp.cli"
    ]
    assert any("could not parse" in message for message in cli_messages), cli_messages


# --- check-update -------------------------------------------------------------------------------


def test_check_update_reports_the_cached_edition(
    runner: CliRunner, ready_base: tuple[Path, LoadedConfig]
) -> None:
    """``check-update`` honours a fresh cached check (no network) and matches the model."""
    config_path, _config = ready_base
    result = _invoke(runner, config_path, "check-update", "--json")
    assert result.exit_code == 0, result.stderr
    data = json.loads(result.stdout)
    model = StatusResult.model_validate(data)
    assert model.remote_edition == EDITION
    assert model.update_available is False
    assert model.last_edition_check_at is not None


def test_check_update_reports_a_new_edition(
    runner: CliRunner, ready_base: tuple[Path, LoadedConfig]
) -> None:
    """A cached remote edition newer than the index reports an available update."""
    config_path, config = ready_base
    save_state(
        config.state_path,
        {
            "edition": "2027a",
            "checked_at": datetime.now(UTC).isoformat(),
            "base_url": "https://source.invalid",
        },
    )
    result = _invoke(runner, config_path, "check-update")
    assert result.exit_code == 0, result.stderr
    assert "new documentation edition" in result.stdout
    assert "2027a" in result.stdout


# --- search ---------------------------------------------------------------------------------------


def test_search_finds_hits(
    runner: CliRunner, ready_base: tuple[Path, LoadedConfig], fake_provider: None
) -> None:
    """``search`` fuses the legs over the fake-provider index and prints the hits."""
    config_path, _config = ready_base
    result = _invoke(runner, config_path, "search", "Pixel")
    assert result.exit_code == 0, result.stderr
    assert "candidate chunk(s)" in result.stdout
    assert "1. [" in result.stdout


def test_search_with_filters(
    runner: CliRunner, ready_base: tuple[Path, LoadedConfig], fake_provider: None
) -> None:
    """``search`` caps the hits at ``--limit``; the part filter is accepted (plan §5.11).

    Every chunk of the invented corpus is generic (its IODs are not in the modality mapping), so
    the part filter cannot shrink the candidate set here; the limit is the observable filter. The
    query matches four chunks, so ``--limit 2`` must return at most two (four if it were ignored).
    """
    config_path, _config = ready_base
    result = _invoke(runner, config_path, "search", "Invented", "--part", "PS3.03", "--limit", "2")
    assert result.exit_code == 0, result.stderr
    assert "candidate chunk(s)" in result.stdout
    hit_lines = [line for line in result.stdout.splitlines() if re.match(r"\d+\. \[", line)]
    assert 0 < len(hit_lines) <= 2, result.stdout


def test_search_part_outside_the_index_is_a_usage_error(
    runner: CliRunner, ready_base: tuple[Path, LoadedConfig], fake_provider: None
) -> None:
    """A valid part notation outside the index is a ``FilterError``: exit code 2."""
    config_path, _config = ready_base
    result = _invoke(runner, config_path, "search", "Invented", "--part", "PS3.05")
    assert result.exit_code == 2
    assert "error:" in result.stderr


def test_search_bad_limit_is_a_usage_error(
    runner: CliRunner, ready_base: tuple[Path, LoadedConfig], fake_provider: None
) -> None:
    """``--limit 0`` breaks the click range: exit code 2."""
    config_path, _config = ready_base
    result = _invoke(runner, config_path, "search", "Invented", "--limit", "0")
    assert result.exit_code == 2


def test_search_limit_above_max_is_a_usage_error(
    runner: CliRunner, ready_base: tuple[Path, LoadedConfig], fake_provider: None
) -> None:
    """``--limit 26`` exceeds the §5.11 maximum of 25: exit code 2, not a silent clamp."""
    config_path, _config = ready_base
    result = _invoke(runner, config_path, "search", "Invented", "--limit", "26")
    assert result.exit_code == 2


def test_search_without_an_index_is_an_error(
    runner: CliRunner, tmp_path: Path, fake_provider: None
) -> None:
    """``search`` over a directory without an index is an ``IndexNotReadyError``: exit code 1."""
    config_path = tmp_path / "dicom-docs-mcp.toml"
    config_path.write_text(CONFIG_TOML, encoding="utf-8")
    result = _invoke(runner, config_path, "search", "anything")
    assert result.exit_code == 1
    assert "error:" in result.stderr


# --- lookup-tag -----------------------------------------------------------------------------------


def test_lookup_tag_registry_tag(runner: CliRunner, ready_base: tuple[Path, LoadedConfig]) -> None:
    """A registry tag returns its registry row and its usages."""
    config_path, _config = ready_base
    result = _invoke(runner, config_path, "lookup-tag", "(0010,0010)")
    assert result.exit_code == 0, result.stderr
    assert "(0010,0010): registry" in result.stdout
    assert "usage(s)" in result.stdout


def test_lookup_tag_keyword(runner: CliRunner, ready_base: tuple[Path, LoadedConfig]) -> None:
    """A registry keyword resolves to its tag."""
    config_path, _config = ready_base
    result = _invoke(runner, config_path, "lookup-tag", "InventedElement1")
    assert result.exit_code == 0, result.stderr
    assert "(0010,0001)" in result.stdout


def test_lookup_tag_unknown_is_not_an_error(
    runner: CliRunner, ready_base: tuple[Path, LoadedConfig]
) -> None:
    """An unknown tag reports ``not_found`` with a hint and exits 0."""
    config_path, _config = ready_base
    result = _invoke(runner, config_path, "lookup-tag", "(FFFF,EEEE)")
    assert result.exit_code == 0, result.stderr
    assert "not_found" in result.stdout


def test_lookup_tag_too_many_inputs_is_a_usage_error(
    runner: CliRunner, ready_base: tuple[Path, LoadedConfig]
) -> None:
    """More than the 50 inputs of §5.11 are a usage error: exit code 2."""
    config_path, _config = ready_base
    tags = [f"(0010,{index:04x})" for index in range(51)]
    result = _invoke(runner, config_path, "lookup-tag", *tags)
    assert result.exit_code == 2


# --- lookup-uid ----------------------------------------------------------------------------------


def test_lookup_uid_finds_the_sop_class(
    runner: CliRunner, ready_base: tuple[Path, LoadedConfig]
) -> None:
    """A UID of the corpus returns its name and location."""
    config_path, _config = ready_base
    result = _invoke(runner, config_path, "lookup-uid", "1.2.840.10008.1.1")
    assert result.exit_code == 0, result.stderr
    assert "1.2.840.10008.1.1" in result.stdout
    assert "Invented Verification" in result.stdout


def test_lookup_uid_unknown_is_not_an_error(
    runner: CliRunner, ready_base: tuple[Path, LoadedConfig]
) -> None:
    """A valid but unknown UID reports no matches and exits 0."""
    config_path, _config = ready_base
    result = _invoke(runner, config_path, "lookup-uid", "1.2.3.4.5")
    assert result.exit_code == 0, result.stderr
    assert "No UID matches" in result.stdout


def test_lookup_uid_malformed_is_a_usage_error(
    runner: CliRunner, ready_base: tuple[Path, LoadedConfig]
) -> None:
    """A value that is no UID raises ``UidParseError``: exit code 2."""
    config_path, _config = ready_base
    result = _invoke(runner, config_path, "lookup-uid", "not a uid")
    assert result.exit_code == 2


# --- read-section -------------------------------------------------------------------------------


def test_read_section_by_id(runner: CliRunner, ready_base: tuple[Path, LoadedConfig]) -> None:
    """``read-section`` prints the section title, its prose and its tables."""
    config_path, _config = ready_base
    result = _invoke(runner, config_path, "read-section", "PS3.03", "sect_C.7.6.2")
    assert result.exit_code == 0, result.stderr
    assert "Image Plane Module" in result.stdout
    assert "invented introduction to the image plane module" in result.stdout
    assert "Table C.7-10" in result.stdout


def test_read_section_by_label_and_part_notation(
    runner: CliRunner, ready_base: tuple[Path, LoadedConfig]
) -> None:
    """The section label and the short part notation both resolve."""
    config_path, _config = ready_base
    result = _invoke(runner, config_path, "read-section", "3", "C.7.6.2")
    assert result.exit_code == 0, result.stderr
    assert "Image Plane Module" in result.stdout


def test_read_section_unknown_is_a_usage_error(
    runner: CliRunner, ready_base: tuple[Path, LoadedConfig]
) -> None:
    """An unknown section is a usage error: exit code 2."""
    config_path, _config = ready_base
    result = _invoke(runner, config_path, "read-section", "PS3.03", "sect_NOPE")
    assert result.exit_code == 2
