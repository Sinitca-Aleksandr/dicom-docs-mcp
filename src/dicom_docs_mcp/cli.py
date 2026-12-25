"""Command-line interface of dicom-docs-mcp (plan §5.6, §5.11, §5.12; iteration It13).

The commands ``init``, ``update``, ``status``, ``check-update`` and the debug commands
``search``, ``lookup-tag``, ``lookup-uid`` and ``read-section`` share one configuration
(:func:`dicom_docs_mcp.config.load_config`) and one
:class:`~dicom_docs_mcp.index.manager.IndexManager` per invocation. Rich logs and progress go
to stderr, command output goes to stdout, and the exit codes follow the contract: 0 ok,
1 error, 2 usage. ``serve`` is added in It14.
"""

from __future__ import annotations

import atexit
import json
import logging
import sys
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Final, NoReturn

import typer
from rich.console import Console
from rich.logging import RichHandler
from rich.progress import Progress as RichProgress

from dicom_docs_mcp.config import ConfigError, LoadedConfig, load_config
from dicom_docs_mcp.embedding.base import EmbeddingError, EmbeddingProvider
from dicom_docs_mcp.embedding.factory import create_provider
from dicom_docs_mcp.index import lookups
from dicom_docs_mcp.index.errors import IndexCorruptError, IndexNotReadyError
from dicom_docs_mcp.index.jobs import (
    JOB_STATE_KEY,
    Job,
    JobBusyError,
    JobRunner,
    JobState,
    ProgressFn,
    load_job_state,
)
from dicom_docs_mcp.index.manager import BuildReason, IndexHandle, IndexManager
from dicom_docs_mcp.index.pipeline import BuildError, BuildResult
from dicom_docs_mcp.index.schema import READY_FILE_NAME
from dicom_docs_mcp.index.search import hybrid_search, resolve_filters
from dicom_docs_mcp.models import (
    SearchResult,
    SectionRead,
    StatusEmbedding,
    StatusIndex,
    StatusJob,
    StatusPart,
    StatusResult,
    StatusStorage,
    TagLookupResults,
    UidLookupResults,
)
from dicom_docs_mcp.server.app import create_app, setup_server_logging
from dicom_docs_mcp.server.context import ServerContext
from dicom_docs_mcp.source.check import check_remote_edition, load_state, save_state

logger: Final = logging.getLogger("dicom_docs_mcp.cli")
"""Logger of the CLI module; warnings about unreadable state files and interrupted jobs."""

__all__ = ["app", "main"]

_ERROR_EXIT: Final = 1
"""Exit code of a failed command: a config, index, build, job or provider error."""

_USAGE_EXIT: Final = 2
"""Exit code of a usage error: bad arguments or a missing command."""

app = typer.Typer(
    name="dicom-docs-mcp",
    help="MCP server that gives AI agents offline access to the DICOM Standard.",
    invoke_without_command=True,
    no_args_is_help=False,
)


# --- shared helpers ------------------------------------------------------------------------------


def _fail(message: str, code: int = _ERROR_EXIT) -> NoReturn:
    """Write the error message to stderr and exit with ``code``."""
    typer.echo(f"error: {message}", err=True)
    raise typer.Exit(code)


@contextmanager
def _exit_codes() -> Iterator[None]:
    """Turn the typed exceptions of the commands into exit codes 1 (error) and 2 (usage)."""
    try:
        yield
    except ConfigError as exc:
        _fail(exc.message)
    except (IndexNotReadyError, IndexCorruptError, BuildError, JobBusyError, EmbeddingError) as exc:
        _fail(str(exc))
    except ValueError as exc:
        # PartParseError, TagParseError, UidParseError, FilterError and the argument checks of
        # the lookups are all ValueErrors: they are usage errors, not failures.
        _fail(str(exc), _USAGE_EXIT)


def _configure_logging() -> None:
    """Add a rich stderr handler when the root logger has none; pytest keeps its own handlers."""
    root = logging.getLogger()
    if not root.handlers:
        root.addHandler(RichHandler(console=Console(stderr=True), show_path=False))


def _load(ctx: typer.Context) -> LoadedConfig:
    """Return the configuration named by the global ``--config`` option."""
    return load_config(ctx.obj)


def _provider_factory(config: LoadedConfig) -> Callable[[], EmbeddingProvider]:
    """Return the factory that builds the embedding provider the settings select."""
    settings = config.settings

    def factory() -> EmbeddingProvider:
        return create_provider(
            settings.embedding,
            max_retries=settings.source.max_retries,
            timeout_seconds=settings.source.timeout_seconds,
        )

    return factory


def _make_manager(config: LoadedConfig) -> IndexManager:
    """Return the one IndexManager of the invocation with the configured provider."""
    return IndexManager(config, _provider_factory(config))


def _build(manager: IndexManager, *, force: bool, reason: BuildReason | None = None) -> BuildResult:
    """Run the build with a rich progress bar on stderr and return its result."""
    with RichProgress(console=Console(stderr=True)) as progress:
        task = progress.add_task("build", total=None)

        def report(done: int, total: int, message: str) -> None:
            progress.update(task, completed=done, total=total or None, description=message)

        return manager.build(reason=reason, force=force, progress=report)


def _report_build(result: BuildResult) -> None:
    """Print the summary of a finished build on stdout."""
    typer.echo(
        f"Built index {result.key} (edition {result.edition}, {result.chunks} chunks, "
        f"{result.duration_seconds:.1f} s)."
    )


def _read_json(path: Path) -> object:
    """Return the JSON document at ``path``, or ``None`` when it is absent or unreadable.

    An absent file is silent; a present file that cannot be read or parsed is warned about so a
    corrupt ``CURRENT.json`` or ``READY`` is not mistaken for a missing one (§7.4: never swallow).
    """
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        logger.warning("could not read %s: %s", path, exc)
        return None
    except ValueError as exc:
        logger.warning("could not parse the JSON at %s: %s", path, exc)
        return None


def _pointer_key(config: LoadedConfig) -> str | None:
    """Return the index key of ``CURRENT.json``, or ``None`` when it is absent or unreadable."""
    data = _read_json(config.current_pointer)
    if isinstance(data, dict):
        key = data.get("key")
        if isinstance(key, str) and key:
            return key
    return None


# --- the commands -------------------------------------------------------------------------------


@app.callback()
def _root(
    ctx: typer.Context,
    config: Annotated[
        Path | None,
        typer.Option(
            "--config", help="TOML configuration file to load instead of the lookup order."
        ),
    ] = None,
) -> None:
    """Store ``--config`` for the commands and report a usage error when none is given."""
    ctx.obj = config
    _configure_logging()
    if ctx.invoked_subcommand is None:
        ctx.fail("Missing command.")


@app.command("init")
def init(
    ctx: typer.Context,
    force: Annotated[
        bool, typer.Option("--force", help="Rebuild even when the index is current.")
    ] = False,
    wait: Annotated[
        bool, typer.Option("--wait/--no-wait", help="Wait for the build, or start it and return.")
    ] = True,
) -> None:
    """Download the source edition and build the index (plan §5.3, §5.12)."""
    with _exit_codes():
        config = _load(ctx)
        manager = _make_manager(config)
        reason = manager.needs_build()
        if reason is None and not force:
            manager.close()
            typer.echo("The index is up to date; nothing to do.")
            return
        if not wait:
            _start_background(config, manager, force=force, reason=reason)
            return
        try:
            _report_build(_build(manager, force=force, reason=reason))
        finally:
            manager.close()


def _register_dead_job_cleanup(job: Job, state_path: Path) -> None:
    """Finalize ``job`` on CLI exit so a build killed by process exit is not reported building.

    ``init --no-wait`` runs the build on a daemon thread; when this process exits the build is
    killed and the persisted state would keep ``finished_at=None`` forever, making ``status``
    report a dead job as ``building``. The real background-build lifecycle is owned by It15.
    """

    def _cleanup() -> None:
        state = job.state
        if state.finished_at is not None:
            return
        finalized = replace(
            state,
            finished_at=datetime.now(UTC).isoformat(),
            error="the CLI process exited before the build completed",
        )
        try:
            data = load_state(state_path)
            data[JOB_STATE_KEY] = finalized.to_json()
            save_state(state_path, data)
        except (OSError, TypeError, ValueError) as exc:
            logger.warning("could not finalize the interrupted job state: %s", exc)

    atexit.register(_cleanup)


def _start_background(
    config: LoadedConfig, manager: IndexManager, *, force: bool, reason: BuildReason | None = None
) -> None:
    """Start the build on a background job and tell where its state lives (plan §5.3)."""
    runner = JobRunner(config.state_path)

    def run(progress: ProgressFn) -> None:
        manager.build(reason=reason, force=force, progress=progress)

    job = runner.run(run)
    _register_dead_job_cleanup(job, config.state_path)
    typer.echo(
        'The build runs in the background; its state is the "job" key of '
        f'{config.state_path}. Run "dicom-docs-mcp status" to watch it.'
    )
    typer.echo("note: the job runs inside this process and stops when the command exits", err=True)


@app.command("update")
def update(
    ctx: typer.Context,
    force: Annotated[
        bool, typer.Option("--force", help="Rebuild even when the index is current.")
    ] = False,
    yes: Annotated[bool, typer.Option("--yes", "-y", help="Skip the confirmation prompt.")] = False,
) -> None:
    """Check the remote edition and rebuild the index when it changed (plan §5.12)."""
    with _exit_codes():
        config = _load(ctx)
        manager = _make_manager(config)
        try:
            check = check_remote_edition(config, load_state(config.state_path), datetime.now(UTC))
            if check.error is not None:
                typer.echo(f"warning: the edition check failed: {check.error}", err=True)
            reason = manager.needs_build()
            if reason is None and not force:
                typer.echo(
                    "The index is up to date "
                    f"(remote edition: {check.remote_edition or 'unknown'})."
                )
                return
            if (
                not yes
                and sys.stdin.isatty()
                and not typer.confirm(f"Rebuild the index ({reason or 'forced'})?")
            ):
                typer.echo("Aborted.")
                return
            _report_build(_build(manager, force=force, reason=reason))
        finally:
            manager.close()


@app.command("status")
def status(
    ctx: typer.Context,
    as_json: Annotated[
        bool, typer.Option("--json", help="Print the §5.11 status model as JSON.")
    ] = False,
) -> None:
    """Report the index, the background job and the storage (plan §5.11 get_status)."""
    with _exit_codes():
        config = _load(ctx)
        manager = _make_manager(config)
        try:
            result = _status_result(config, manager)
        finally:
            manager.close()
    if as_json:
        typer.echo(json.dumps(result.model_dump(mode="json"), indent=2))
    else:
        _print_status(result)


@app.command("check-update")
def check_update(
    ctx: typer.Context,
    as_json: Annotated[
        bool, typer.Option("--json", help="Print the §5.11 status model as JSON.")
    ] = False,
) -> None:
    """Check the remote documentation edition, honouring the update interval (plan §5.12)."""
    with _exit_codes():
        config = _load(ctx)
        manager = _make_manager(config)
        try:
            check = check_remote_edition(config, load_state(config.state_path), datetime.now(UTC))
            result = _status_result(config, manager)
        finally:
            manager.close()
    if check.error is not None:
        typer.echo(f"warning: the edition check failed: {check.error}", err=True)
    if as_json:
        typer.echo(json.dumps(result.model_dump(mode="json"), indent=2))
    elif result.update_available:
        typer.echo(
            f"A new documentation edition is available: {result.remote_edition} "
            f"(the index is {result.edition or 'missing'})."
        )
    else:
        typer.echo(f"The remote edition is {result.remote_edition or 'unknown'}.")


@app.command("serve")
def serve(
    ctx: typer.Context,
    transport: Annotated[
        str | None,
        typer.Option("--transport", help='MCP transport: "stdio" (default) or "http".'),
    ] = None,
    host: Annotated[
        str | None, typer.Option("--host", help="Bind address of the http transport.")
    ] = None,
    port: Annotated[
        int | None,
        typer.Option("--port", min=1, max=65535, help="TCP port of the http transport."),
    ] = None,
    path: Annotated[
        str | None,
        typer.Option("--path", help='Mount path of the http transport, e.g. "/mcp".'),
    ] = None,
) -> None:
    """Run the MCP server with the read tools of plan §5.11 (§5.12).

    ``--transport``, ``--host``, ``--port`` and ``--path`` override the ``[server]`` settings. In
    stdio mode stdout is the MCP protocol channel, so logs go to stderr plus a rotating file under
    the cache directory (§5.12).
    """
    with _exit_codes():
        config = _load(ctx)
        server_settings = config.settings.server
        chosen = transport or server_settings.transport
        if chosen not in ("stdio", "http"):
            _fail(f'transport must be "stdio" or "http", got {transport!r}', _USAGE_EXIT)
        manager = _make_manager(config)
        try:
            context = ServerContext(config, manager)
            mcp_server = create_app(context)
            setup_server_logging(config.log_dir)
            if chosen == "http":
                mcp_server.run(
                    transport="http",
                    host=host or server_settings.host,
                    port=port or server_settings.port,
                    path=path or server_settings.path,
                    show_banner=False,
                )
            else:
                mcp_server.run(transport="stdio", show_banner=False)
        finally:
            manager.close()


# --- status helpers ------------------------------------------------------------------------------


def _status_result(config: LoadedConfig, manager: IndexManager) -> StatusResult:
    """Build the §5.11 status model without touching the embedding provider."""
    state = load_state(config.state_path)
    job_state = load_job_state(config.state_path)
    handle = manager.active()
    key = _pointer_key(config)
    remote = state.get("edition")
    remote = remote if isinstance(remote, str) and remote else None
    checked_at = state.get("checked_at")
    checked_at = checked_at if isinstance(checked_at, str) else None
    edition = key.split("-", 1)[0] if key else None
    if job_state is not None and job_state.finished_at is None:
        index = StatusIndex(status="building", key=key)
    elif handle is not None:
        index = _ready_index(config, handle)
    elif key is not None:
        index = StatusIndex(status="error", key=key)
    else:
        index = StatusIndex(status="missing")
    return StatusResult(
        edition=edition,
        # §5.11 is ambiguous when a remote edition is known but no local index exists
        # (``edition is None``): this reports ``update_available=False`` because there is no
        # installed edition to update. It15's ``get_status`` owns the semantics and should
        # decide; the behaviour is intentionally left unchanged here.
        update_available=remote is not None and edition is not None and remote != edition,
        index=index,
        job=_status_job(job_state),
        storage=StatusStorage(
            xml_dir=str(config.xml_dir),
            cache_dir=str(config.cache_dir),
            config_path=str(config.config_path) if config.config_path is not None else None,
        ),
        last_edition_check_at=checked_at,
        remote_edition=remote,
        unmapped_iods=_unmapped_iods(handle),
    )


def _ready_index(config: LoadedConfig, handle: IndexHandle) -> StatusIndex:
    """Return the ready status of the leased index: its parts, chunk count and embedding."""
    reader = handle.reader
    ready = _read_json(config.index_dir / handle.key / READY_FILE_NAME)
    built_at = ready.get("built_at") if isinstance(ready, dict) else None
    built_at = built_at if isinstance(built_at, str) else None
    conn = reader.connection()
    counts = {
        str(row[0]): int(row[1])
        for row in conn.execute("SELECT part, COUNT(*) FROM chunks GROUP BY part")
    }
    parts = [
        StatusPart(
            part=str(row[0]),
            title=str(row[1]) if row[1] else "",
            status=str(row[2]) if row[2] else "",
            chunk_count=counts.get(str(row[0]), 0),
            warning_count=_warning_count(row[3]),
        )
        for row in conn.execute(
            "SELECT part, title, status, warnings_json FROM parts ORDER BY part"
        )
    ]
    meta = handle.meta
    provider = meta.get("embedding_provider")
    model = meta.get("embedding_model")
    dim = meta.get("embedding_dim")
    embedding: StatusEmbedding | None = None
    if provider and model and dim is not None and dim.isdigit():
        embedding = StatusEmbedding(provider=provider, model=model, dim=int(dim))
    return StatusIndex(
        status="ready",
        key=handle.key,
        built_at=built_at,
        chunk_count=reader.chunk_count,
        parts=parts,
        embedding=embedding,
    )


def _status_job(state: JobState | None) -> StatusJob | None:
    """Return the §5.11 job model of a persisted job state, ``None`` when there is none."""
    if state is None:
        return None
    return StatusJob(
        stage=state.stage,
        done=state.done,
        total=state.total,
        message=state.message,
        started_at=state.started_at or None,
        error=state.error,
    )


def _unmapped_iods(handle: IndexHandle | None) -> list[str]:
    """Return the IOD names the modality mapping does not cover (§5.9), ``[]`` without an index."""
    if handle is None:
        return []
    return [
        str(row[0])
        for row in handle.reader.connection().execute(
            "SELECT name FROM iods WHERE mapped = 0 ORDER BY name"
        )
    ]


def _warning_count(raw: object) -> int:
    """Return the number of build warnings of a ``parts`` row, 0 when absent or corrupt."""
    if not raw:
        return 0
    try:
        data: object = json.loads(str(raw))
    except ValueError:
        return 0
    return len(data) if isinstance(data, list) else 0


def _print_status(result: StatusResult) -> None:
    """Print the human-readable status of plan §5.11 on stdout."""
    index = result.index
    typer.echo(f"Edition: {result.edition or 'unknown'}")
    line = f"Index: {index.status}"
    if index.key:
        line += f" ({index.key})"
    typer.echo(line)
    if index.status == "ready":
        typer.echo(f"  {index.chunk_count} chunk(s), built at {index.built_at or 'unknown'}")
        for part in index.parts:
            typer.echo(
                f"  {part.part}: {part.chunk_count} chunk(s), {part.warning_count} warning(s)"
            )
        if index.embedding is not None:
            typer.echo(
                f"  embedding: {index.embedding.provider} / {index.embedding.model} "
                f"(dim {index.embedding.dim})"
            )
    if result.job is not None:
        typer.echo(
            f"Job: {result.job.stage} {result.job.done}/{result.job.total} — {result.job.message}"
        )
    if result.remote_edition is not None:
        typer.echo(
            f"Remote edition: {result.remote_edition} "
            f"(checked {result.last_edition_check_at or 'unknown'})"
        )
    if result.update_available:
        typer.echo("Update available: yes")
    if result.unmapped_iods:
        typer.echo(f"Unmapped IODs: {', '.join(result.unmapped_iods[:10])}")
    typer.echo(f"Source: {result.storage.xml_dir}")
    typer.echo(f"Cache: {result.storage.cache_dir}")
    typer.echo(f"Config: {result.storage.config_path or '(built-in defaults)'}")


# --- debug commands ------------------------------------------------------------------------------


@app.command("search")
def search(
    ctx: typer.Context,
    query: Annotated[
        str, typer.Argument(help="Search query; a tag such as (0010,0010) matches exactly.")
    ],
    part: Annotated[
        str | None, typer.Option("--part", help="Canonical part id filter (any §5.1 notation).")
    ] = None,
    modality: Annotated[
        str | None, typer.Option("--modality", help="Modality code filter, e.g. CT.")
    ] = None,
    iod: Annotated[
        str | None, typer.Option("--iod", help="IOD name filter (exact or unique substring).")
    ] = None,
    limit: Annotated[
        int | None,
        typer.Option("--limit", min=1, max=25, help="Largest number of hits (1..25)."),
    ] = None,
) -> None:
    """Hybrid vector and keyword search over the active index (plan §5.11 search_docs)."""
    with _exit_codes():
        config = _load(ctx)
        manager = _make_manager(config)
        try:
            handle = manager.acquire()
            try:
                settings = config.settings
                candidates = resolve_filters(handle.reader, part, modality, iod)
                result = hybrid_search(
                    handle.reader,
                    handle.matrix,
                    manager.provider,
                    query,
                    candidates,
                    limit if limit is not None else settings.search.limit_default,
                    html_base_url=settings.source.html_base_url,
                    rrf_k=settings.search.rrf_k,
                    max_per_section=settings.search.max_per_section,
                )
            finally:
                handle.close()
        finally:
            manager.close()
    _print_search(result)


@app.command("lookup-tag")
def lookup_tag(
    ctx: typer.Context,
    tags: Annotated[
        list[str],
        typer.Argument(help="One or more tags or keywords, e.g. (0010,0010) or PatientName."),
    ],
) -> None:
    """Look up data elements by tag or keyword (plan §5.11 lookup_tag)."""
    with _exit_codes():
        config = _load(ctx)
        manager = _make_manager(config)
        try:
            handle = manager.acquire()
            try:
                result = lookups.lookup_tags(
                    handle.reader, tags, html_base_url=config.settings.source.html_base_url
                )
            finally:
                handle.close()
        finally:
            manager.close()
    _print_tags(result)


@app.command("lookup-uid")
def lookup_uid(
    ctx: typer.Context,
    uid: Annotated[str, typer.Argument(help="A UID value, e.g. 1.2.840.10008.1.1.")],
) -> None:
    """Look up one UID in the index (plan §5.11 lookup_uid)."""
    with _exit_codes():
        config = _load(ctx)
        manager = _make_manager(config)
        try:
            handle = manager.acquire()
            try:
                result = lookups.lookup_uids(
                    handle.reader, uid=uid, html_base_url=config.settings.source.html_base_url
                )
            finally:
                handle.close()
        finally:
            manager.close()
    _print_uids(result)


@app.command("read-section")
def read_section(
    ctx: typer.Context,
    part: Annotated[str, typer.Argument(help="Part in any §5.1 notation, e.g. PS3.03 or 3.")],
    section: Annotated[
        str,
        typer.Argument(help="Section id, label, or the xml:id of a table, figure or paragraph."),
    ],
) -> None:
    """Read one section of the standard (plan §5.11 read_section)."""
    with _exit_codes():
        config = _load(ctx)
        manager = _make_manager(config)
        try:
            handle = manager.acquire()
            try:
                result = lookups.read_section(
                    handle.reader,
                    part,
                    section,
                    html_base_url=config.settings.source.html_base_url,
                )
            finally:
                handle.close()
        finally:
            manager.close()
    _print_section(result)


# --- debug output -------------------------------------------------------------------------------


def _print_search(result: SearchResult) -> None:
    """Print the human-readable search result of plan §5.11 on stdout."""
    typer.echo(f"{len(result.hits)} hit(s) of {result.candidate_count} candidate chunk(s).")
    if result.degraded is not None:
        typer.echo(f"Degraded: {result.degraded}")
    for hit in result.hits:
        typer.echo(
            f"{hit.rank}. [{hit.score:.3f}] {hit.part} {hit.section_label} {hit.section_title} "
            f"({'+'.join(hit.sources)})"
        )
        typer.echo(f"   {hit.snippet}")
    for code in result.codes:
        typer.echo(f"code: {code.cid} {code.code_value} = {code.meaning}")
    if result.tag_match is not None:
        typer.echo(
            f"tag: {result.tag_match.tag_str} {result.tag_match.name} "
            f"({result.tag_match.keyword}, {result.tag_match.vr})"
        )


def _print_tags(result: TagLookupResults) -> None:
    """Print the human-readable tag lookups of plan §5.11 on stdout."""
    for entry in result.results:
        label = entry.parsed.tag_str or entry.input
        typer.echo(f"{label}: {entry.parsed.match_kind}")
        if entry.registry is not None:
            typer.echo(
                f"  {entry.registry.name} ({entry.registry.keyword}, {entry.registry.vr}) "
                f"in {entry.registry.registry} {entry.registry.section_label}"
            )
        if entry.hint is not None:
            typer.echo(f"  hint: {entry.hint}")
        typer.echo(
            f"  {entry.usage_total} usage(s), {len(entry.definitions)} definition(s), "
            f"{len(entry.mentions)} mention(s)"
        )


def _print_uids(result: UidLookupResults) -> None:
    """Print the human-readable UID lookups of plan §5.11 on stdout."""
    if not result.results:
        typer.echo("No UID matches.")
        return
    for entry in result.results:
        typer.echo(
            f"{entry.uid}: {entry.name} ({entry.uid_type}) — {entry.part} "
            f"{entry.section_label} {entry.title}"
        )


def _print_section(result: SectionRead) -> None:
    """Print the human-readable section read of plan §5.11 on stdout."""
    typer.echo(f"{result.label} {result.title}")
    typer.echo(result.breadcrumb)
    if result.text_md:
        typer.echo(result.text_md)
    for table in result.tables:
        typer.echo(f"Table {table.label}: {table.caption}")
        typer.echo(table.markdown)
    if result.next_offset is not None:
        typer.echo(
            f"Truncated: the next page starts at offset {result.next_offset} "
            f"of {result.char_count}."
        )


def main() -> None:
    """Console-script entry point."""
    app()
