# AGENTS.md - dicom-docs-mcp

MCP server that gives AI agents offline access to the DICOM Standard: it downloads the
official DocBook XML, extracts sections, tables, the data element registry, IODs, UIDs and
codes, indexes them in SQLite (FTS5) plus a local vector matrix, and serves hybrid search,
tag and UID lookup over MCP. Python 3.12, uv, src layout, package `dicom_docs_mcp`,
distribution and CLI `dicom-docs-mcp`, FastMCP (the locked version is in `uv.lock`).

Plan (contracts, iterations, protocol): `.kilo/plans/1798061266275-dicom-docs-mcp-server.md`.
Read the plan sections named in your brief before writing code.

## Commands

- `uv sync` - create `.venv` and install the locked dependencies.
- `uv build` - build the sdist and wheel into `dist/` (git-ignored).
- `uv run pytest -q` - tests.
- `uv run ruff check .` - lint.
- `uv run pyright` - type check (standard mode).
- `uv run dicom-docs-mcp --help` - CLI entry point.
- `uv run python tools/census.py` - source census (network; regenerates `docs/source-structure-notes.md`, git-ignored).
- `docker build -t dicom-docs-mcp:local --build-arg DICOM_DOCS_MCP_VERSION=<version> .` - build the image (installs `dicom-docs-mcp` from PyPI; the version has no default).

## Environment facts (verified in It0; regenerate the details with `tools/census.py`)

- SQLite FTS5 is a **hard requirement**: `uv run python` has it (SQLite 3.49.1,
  `ENABLE_FTS5`). Never depend on `sqlite3.enable_load_extension` (not in every interpreter).
- Windows shell is PowerShell 5.1: no `&&`; `curl.exe` is curl (`curl` is Invoke-WebRequest).
- The user profile path contains non-ASCII characters: keep caches inside the project
  (`.cache/`), pass `cache_dir` explicitly to fastembed, open text files as UTF-8.

## Coding conventions (plan section 7.4)

- Python 3.12, full type hints, `from __future__ import annotations`, one- to three-line
  docstrings on public modules, classes and functions.
- Package layout per plan section 4. `domain` performs no I/O. Functions are pure where
  possible; no module-level mutable state.
- Typed exceptions with actionable messages (`TagParseError`, `ConfigError`,
  `IndexNotReadyError`, `IndexCorruptError`, `FilterError`, `EmbeddingError`, `JobBusyError`);
  exceptions are never swallowed; only the extractor turns errors into warnings.
- Text files are opened with `encoding="utf-8"`; XML only through the hardened parser of
  plan section 5.7.
- Logging through `logging` (`dicom_docs_mcp.<module>` loggers); no `print` in library or
  server code.
- Thread safety: shared state is immutable or locked; SQLite connections never cross threads;
  files and memory maps are closed before replace or delete (Windows).
- Tests: pytest with `asyncio_mode = auto`; `tmp_path` for files, `respx` for HTTP, the fake
  provider for embeddings; no network unless the test is marked `network` and
  `DICOM_DOCS_TEST_NETWORK=1` is set; no sleeps.
- Tooling: ruff (E, F, W, I, B, UP; line length 100) and pyright in standard mode.
- Git: Conventional Commits, one commit per iteration, no data files.

## Data rule

- Never commit or copy DICOM Standard text ((c) NEMA) into the repository: no XML, no table
  rows, no excerpts. Counts, element names, captions and xml:ids are fine; the census summary
  stays in `.cache/census/summary.json`.
- Downloads go only into `.cache/` (models, index, census) or `dicom_standart/` (source XML).
  Both are git-ignored; nothing under them is ever staged.
- The Docker build context is filtered by `.dockerignore`: `.cache/`, `dicom_standart/` and
  `dicom-docs-mcp.toml` never enter an image.

## Releases

- The version is derived from the pushed git tag at build time (`hatch-vcs`); there is no
  version constant to bump.
- Release by pushing an annotated `v<version>` tag; the release workflow gates, builds,
  publishes and releases (details: README "Releases", plan `1798281478812`).
- A version number is never reused; a tag may move only before anything of that version
  reached PyPI.
- The release workflow calls the Docker workflow after publishing to PyPI; it publishes
  `amsinitca/dicom-docs-mcp` to Docker Hub from the same tags (environment `docker-hub`).

## Iteration protocol and report

- Write the tests first, implement, run the three checks, finish with `git add -A`; never
  commit yourself.
- Final message of every role, at most 40 lines, in this format:

```
RESULT: OK | PARTIAL | BLOCKED
Changed files: <paths>
Done: <bullets>
Verification: <command -> one-line result>
Deviations from the brief: <bullets or none>
Open issues: <bullets or none>
```
