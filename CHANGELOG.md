# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0rc1] - 2026-12-26

First public pre-release, cut from CI. Iterations It0–It21; It19–It21 built the release pipeline
(plan `1798281478812-pypi-prerelease-release.md`) and changed no product behaviour except the fix
below.

### Added (It0–It5)
- Project skeleton, tooling, conventions (ruff, pyright, pytest, uv)
- Source census tool and structure notes (`docs/source-structure-notes.md`)
- DICOM tag, UID and PartId parsing (`domain`)
- Layered TOML and environment configuration (`config`)
- Streaming section reader and table normalization (`docbook`)
- DocBook to Markdown renderer (`docbook`)
- Part extractor for sections, tables and registry (`docbook`)
- Extractor for usages, IODs, UIDs and codes (`docbook`)

### Added (It6–It10)
- Structure-aware chunker and embedding contract (`index`)
- fastembed and OpenAI-compatible embedding providers (`embedding`)
- Schema DDL, build writer, read-only reader, FTS5 and vector matrix (`index`)
- Edition discovery, resumable verified downloader and edition check (`source`)

### Added (It11–It17)
- Build pipeline, index manager and job runner with resume and swap (`index`)
- Modality scopes, hybrid search, lookups and result models (`index`)
- CLI commands: init, update, status, check-update, search, lookup-tag, lookup-uid, read-section (`cli`)
- MCP server: lookup, search, read and status tools (`server`)
- Index lifecycle, update tool and HTTP transport (`server`)
- Complete IOD to modality mapping (`search`)
- Real-data acceptance run script with metrics and deep-link checks (`tools`)
- Query set, unit tests and generated acceptance report (`docs/acceptance.md`)

### Added (It18)
- README.md with quickstart, MCP client configuration, configuration reference, data locations, update workflow and troubleshooting
- LICENSE (AGPL-3.0-or-later for the code; DICOM Standard content is © NEMA and is not redistributed)
- CHANGELOG.md (this file)
- .github/workflows/ci.yml (GitHub Actions: uv sync, ruff, pyright, pytest)

### Changed
- Relicensed the code from MIT to GNU Affero General Public License v3.0 or later (AGPL-3.0-or-later)
- Declared pydantic and pydantic_core as direct dependencies (It12)

### Fixed (It19)
- CI on ubuntu-latest is green again: the renderer test fixtures now stay within the 2048-element
  nesting depth that the libxml2 of the Linux lxml wheel parses even with `XML_PARSE_HUGE` (a
  Windows-only test assumption; no product code changed)
- The CI workflow pins every action to a commit SHA, also runs on pushes to `init-repo`, is
  callable from the release workflow, installs the uv-managed Python with `uv sync --locked`, and
  builds and smoke-tests the wheel
- Failed test ids are published as one GitHub workflow annotation, so a red run is readable
  without a GitHub login

### Added (It20)
- PyPI packaging metadata: authors, keywords, classifiers and project URLs (PEP 639: license
  expression plus `license-files`, no license classifiers)
- One version source: `dicom_docs_mcp.__version__` through the hatch version hook; pyproject
  declares `dynamic = ["version"]`
- `tests/unit/test_packaging.py`: normalized PEP 440 version, tag-glob coverage of the version,
  metadata, project URLs and license-agreement tests

### Added (It21)
- `.github/workflows/release.yml`: pushing a `v*` tag runs CI, builds with tag/version and data
  guards, publishes to PyPI through trusted publishing and creates the GitHub pre-release
- `## Releases` maintainer instructions in README.md and AGENTS.md

### Changed (It20/It21)
- `pyproject.toml` metadata reworked for PyPI; the static `version` field is gone, so `uv lock`
  runs after every bump
- README.md: pre-release pinning guidance for MCP clients; absolute LICENSE link so PyPI renders it
- AGENTS.md: `uv build` in Commands and a short release rule

### Verification
- 2517 tests pass (2 skipped: network tests, marked `network`)
- ruff: all checks passed
- pyright: 0 errors, 0 warnings, 0 informations
- `uv build` yields `dicom_docs_mcp-0.1.0rc1-py3-none-any.whl` and
  `dicom_docs_mcp-0.1.0rc1.tar.gz`; the wheel carries `dicom_docs_mcp/resources/iod_modalities.yaml`
  and neither archive contains downloaded standard data