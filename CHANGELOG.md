# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-12-26

Initial release. Iterations It0–It18 complete.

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

### Verification
- 2469 tests pass (2 skipped: network tests, marked `network`)
- ruff: all checks passed
- pyright: 0 errors, 0 warnings, 0 informations