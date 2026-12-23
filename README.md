# dicom-docs-mcp

MCP server that gives AI agents offline access to the DICOM Standard: lookup of data
elements by tag or keyword and of UIDs, plus hybrid search (BM25 and local embeddings,
English and Russian) over all 20 parts, with part, modality and IOD filters.

**Status:** early development. This repository currently holds the project skeleton
(iteration It0); quickstart, configuration reference and CI documentation follow later.

## Development

```console
uv sync
uv run pytest -q
uv run ruff check .
uv run pyright
```

- `AGENTS.md` - conventions for contributors and coding agents.
- `docs/source-structure-notes.md` - structure of the DocBook source of the standard.
- `dicom-docs-mcp.example.toml` - configuration template.

The DICOM Standard is (c) NEMA and is not redistributed with this project. Its XML source
is downloaded on first use into the git-ignored `dicom_standart/` directory.
