# dicom-docs-mcp

[![Listed on mcpservers.org](https://mcpservers.org/badge.svg)](https://mcpservers.org/servers/sinitca-aleksandr/dicom-docs-mcp)
![PyPI License](https://img.shields.io/pypi/l/dicom-docs-mcp)
[![GitHub Release](https://img.shields.io/github/v/release/Sinitca-Aleksandr/dicom-docs-mcp)](https://github.com/Sinitca-Aleksandr/dicom-docs-mcp/releases)
[![PyPI Downloads](https://img.shields.io/pypi/dm/dicom-docs-mcp)](https://pypi.org/project/dicom-docs-mcp/)
[![Docker Pulls](https://img.shields.io/docker/pulls/amsinitca/dicom-docs-mcp)](https://hub.docker.com/r/amsinitca/dicom-docs-mcp)

MCP server that gives AI agents offline access to the DICOM Standard. It downloads the official DocBook XML from NEMA, extracts sections, tables, the data element registry, IODs, UIDs and codes, indexes them in SQLite (FTS5) plus a local vector matrix, and serves hybrid search, tag and UID lookup over MCP.

## Quickstart

```bash
# 1. Create the virtual environment and install the locked dependencies
uv sync

# 2. Download the source edition and build the index
uv run dicom-docs-mcp init

# 3. Check that the index is ready
uv run dicom-docs-mcp status
```

The first launch takes up to 15 minutes: it downloads the DocBook XML, embeds every chunk with a
local fastembed model, and writes the SQLite index. Subsequent launches are fast.

Or run it as a container without installing anything: see [Docker](#docker).

## MCP client configuration

Register the server in your MCP client (e.g. Claude Desktop, Cursor, Continue).

To pin an exact version, use `uvx --from dicom-docs-mcp==<version> dicom-docs-mcp serve`.

### Generic JSON (uvx)

```json
{
  "mcpServers": {
    "dicom-docs-mcp": {
      "command": "uvx",
      "args": ["--from", "dicom-docs-mcp", "dicom-docs-mcp", "serve"]
    }
  }
}
```

### Development variant (uv run)

```json
{
  "mcpServers": {
    "dicom-docs-mcp": {
      "command": "uv",
      "args": ["run", "--directory", "I:\\git\\dicom-docs-mcp", "dicom-docs-mcp", "serve"]
    }
  }
}
```

Replace `I:\git\dicom-docs-mcp` with the path to your local clone.

### Agent-specific setup

**Claude Desktop** — edit `claude_desktop_config.json` (Windows: `%APPDATA%\Claude\`, macOS: `~/Library/Application Support/Claude/`). Add the server under `mcpServers` using the Generic JSON snippet above.

**Claude Code** — register via the CLI:

```bash
claude mcp add dicom-docs -- uvx --from dicom-docs-mcp dicom-docs-mcp serve
```

Or create `.mcp.json` in the project root with the same `mcpServers` structure.

**Kilo (KiloCode)** — add the server in Kilo's MCP settings (project or global config). The format mirrors the generic `mcpServers` JSON with `command` and `args`.

**Codex, OpenCode, and other MCP-compatible agents** — the server communicates over stdio. Set the command to `uvx --from dicom-docs-mcp dicom-docs-mcp serve` (or the `uv run` variant for development). Consult your agent's documentation for the exact config file path and schema.

## Docker

The image `amsinitca/dicom-docs-mcp` is published to Docker Hub from every release tag and from every push to `main`. Tags: `X.Y.Z`, `X.Y` and `latest` (stable releases; `X.Y` and `latest` move only for the newest stable release), `X.Y.Z(rc|a|b)N` (pre-releases), `edge` (the latest stable release, rebuilt on every push to `main`). Images are built for `linux/amd64` and `linux/arm64`; pin an explicit `X.Y.Z` tag for reproducible deployments. The container always runs a package published to PyPI — the image build never compiles the source tree.

All data lives in the `/data` volume: the downloaded standard (`/data/dicom_standart`) and the index (`/data/.cache`). Create the volume once and reuse it. The container runs as uid/gid 1000:

```bash
docker volume create dicom-docs-mcp
docker run --rm -v dicom-docs-mcp:/data amsinitca/dicom-docs-mcp:latest init
docker run --rm -v dicom-docs-mcp:/data amsinitca/dicom-docs-mcp:latest status
```

`init` usually takes up to 15 minutes: it downloads the sources and the ~0.5 GB embedding model into the volume. Subsequent runs are fast.

### stdio (MCP clients)

`serve` is the default command and speaks MCP over stdio. Do not use `-t` (a TTY corrupts the protocol stream); `-i` keeps stdin open:

```json
{
  "mcpServers": {
    "dicom-docs-mcp": {
      "command": "docker",
      "args": ["run", "--rm", "-i", "-v", "dicom-docs-mcp:/data", "amsinitca/dicom-docs-mcp:latest", "serve"]
    }
  }
}
```

Without a prior `init`, `serve` builds the index in the background and the tools answer "not ready"; a client that disconnects mid-build restarts the build from scratch next time, so run `init` first.

### HTTP

```bash
docker run -d --name dicom-docs-mcp -p 127.0.0.1:8765:8765 -v dicom-docs-mcp:/data amsinitca/dicom-docs-mcp:latest serve --transport http
```

`GET http://127.0.0.1:8765/health` answers without authentication; pass `-e DICOM_DOCS_SERVER__AUTH_TOKEN=...` to require a bearer token on the MCP endpoint. The image has no built-in `HEALTHCHECK` because the default command is stdio.

For a longer-running deployment, [`compose.yaml`](compose.yaml) is a ready-to-use example: it runs the image over HTTP on the `dicom-docs-mcp` volume with the same health check. Initialize the volume once, then start the service:

```bash
docker compose run --rm dicom-docs-mcp init
docker compose up -d
```

### Configuration

The image ships `/app/dicom-docs-mcp.toml` (all data paths under `/data`, `host = "0.0.0.0"`). Override single keys with `-e DICOM_DOCS_<SECTION>__<KEY>=...`, or mount your own file and point `DICOM_DOCS_MCP_CONFIG` (or `--config`) at it — use absolute `/data/...` paths in it.

### Updating the index

```bash
docker run --rm -v dicom-docs-mcp:/data amsinitca/dicom-docs-mcp:latest update
```

Or the `update_documentation` MCP tool from inside a running server.

Run at most one build per volume at a time: the build locks are per-process.

### Building locally

Pin the version to package with `--build-arg` (default: the version baked into the Dockerfile):

```bash
docker build -t dicom-docs-mcp:local --build-arg DICOM_DOCS_MCP_VERSION=<version> .
```

The package is installed from PyPI, not rebuilt from the source tree; `.dockerignore` keeps the
downloaded data and the local config out of the build context.

## Configuration

The server reads its settings from a TOML file. The lookup order is:

1. `--config` CLI option
2. `$DICOM_DOCS_MCP_CONFIG` environment variable
3. `./dicom-docs-mcp.toml` in the working directory
4. Per-user config (`%APPDATA%/dicom-docs-mcp/config.toml` on Windows, `$XDG_CONFIG_HOME/dicom-docs-mcp/config.toml` or `~/.config/dicom-docs-mcp/config.toml` elsewhere)

Copy `dicom-docs-mcp.example.toml` to `dicom-docs-mcp.toml` and edit it. Key settings:

- `[source]`: base URLs for the DocBook XML and HTML, download directory, timeout, retries, concurrency
- `[storage]`: cache directory, number of index versions to keep
- `[embedding]`: provider (`local` or `openai_compatible`), model name, API key, batch sizes
- `[index]`: chunk size, overlap, part selection, whether to index withdrawn parts
- `[search]`: default and max result limits, RRF constant, max chunks per section
- `[update]`: whether to check for a new edition on start, check interval in hours
- `[server]`: transport (`stdio` or `http`), host, port, path, optional bearer token

Every setting can be overridden by an environment variable named `DICOM_DOCS_<SECTION>__<KEY>`
(e.g. `DICOM_DOCS_EMBEDDING__PROVIDER=openai_compatible`).

See the plan (§5.10) for the full configuration reference.

## Data locations

- `dicom_standart/` — downloaded source XML (git-ignored)
- `.cache/` — index, state file, logs, embedding model cache (git-ignored)

Both directories are created automatically on first run. Nothing under them is ever staged.

Inside the Docker image everything lives under `/data` (`/data/dicom_standart`, `/data/.cache`); see [Docker](#docker).

## Update workflow

The index becomes stale when NEMA publishes a new edition. Update it with:

```bash
# Check the remote edition and rebuild if it changed
uv run dicom-docs-mcp update

# Or check only (no rebuild)
uv run dicom-docs-mcp check-update
```

The `update_documentation` MCP tool does the same check from inside the server; it rebuilds the
index in the background when a new edition is available.

## Releases

Maintainers cut releases from CI on the working branch `init-repo`:

1. Commit the change to release. The version is derived from the git tag at build time (`hatch-vcs`) — there is no version constant to bump.
2. Tag the commit to release: `git tag -a v<version> -m "<version>"`, then `git push origin v<version>`.
3. The release workflow runs CI, builds, checks that the tag equals the package version, guards the archives against downloaded standard data, smoke-tests them, publishes to PyPI through trusted publishing, and creates the GitHub release (a pre-release when the version has an `rc`/`a`/`b` suffix).
4. A version number is never reused: on any upload problem, fix forward with a new number.

The Docker workflow publishes the image `amsinitca/dicom-docs-mcp` to Docker Hub from the same tags, plus `edge` from every push to `main` (through the `docker-hub` environment); see [Docker](#docker). It waits up to 20 minutes for the release to reach PyPI; if that wait times out, re-run the failed workflow from the Actions tab once the release is out. The floating `X.Y` and `latest` tags never move backwards. A manual `Run workflow` with an explicit version rebuilds `edge` without a tag.

## Troubleshooting

### First launch is slow (up to 15 minutes)

The first run downloads the full DocBook source and embeds every chunk with the local model. This is a one-time cost; subsequent launches are fast. Run `init` (it blocks until the build finishes). For a non-blocking build, start the server with `serve` and call `update_documentation`; the server process keeps the build alive and `status` reports progress.

### Proxies or firewalls block the download

Set `source.base_url` and `source.html_base_url` to a mirror, or configure your proxy in the environment (`HTTP_PROXY`, `HTTPS_PROXY`). The downloader retries 429 and 5xx errors with backoff.

### API key for remote embeddings

When `embedding.provider = "openai_compatible"`, set the key in the environment:

```bash
# Windows PowerShell
$env:DICOM_DOCS_EMBEDDING__OPENAI_COMPATIBLE__API_KEY = "sk-..."

# Or in dicom-docs-mcp.toml (less secure)
[embedding.openai_compatible]
api_key = "sk-..."
```

The key is never logged or echoed in error messages.

### Non-ASCII paths

On Windows, the user profile path may contain non-ASCII characters. Keep all caches inside the project (`.cache/`) and pass `cache_dir` explicitly to fastembed. The example configuration already does this. Open text files as UTF-8 (the server does this automatically).

### SQLite FTS5 not available

The index requires SQLite with FTS5 enabled. The `uv run python` interpreter bundled with this project has it (SQLite 3.49.1, `ENABLE_FTS5`). If you run the server with a different Python, check with `python -c "import sqlite3; print(sqlite3.sqlite_version)"` and confirm FTS5 is compiled in.

## License

The code is licensed under the GNU Affero General Public License v3.0 or later (AGPL-3.0-or-later); see [LICENSE](https://github.com/Sinitca-Aleksandr/dicom-docs-mcp/blob/main/LICENSE). If you run a modified version of this server over a network, section 13 of the license requires you to offer its Corresponding Source to the users interacting with it remotely.

The DICOM Standard is © NEMA and is not redistributed by this project; the server downloads it on demand from NEMA's official site and indexes it locally.
