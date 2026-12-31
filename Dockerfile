# --- builder -----------------------------------------------------------------------------
# Same reference in both stages: the venv's interpreter must exist at the same path at runtime.
FROM python:3.12-slim-trixie@sha256:df5f432ededef71dda688441d1e57f631b2427541ac6cce5cf65da41745d3f76 AS builder

ENV UV_PYTHON_DOWNLOADS=0 \
    UV_LINK_MODE=copy

# hatch-vcs derives the version from git; the context keeps .git (see .dockerignore)
RUN apt-get update && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.14.0@sha256:63f073253f2826c7776cfd6072c08003422c4ada0ed87c7edc734ad2358f2c7f /uv /uvx /bin/

WORKDIR /app

# 1) dependencies only: layer stays cached while uv.lock is unchanged
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-install-project

# 2) the project, installed as a regular wheel
COPY . .
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-editable

# --- runtime -----------------------------------------------------------------------------
FROM python:3.12-slim-trixie@sha256:df5f432ededef71dda688441d1e57f631b2427541ac6cce5cf65da41745d3f76

ENV PYTHONUNBUFFERED=1 \
    PYTHONUTF8=1 \
    DICOM_DOCS_MCP_CONFIG=/app/dicom-docs-mcp.toml \
    PATH="/app/.venv/bin:$PATH"

# onnxruntime links libgomp; ca-certificates ships with the base image
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=builder /app/.venv /app/.venv
COPY docker/dicom-docs-mcp.toml /app/dicom-docs-mcp.toml

LABEL org.opencontainers.image.title="dicom-docs-mcp" \
      org.opencontainers.image.description="MCP server that gives AI agents offline access to the DICOM Standard" \
      org.opencontainers.image.source="https://github.com/Sinitca-Aleksandr/dicom-docs-mcp" \
      org.opencontainers.image.url="https://github.com/Sinitca-Aleksandr/dicom-docs-mcp#readme" \
      org.opencontainers.image.licenses="AGPL-3.0-or-later"

# build-time self-check: FTS5, native libraries, CLI
RUN python -c "import sqlite3; sqlite3.connect(':memory:').execute('CREATE VIRTUAL TABLE t USING fts5(x)')" \
    && python -c "import onnxruntime, lxml.etree, fastembed, fastmcp, dicom_docs_mcp; print(dicom_docs_mcp.__version__)" \
    && dicom-docs-mcp --help > /dev/null

RUN groupadd --gid 1000 dicom \
    && useradd --uid 1000 --gid dicom --create-home --shell /usr/sbin/nologin dicom \
    && mkdir -p /data \
    && chown dicom:dicom /data

USER dicom
WORKDIR /data
EXPOSE 8765
ENTRYPOINT ["dicom-docs-mcp"]
CMD ["serve"]