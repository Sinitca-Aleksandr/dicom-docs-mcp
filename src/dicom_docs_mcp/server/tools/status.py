"""The ``get_status`` read tool (plan §5.11; iteration It14).

The tool reports the active index, the background job, the storage paths and the update state as
the §5.11 :class:`~dicom_docs_mcp.models.StatusResult` built by
:func:`~dicom_docs_mcp.server.status.build_status` — the same builder the CLI ``status`` command
uses. It never touches the embedding provider and never raises when the index is missing: it
reports ``status="missing"`` (or ``"building"`` / ``"error"``) instead, so a client can poll it
while a build runs.
"""

from __future__ import annotations

from fastmcp import FastMCP
from mcp.types import CallToolResult, TextContent

from dicom_docs_mcp.models import StatusResult
from dicom_docs_mcp.server import formatting
from dicom_docs_mcp.server.context import ServerContext
from dicom_docs_mcp.server.status import build_status
from dicom_docs_mcp.server.tools import read_annotations

__all__ = ["register"]


def register(mcp: FastMCP, ctx: ServerContext) -> None:
    """Register ``get_status`` on ``mcp`` against ``ctx``."""

    @mcp.tool(
        title="Get server status",
        annotations=read_annotations("Get server status"),
        output_schema=StatusResult.model_json_schema(),
    )
    def get_status() -> CallToolResult:
        """Report the active index, the background job, the storage paths and the update state."""
        result = build_status(ctx)
        return CallToolResult(
            content=[TextContent(type="text", text=formatting.render_status(result))],
            structured_content=result.model_dump(mode="json"),
        )
