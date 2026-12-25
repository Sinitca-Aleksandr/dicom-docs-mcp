"""The ``list_catalog`` read tool (plan §5.11; iteration It14).

The tool lists one catalog of the index (parts, modalities, IODs, modules, macros, context groups
or UID types), fills ``edition`` / ``update_available`` and returns the §5.11 model as
``structuredContent`` with a Markdown rendering.
"""

from __future__ import annotations

from typing import Annotated

from fastmcp import FastMCP
from mcp.types import CallToolResult, TextContent
from pydantic import Field

from dicom_docs_mcp.index import lookups
from dicom_docs_mcp.models import CatalogKind, CatalogListing
from dicom_docs_mcp.server import formatting
from dicom_docs_mcp.server.context import ServerContext
from dicom_docs_mcp.server.tools import read_annotations


def register(mcp: FastMCP, ctx: ServerContext) -> None:
    """Register ``list_catalog`` on ``mcp`` against ``ctx``."""

    @mcp.tool(
        title="List a DICOM catalog",
        annotations=read_annotations("List a DICOM catalog"),
        output_schema=CatalogListing.model_json_schema(),
    )
    def list_catalog(
        kind: Annotated[
            CatalogKind,
            Field(
                description=(
                    "The catalog to list: parts, modalities, iods, modules, macros, "
                    "context_groups or uid_types."
                )
            ),
        ],
        query: Annotated[
            str | None,
            Field(description="Case-insensitive substring of the id, name, title or label."),
        ] = None,
        modality: Annotated[
            str | None,
            Field(description='Modality code filter; applies to kind="iods" only.'),
        ] = None,
        limit: Annotated[
            int, Field(ge=1, le=1000, description="Largest number of items returned (1..1000).")
        ] = 200,
        offset: Annotated[int, Field(ge=0, description="Offset of the page to return.")] = 0,
    ) -> CallToolResult:
        """List the parts, modalities, IODs, modules, macros, context groups or UID types."""
        handle = ctx.acquire()
        key = handle.key
        try:
            result = lookups.list_catalog(
                handle.reader,
                kind,
                query=query,
                modality=modality,
                limit=limit,
                offset=offset,
            )
        finally:
            handle.close()
        result = ctx.fill(result, key)
        return CallToolResult(
            content=[TextContent(type="text", text=formatting.render_catalog(result))],
            structured_content=result.model_dump(mode="json"),
        )
