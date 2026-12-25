"""The ``read_section`` read tool (plan §5.11; iteration It14).

The tool reads one section with its parent, children and tables, pages the prose with ``offset`` /
``max_chars`` (§5.11: at most 40000 characters per call), fills ``edition`` / ``update_available``
and returns the §5.11 model as ``structuredContent`` with a Markdown rendering.
"""

from __future__ import annotations

from typing import Annotated

from fastmcp import FastMCP
from mcp.types import CallToolResult, TextContent
from pydantic import Field

from dicom_docs_mcp.index import lookups
from dicom_docs_mcp.models import SectionRead
from dicom_docs_mcp.server import formatting
from dicom_docs_mcp.server.context import ServerContext, canonical_part
from dicom_docs_mcp.server.tools import read_annotations


def register(mcp: FastMCP, ctx: ServerContext) -> None:
    """Register ``read_section`` on ``mcp`` against ``ctx``."""

    @mcp.tool(
        title="Read a DICOM Standard section",
        annotations=read_annotations("Read a DICOM Standard section"),
        output_schema=SectionRead.model_json_schema(),
    )
    def read_section(
        part: Annotated[
            str, Field(description='Part in any §5.1 notation, e.g. "PS3.03", "3" or "PS3-3".')
        ],
        section: Annotated[
            str,
            Field(
                description=(
                    "A section label, a section xml:id, or the xml:id of a table, figure or "
                    "paragraph (its enclosing section is read)."
                )
            ),
        ],
        include_subsections: Annotated[
            bool, Field(description="Append the prose of every descendant section.")
        ] = False,
        include_tables: Annotated[
            bool, Field(description="Include the tables of the section as Markdown.")
        ] = True,
        offset: Annotated[
            int, Field(ge=0, description="Character offset of the page to read.")
        ] = 0,
        max_chars: Annotated[
            int, Field(ge=1, le=40000, description="Characters per page (1..40000).")
        ] = 12000,
    ) -> CallToolResult:
        """Read one section with its parent, children and tables, paging long prose."""
        handle = ctx.acquire()
        key = handle.key
        try:
            result = lookups.read_section(
                handle.reader,
                canonical_part(part),
                section,
                include_subsections=include_subsections,
                include_tables=include_tables,
                offset=offset,
                max_chars=max_chars,
                html_base_url=ctx.config.settings.source.html_base_url,
            )
        finally:
            handle.close()
        result = ctx.fill(result, key)
        return CallToolResult(
            content=[TextContent(type="text", text=formatting.render_section(result))],
            structured_content=result.model_dump(mode="json"),
        )
