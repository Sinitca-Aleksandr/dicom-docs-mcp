"""The ``lookup_tag`` and ``lookup_uid`` read tools (plan §5.11; iteration It14).

Both tools acquire an index lease through the context, delegate to the It12 lookups, fill the
``edition`` / ``update_available`` fields and return the §5.11 Pydantic model as
``structuredContent`` with a Markdown rendering (:mod:`dicom_docs_mcp.server.formatting`).
"""

from __future__ import annotations

from typing import Annotated

from fastmcp import FastMCP
from fastmcp.exceptions import ToolError
from mcp.types import CallToolResult, TextContent
from pydantic import Field

from dicom_docs_mcp.index import lookups
from dicom_docs_mcp.models import TagLookupResults, UidLookupResults
from dicom_docs_mcp.server import formatting
from dicom_docs_mcp.server.context import ServerContext, canonical_part
from dicom_docs_mcp.server.tools import read_annotations


def register(mcp: FastMCP, ctx: ServerContext) -> None:
    """Register ``lookup_tag`` and ``lookup_uid`` on ``mcp`` against ``ctx``."""

    @mcp.tool(
        title="Look up DICOM data elements",
        annotations=read_annotations("Look up DICOM data elements"),
        output_schema=TagLookupResults.model_json_schema(),
    )
    def lookup_tag(
        tags: Annotated[
            str | int | list[str | int],
            Field(
                description=(
                    'One to fifty tags or keywords, e.g. "(0010,0010)", "00100010" or '
                    '"PatientName"; a single value is accepted as a one-item list.'
                )
            ),
        ],
        part: Annotated[
            str | None,
            Field(
                description='Canonical part id filter in any §5.1 notation, e.g. "PS3.03" or "3".'
            ),
        ] = None,
        modality: Annotated[
            str | None, Field(description='Modality code filter, e.g. "CT".')
        ] = None,
        iod: Annotated[
            str | None, Field(description="IOD name filter, exact or a unique substring.")
        ] = None,
        include_generic: Annotated[
            bool, Field(description="Keep generic chunks (no modality/IOD binding) in the result.")
        ] = True,
        max_usages: Annotated[
            int, Field(ge=1, le=100, description="Largest number of usages returned (1..100).")
        ] = 40,
    ) -> CallToolResult:
        """Look up data elements by tag or keyword: registry, usages, definitions, mentions."""
        handle = ctx.acquire()
        key = handle.key
        try:
            result = lookups.lookup_tags(
                handle.reader,
                tags,
                part=canonical_part(part) if part else None,
                modality=modality,
                iod=iod,
                include_generic=include_generic,
                max_usages=max_usages,
                html_base_url=ctx.config.settings.source.html_base_url,
            )
        finally:
            handle.close()
        result = ctx.fill(result, key)
        return CallToolResult(
            content=[TextContent(type="text", text=formatting.render_tags(result))],
            structured_content=result.model_dump(mode="json"),
        )

    @mcp.tool(
        title="Look up DICOM UIDs",
        annotations=read_annotations("Look up DICOM UIDs"),
        output_schema=UidLookupResults.model_json_schema(),
    )
    def lookup_uid(
        uid: Annotated[
            str | None, Field(description='A UID value, e.g. "1.2.840.10008.1.1".')
        ] = None,
        name: Annotated[
            str | None, Field(description='A UID name to search full-text, e.g. "Verification".')
        ] = None,
        prefix: Annotated[
            bool, Field(description="Match UID values that start with ``uid`` instead of exactly.")
        ] = False,
        limit: Annotated[
            int, Field(ge=1, le=100, description="Largest number of matches returned (1..100).")
        ] = 20,
    ) -> CallToolResult:
        """Look up UIDs by value, name or prefix: definition sections and SOP class context."""
        if uid is None and name is None:
            raise ToolError("lookup_uid needs a uid or a name")
        handle = ctx.acquire()
        key = handle.key
        try:
            result = lookups.lookup_uids(
                handle.reader,
                uid=uid,
                name=name,
                prefix=prefix,
                limit=limit,
                html_base_url=ctx.config.settings.source.html_base_url,
            )
        finally:
            handle.close()
        result = ctx.fill(result, key)
        return CallToolResult(
            content=[TextContent(type="text", text=formatting.render_uids(result))],
            structured_content=result.model_dump(mode="json"),
        )
