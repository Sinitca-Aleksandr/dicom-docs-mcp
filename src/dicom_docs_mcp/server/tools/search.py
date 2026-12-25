"""The ``search_docs`` read tool (plan §5.11; iteration It14).

The tool resolves the §5.9 filters, runs the It12 hybrid search, optionally narrows the hits by
chunk kind, fills ``edition`` / ``update_available`` and returns the §5.11 model as
``structuredContent`` with a Markdown rendering.
"""

from __future__ import annotations

from typing import Annotated

from fastmcp import FastMCP
from mcp.types import CallToolResult, TextContent
from pydantic import Field

from dicom_docs_mcp.index.search import hybrid_search, resolve_filters
from dicom_docs_mcp.models import SearchResult
from dicom_docs_mcp.server import formatting
from dicom_docs_mcp.server.context import ServerContext, canonical_part
from dicom_docs_mcp.server.tools import read_annotations


def register(mcp: FastMCP, ctx: ServerContext) -> None:
    """Register ``search_docs`` on ``mcp`` against ``ctx``."""

    @mcp.tool(
        title="Search the DICOM Standard",
        annotations=read_annotations("Search the DICOM Standard"),
        output_schema=SearchResult.model_json_schema(),
    )
    def search_docs(
        query: Annotated[
            str,
            Field(
                min_length=1,
                max_length=2000,
                description=(
                    "Natural-language question in English or Russian (1..2000 characters); a tag "
                    'such as "(0010,0010)" matches exactly.'
                ),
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
            bool, Field(description="Keep generic chunks (no modality/IOD binding) as candidates.")
        ] = True,
        kinds: Annotated[
            list[str] | None,
            Field(
                description=(
                    'Keep only hits whose chunk kind is one of these (e.g. "narrative", '
                    '"attribute_row"); null keeps every kind.'
                )
            ),
        ] = None,
        limit: Annotated[
            int, Field(ge=1, le=25, description="Largest number of hits returned (1..25).")
        ] = ctx.config.settings.search.limit_default,
    ) -> CallToolResult:
        """Search the documentation with hybrid retrieval: fused hits, codes and a tag match."""
        handle = ctx.acquire()
        try:
            settings = ctx.config.settings
            candidates = resolve_filters(
                handle.reader,
                canonical_part(part) if part else None,
                modality,
                iod,
                include_generic,
            )
            result = hybrid_search(
                handle.reader,
                handle.matrix,
                ctx.provider,
                query,
                candidates,
                limit,
                html_base_url=settings.source.html_base_url,
                rrf_k=settings.search.rrf_k,
                max_per_section=settings.search.max_per_section,
            )
        finally:
            handle.close()
        if kinds:
            allowed = set(kinds)
            result.hits = [hit for hit in result.hits if hit.kind in allowed]
            for rank, hit in enumerate(result.hits, start=1):
                hit.rank = rank
        result = ctx.fill(result, handle.key)
        return CallToolResult(
            content=[TextContent(type="text", text=formatting.render_search(result))],
            structured_content=result.model_dump(mode="json"),
        )
