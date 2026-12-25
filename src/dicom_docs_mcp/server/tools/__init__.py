"""The MCP read tools of plan §5.11 (iteration It14), one module per tool family.

Each module exposes ``register(mcp, ctx)`` which defines its tool functions as closures over the
:class:`~dicom_docs_mcp.server.context.ServerContext` and registers them on the
:class:`~fastmcp.FastMCP` server with the §5.11 read annotations (``readOnlyHint``,
``idempotentHint``, ``openWorldHint``), an explicit ``destructiveHint=False`` (the MCP spec
defaults a missing hint to destructive) and a title.
"""

from __future__ import annotations

from mcp.types import ToolAnnotations

__all__ = ["read_annotations"]


def read_annotations(title: str) -> ToolAnnotations:
    """Return the §5.11 read-tool annotations: read-only, non-destructive, idempotent, closed."""
    return ToolAnnotations(
        title=title,
        read_only_hint=True,
        destructive_hint=False,
        idempotent_hint=True,
        open_world_hint=False,
    )
