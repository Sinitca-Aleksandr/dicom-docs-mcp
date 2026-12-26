"""dicom-docs-mcp: MCP server giving AI agents offline access to the DICOM Standard."""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version

__all__ = ["__version__"]

try:
    __version__ = version("dicom-docs-mcp")
except PackageNotFoundError:
    __version__ = "0.0.0+unknown"
