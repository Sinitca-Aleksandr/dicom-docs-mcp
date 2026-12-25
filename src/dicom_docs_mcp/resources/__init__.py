"""Packaged resources of dicom-docs-mcp (plan §5.9; iteration It12).

The package ships :file:`iod_modalities.yaml`, the curated IOD → modality mapping read by
:func:`dicom_docs_mcp.index.scopes.load_iod_modalities` through :mod:`importlib.resources`.
The module exists so the directory is a regular package and the file travels with the wheel.
"""

from __future__ import annotations
