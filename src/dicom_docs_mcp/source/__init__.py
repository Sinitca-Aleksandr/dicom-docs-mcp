"""Source layer of ``dicom-docs-mcp`` (plan §4, It10).

Part discovery (:mod:`dicom_docs_mcp.source.discovery`), the resumable downloader
(:mod:`dicom_docs_mcp.source.downloader`) and the edition check
(:mod:`dicom_docs_mcp.source.check`). The package performs no I/O at import time.
"""

from __future__ import annotations

from dicom_docs_mcp.source.check import (
    EditionCheck,
    check_remote_edition,
    load_state,
    save_state,
)
from dicom_docs_mcp.source.discovery import (
    SOURCE_CATALOG,
    SOURCE_LISTING,
    EditionInfo,
    ParsedListing,
    RemoteFile,
    discover,
    edition_key,
    parse_listing,
    parse_subtitle,
    release_notes_names,
)
from dicom_docs_mcp.source.downloader import (
    MANIFEST_NAME,
    DownloadReport,
    FileFailure,
    Manifest,
    ManifestEntry,
    download_edition,
    load_manifest,
    save_manifest,
    sha256_of,
)
from dicom_docs_mcp.source.errors import DownloadError, EditionError, SourceError

__all__ = [
    "MANIFEST_NAME",
    "SOURCE_CATALOG",
    "SOURCE_LISTING",
    "DownloadError",
    "DownloadReport",
    "EditionCheck",
    "EditionError",
    "EditionInfo",
    "FileFailure",
    "Manifest",
    "ManifestEntry",
    "ParsedListing",
    "RemoteFile",
    "SourceError",
    "check_remote_edition",
    "discover",
    "download_edition",
    "edition_key",
    "load_manifest",
    "load_state",
    "parse_listing",
    "parse_subtitle",
    "release_notes_names",
    "save_manifest",
    "save_state",
    "sha256_of",
]
