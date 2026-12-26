"""Typed errors of the source layer (plan §7.4).

Every error carries an actionable message; nothing here is swallowed by the caller.
"""

from __future__ import annotations

__all__ = ["DownloadError", "EditionError", "SourceError"]


class SourceError(RuntimeError):
    """Base class of every source-layer failure."""


class DownloadError(SourceError):
    """A file could not be downloaded or verified after the configured retries."""


class EditionError(SourceError):
    """The remote edition could not be determined from the listing and the part01 subtitle."""
