"""Typed errors of the index store (plan §5.4, §7.4; iteration It9).

Every error carries an actionable message: what is wrong, where it is and what to do about it.
"""

from __future__ import annotations

__all__ = [
    "IndexCorruptError",
    "IndexNotReadyError",
    "IndexVersionError",
    "IndexWriteError",
]


class IndexNotReadyError(RuntimeError):
    """Raised when no readable index exists: no ``READY`` file or a closed reader."""


class IndexCorruptError(RuntimeError):
    """Raised when index files fail a validity check: size, counts or ``READY`` content."""


class IndexVersionError(IndexCorruptError):
    """Raised when the index was built with another ``schema_version`` than this program reads."""


class IndexWriteError(RuntimeError):
    """Raised when a build-time write to the index directory fails (for example ``READY``)."""
