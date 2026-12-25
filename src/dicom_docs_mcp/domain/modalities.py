"""The canonical DICOM Modality (0008,0060) code set of the standard (plan §5.9; iteration It12).

Pure data and pure functions only: no I/O, no logging, no mutable module state. The code values
are the identifiers of the "Modality" context group of the 2026e source — CID 33, which is the
union of CID 29 "Acquisition Modality" (itself including CID 34 "Waveform Acquisition Modality")
and CID 32 "Non-Acquisition Modality". Only the code values are kept here, never the code
meanings or any other standard text (the data rule of ``AGENTS.md``).
"""

from __future__ import annotations

import difflib
from typing import Final

__all__ = [
    "MODALITIES",
    "MODALITY_CODES",
    "FilterError",
    "normalize_modality",
    "validate_modality",
]

MODALITIES: Final[frozenset[str]] = frozenset(
    {
        # CID 29 "Acquisition Modality" (2026e), which includes CID 34 "Waveform Acquisition
        # Modality" — the two blocks are kept together because the source defines them so.
        "AR",
        "BDUS",
        "BI",
        "BMD",
        "CFM",
        "CR",
        "CT",
        "DG",
        "DMS",
        "DX",
        "ES",
        "GM",
        "IO",
        "IVOCT",
        "IVUS",
        "KER",
        "LEN",
        "LS",
        "MG",
        "MR",
        "NM",
        "OAM",
        "OCT",
        "OP",
        "OPM",
        "OPT",
        "OPTBSV",
        "OPTENF",
        "OPV",
        "OSS",
        "PA",
        "PT",
        "PX",
        "RF",
        "RG",
        "RTIMAGE",
        "SM",
        "SRF",
        "TG",
        "US",
        "VA",
        "XA",
        "XC",
        "ECG",
        "EEG",
        "EMG",
        "EOG",
        "EPS",
        "HD",
        "POS",
        "RESP",
        # CID 32 "Non-Acquisition Modality" (2026e).
        "ASMT",
        "AU",
        "CTPROTOCOL",
        "DOC",
        "FID",
        "HC",
        "IOL",
        "KO",
        "M3D",
        "OT",
        "PLAN",
        "PR",
        "REG",
        "RTDOSE",
        "RTPLAN",
        "RTRECORD",
        "RTSTRUCT",
        "RWV",
        "SEG",
        "SMR",
        "SR",
        "STAIN",
        "TEXTUREMAP",
    }
)
"""The 74 Modality (0008,0060) code values of the 2026e source (CID 33 closure)."""

MODALITY_CODES: Final[tuple[str, ...]] = tuple(sorted(MODALITIES))
"""The same codes in a deterministic sorted order, for listings and closest-code search."""

_CLOSEST_COUNT: Final = 5
"""How many closest known codes :func:`validate_modality` lists."""

_CLOSEST_RATIO: Final = 0.5
"""Similarity cutoff below which a known code is not "close" to the input."""


class FilterError(ValueError):
    """Raised when a filter value (a modality or an IOD) is unknown or ambiguous.

    ``candidates`` lists the close or competing known values so the caller can correct the
    input; it is empty when nothing close is known.
    """

    candidates: tuple[str, ...]

    def __init__(self, message: str, *, candidates: tuple[str, ...] = ()) -> None:
        """Store the actionable ``message`` and the known ``candidates``."""
        super().__init__(message)
        self.candidates = candidates


def normalize_modality(code: str) -> str:
    """Return the canonical form of a modality code: trimmed and upper-cased.

    Raises ``ValueError`` for an empty or blank input; membership is not checked here — use
    :func:`validate_modality` for that.
    """
    normalized = code.strip().upper()
    if not normalized:
        raise ValueError("a modality code must not be empty")
    return normalized


def validate_modality(code: str) -> str:
    """Return the canonical Modality (0008,0060) code of ``code`` (plan §5.9).

    Raises :class:`FilterError` listing the closest known codes when ``code`` is not one of
    :data:`MODALITIES`; a blank input raises ``ValueError`` from :func:`normalize_modality`.
    """
    normalized = normalize_modality(code)
    if normalized in MODALITIES:
        return normalized
    closest = difflib.get_close_matches(
        normalized, MODALITY_CODES, n=_CLOSEST_COUNT, cutoff=_CLOSEST_RATIO
    )
    if closest:
        raise FilterError(
            f"unknown modality code {code.strip()!r}; closest known codes: {', '.join(closest)}",
            candidates=tuple(closest),
        )
    raise FilterError(
        f"unknown modality code {code.strip()!r}; no known modality code is close to it — "
        "the known codes are listed in list_catalog(kind='modalities')",
        candidates=(),
    )
