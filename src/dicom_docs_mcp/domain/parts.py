"""DICOM Part id parsing (plan §5.1).

Pure functions only: no I/O, no logging, no module-level mutable state. The part list lives
in ``dicom_docs_mcp.constants`` and is never duplicated here.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from enum import StrEnum
from types import MappingProxyType
from typing import Final, Self

from dicom_docs_mcp.constants import PART_BY_ID, PARTS, RELEASE_NOTES_ID, PartSpec

__all__ = [
    "PART_NOTATIONS",
    "PartErrorCode",
    "PartParseError",
    "is_part_id",
    "parse_part",
    "parse_parts",
    "part_folder",
    "part_number",
]

PART_NOTATIONS: Final = 'also accepted: "3", "03", "ps3.3", "PS03", "part03", "releasenotes"'
"""Appended to every :class:`PartParseError` message together with the valid ids."""

_MAX_ECHO_LENGTH: Final = 80
_PART_RE: Final[re.Pattern[str]] = re.compile(r"(?:ps3\.|part)?([0-9]{1,3})|ps([0-9]{2})")
_DECORATION_RE: Final[re.Pattern[str]] = re.compile(r"[\s_-]+")
_RELEASE_NOTES_KEYS: Final = ("rn", "releasenotes")
_BY_NUMBER: Final[Mapping[int, PartSpec]] = MappingProxyType(
    {part.number: part for part in PARTS if part.number is not None}
)


class PartErrorCode(StrEnum):
    """Machine-readable reason of a :class:`PartParseError`."""

    NOT_A_PART = "NOT_A_PART"
    """The value is not a part reference at all: wrong type, empty, not a part notation."""

    UNKNOWN_PART = "UNKNOWN_PART"
    """A well-formed part number that does not exist, e.g. PS3.09 or PS3.13."""


class PartParseError(ValueError):
    """Raised when a value cannot be parsed as a DICOM Part id; ``str()`` is the message."""

    code: PartErrorCode
    """Reason of the failure, safe for programmatic use."""

    message: str
    """Actionable text: the problem, the echoed input and the valid part ids."""

    value: object
    """The offending input, unchanged."""

    def __init__(self, code: PartErrorCode, message: str, value: object = None) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.value = value

    def __reduce__(self) -> tuple[type[Self], tuple[PartErrorCode, str, object]]:
        """Rebuild the error with its code, message and value when it is copied or pickled."""
        return type(self), (self.code, self.message, self.value)


def _echo(value: object) -> str:
    text = repr(value)
    return text if len(text) <= _MAX_ECHO_LENGTH else text[: _MAX_ECHO_LENGTH - 3] + "..."


def _valid_ids() -> str:
    return ", ".join(part.id for part in PARTS)


def _error(code: PartErrorCode, problem: str, value: object) -> PartParseError:
    return PartParseError(
        code,
        f"Cannot parse {_echo(value)} as a DICOM Part: {problem}. "
        f"Valid part ids: {_valid_ids()} ({PART_NOTATIONS}).",
        value,
    )


def _resolve(s: str) -> PartSpec | PartParseError:
    """Return the catalog entry of a part reference, or the error to raise."""
    if not isinstance(s, str):
        return _error(
            PartErrorCode.NOT_A_PART,
            f"a str is required, got {type(s).__name__}",
            s,
        )
    text = s.strip()
    if not text:
        return _error(PartErrorCode.NOT_A_PART, "the value is empty", s)
    lowered = text.lower()
    if _DECORATION_RE.sub("", lowered) in _RELEASE_NOTES_KEYS:
        return PART_BY_ID[RELEASE_NOTES_ID]
    match = _PART_RE.fullmatch(lowered)
    if match is None:
        return _error(
            PartErrorCode.NOT_A_PART,
            "the value is not a part notation such as PS3.03, 03 or part03",
            s,
        )
    number = int(match.group(1) or match.group(2))
    spec = _BY_NUMBER.get(number)
    if spec is None:
        return _error(
            PartErrorCode.UNKNOWN_PART,
            f"there is no part PS3.{number:02d} in the DICOM Standard",
            s,
        )
    return spec


def parse_part(s: str) -> str:
    """Return the canonical id of a part: ``PS3.01`` … ``PS3.22`` or ``RN``.

    Case-insensitive and trimmed; accepts ``3``, ``03``, ``PS3.03``, ``ps3.3``, ``PS03``,
    ``part03``, ``RN``, ``releasenotes``, ``release-notes`` and ``release_notes``. Raises
    :class:`PartParseError` (``NOT_A_PART`` or ``UNKNOWN_PART``) listing the valid ids.
    """
    result = _resolve(s)
    if isinstance(result, PartParseError):
        raise result
    return result.id


def part_number(part_id: str) -> str:
    """Return the two-digit number of a numbered part, e.g. ``"03"`` for ``PS3.03``.

    The release notes have no number: ``part_number("RN")`` raises :class:`PartParseError`.
    """
    result = _resolve(part_id)
    if isinstance(result, PartParseError):
        raise result
    if result.number is None:
        raise _error(
            PartErrorCode.NOT_A_PART,
            f"{result.id} ({result.title}) has no part number; only numbered parts have one",
            part_id,
        )
    return f"{result.number:02d}"


def part_folder(part_id: str) -> str:
    """Return the source folder of a part, e.g. ``"part03"``; ``"releasenotes"`` for ``RN``."""
    result = _resolve(part_id)
    if isinstance(result, PartParseError):
        raise result
    return result.folder


def is_part_id(s: str) -> bool:
    """Return True when ``s`` is a part reference in any notation accepted by :func:`parse_part`."""
    return not isinstance(_resolve(s), PartParseError)


def parse_parts(values: str | Iterable[str]) -> list[str]:
    """Return the canonical ids of one value or an iterable of values, in input order.

    Duplicates (also across notations) are dropped; an invalid value raises
    :class:`PartParseError` naming that value.
    """
    if isinstance(values, str):
        items: list[str] = [values]
    elif isinstance(values, Iterable):
        items = list(values)
    else:
        raise _error(
            PartErrorCode.NOT_A_PART,
            f"a part id or an iterable of part ids is required, got {type(values).__name__}",
            values,
        )
    result: list[str] = []
    for item in items:
        part_id = parse_part(item)
        if part_id not in result:
            result.append(part_id)
    return result
