"""DICOM UID parsing and recognition (plan §5.8).

Pure functions only: no I/O, no logging, no module-level mutable state.
"""

from __future__ import annotations

import re
from enum import StrEnum
from typing import Final, Self

__all__ = [
    "MAX_UID_LENGTH",
    "UID_RULE",
    "UidErrorCode",
    "UidParseError",
    "is_uid",
    "looks_like_uid",
    "parse_uid",
]

MAX_UID_LENGTH: Final = 64
"""Maximum length of a UID value in characters (VR UI)."""

UID_RULE: Final = (
    "a UID is 1 to 64 characters: digits and dots with non-empty components, "
    "e.g. 1.2.840.10008.1.2.1 (an optional urn:oid: prefix and a trailing / are removed)"
)
"""Appended to every :class:`UidParseError` message."""

_OID_PREFIX_LENGTH: Final = 8
_MAX_ECHO_LENGTH: Final = 80

_UID_RE: Final[re.Pattern[str]] = re.compile(r"[0-9]+(?:\.[0-9]+)*")
_DIGITS_AND_DOTS_RE: Final[re.Pattern[str]] = re.compile(r"[0-9.]+")
_DIGIT_RE: Final[re.Pattern[str]] = re.compile(r"[0-9]")


class UidErrorCode(StrEnum):
    """Machine-readable reason of a :class:`UidParseError`."""

    NOT_A_UID = "NOT_A_UID"
    """The value is not a UID: wrong type, empty, other characters than digits and dots,
    or an empty component between dots."""

    TOO_LONG = "TOO_LONG"
    """The UID has more than 64 characters."""


class UidParseError(ValueError):
    """Raised when a value cannot be parsed as a DICOM UID; ``str()`` is the message."""

    code: UidErrorCode
    """Reason of the failure, safe for programmatic use."""

    message: str
    """Actionable text: the problem, the echoed input and the UID rule."""

    value: object
    """The offending input, unchanged."""

    def __init__(self, code: UidErrorCode, message: str, value: object = None) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.value = value

    def __reduce__(self) -> tuple[type[Self], tuple[UidErrorCode, str, object]]:
        """Rebuild the error with its code, message and value when it is copied or pickled."""
        return type(self), (self.code, self.message, self.value)


def _echo(value: object) -> str:
    text = repr(value)
    return text if len(text) <= _MAX_ECHO_LENGTH else text[: _MAX_ECHO_LENGTH - 3] + "..."


def _undecorated(s: str) -> str:
    """Strip surrounding whitespace and one trailing slash."""
    return s.strip().removesuffix("/").strip()


def _normalized(s: str) -> str:
    """Strip whitespace, one trailing slash and the ``urn:oid:`` prefix (case-insensitive)."""
    text = _undecorated(s)
    if text[:_OID_PREFIX_LENGTH].lower() == "urn:oid:":
        return text[_OID_PREFIX_LENGTH:].strip()
    return text


def _problem(uid: str) -> tuple[UidErrorCode | None, str]:
    """Return the error code and problem of a normalized UID, or ``(None, "")`` when valid."""
    if _UID_RE.fullmatch(uid) is None:
        if not uid:
            return UidErrorCode.NOT_A_UID, "the value is empty"
        if _DIGITS_AND_DOTS_RE.fullmatch(uid) is None:
            return UidErrorCode.NOT_A_UID, "only digits and dots are allowed"
        return UidErrorCode.NOT_A_UID, "components between dots must be non-empty"
    if len(uid) > MAX_UID_LENGTH:
        return UidErrorCode.TOO_LONG, f"it has {len(uid)} characters, at most 64 are allowed"
    return None, ""


def parse_uid(s: str) -> str:
    """Return the normalized UID: digits and dots, without ``urn:oid:``, whitespace or ``/``.

    Raises :class:`UidParseError` (``NOT_A_UID`` or ``TOO_LONG``) for anything else.
    """
    if not isinstance(s, str):
        raise UidParseError(
            UidErrorCode.NOT_A_UID,
            f"Cannot parse {_echo(s)} as a DICOM UID: a str is required, "
            f"got {type(s).__name__}. {UID_RULE}.",
            s,
        )
    uid = _normalized(s)
    code, problem = _problem(uid)
    if code is not None:
        raise UidParseError(
            code, f"Cannot parse {_echo(s)} as a DICOM UID: {problem}. {UID_RULE}.", s
        )
    return uid


def is_uid(s: str) -> bool:
    """Return True when ``s`` is a valid UID in any notation accepted by :func:`parse_uid`."""
    if not isinstance(s, str):
        return False
    code, _ = _problem(_normalized(s))
    return code is None


def looks_like_uid(s: str) -> bool:
    """Return True when ``s`` consists of digits and dots, with an optional ``urn:oid:`` prefix.

    Loose check used to tell UIDs from names: structure and length are not verified, so
    ``"1..2"`` looks like a UID although it is none. It accepts every notation that
    :func:`parse_uid` accepts.
    """
    if not isinstance(s, str):
        return False
    text = _normalized(s)
    return _DIGITS_AND_DOTS_RE.fullmatch(text) is not None and _DIGIT_RE.search(text) is not None
