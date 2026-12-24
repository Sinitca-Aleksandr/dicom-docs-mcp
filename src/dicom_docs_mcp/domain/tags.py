"""DICOM tag parsing, classification and tag search (plan §5.8).

Pure functions and immutable values only: no I/O, no logging, no module-level mutable state.
Strings are hexadecimal by DICOM convention, except digit-only strings of 5-7 or 9-10 digits,
which are read as decimal packed values.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import StrEnum
from typing import Final, Self

__all__ = [
    "HEX8_PATTERN",
    "SUPPORTED_TAG_FORMATS",
    "TAG_PATTERN",
    "Tag",
    "TagClass",
    "TagErrorCode",
    "TagParseError",
    "classify_tag",
    "find_tags",
    "looks_like_keyword",
    "parse_tag",
]

SUPPORTED_TAG_FORMATS: Final = (
    'supported formats: "(0010,0010)" or "0010,0010" (two hex groups of 1-4 digits separated by '
    '"," or "." or ":" or ";" or "-" or "/" or a space, optionally wrapped in (), [] or {}), '
    '"0x00100010" (0x and 8 hex digits), "00100010" (8 hex digits, hexadecimal), "1048592" '
    "(digit-only strings of 5-7 or 9-10 digits are decimal; 8 digits are hexadecimal and "
    "1-4 digits are too short) or the packed integer 1048592"
)
"""Appended to every :class:`TagParseError` message."""

_MAX_ECHO_LENGTH: Final = 80
_MAX_ECHO_BITS: Final = 14_000
"""Just under CPython's default limit of 4300 digits for converting an integer to text."""
_MAX_PACKED: Final = 0xFFFFFFFF
_MAX_UINT16: Final = 0xFFFF
_MAX_DECIMAL_DIGITS: Final = 10
"""Digits of the largest packed value: the decimal fallback takes 5-7 or 9-10 digits."""

_PAIR_RE: Final[re.Pattern[str]] = re.compile(
    r"(?P<group>(?:0[xX])?[0-9A-Fa-f]+)(?:\s*[,.:;/-]\s*|\s+)(?P<element>(?:0[xX])?[0-9A-Fa-f]+)"
)
_HEX_TOKEN_RE: Final[re.Pattern[str]] = re.compile(r"[0-9A-Fa-f]+")
_DECIMAL_TOKEN_RE: Final[re.Pattern[str]] = re.compile(r"[0-9]+")
_HEX_GROUP_RE: Final[re.Pattern[str]] = re.compile(r"(?:0[xX])?[0-9A-Fa-f]+")
_SPLIT_RE: Final[re.Pattern[str]] = re.compile(r"[,.:;/-]|\s+")
_KEYWORD_RE: Final[re.Pattern[str]] = re.compile(r"[A-Za-z][A-Za-z0-9]*")
_OPENERS: Final = "([{"
_CLOSERS: Final = ")]}"


class TagErrorCode(StrEnum):
    """Machine-readable reason of a :class:`TagParseError`."""

    NOT_A_TAG = "NOT_A_TAG"
    """The value is no tag in any supported format: wrong type, too short, not hexadecimal."""

    OUT_OF_RANGE = "OUT_OF_RANGE"
    """A numeric value exceeds its range: packed above 0xFFFFFFFF or a group above 0xFFFF."""


class TagParseError(ValueError):
    """Raised when a value cannot be parsed as a DICOM tag; ``str()`` is the message."""

    code: TagErrorCode
    """Reason of the failure, safe for programmatic use."""

    message: str
    """Actionable text: the problem, the echoed input and the supported formats."""

    value: object
    """The offending input, unchanged."""

    def __init__(self, code: TagErrorCode, message: str, value: object = None) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.value = value

    def __reduce__(self) -> tuple[type[Self], tuple[TagErrorCode, str, object]]:
        """Rebuild the error with its code, message and value when it is copied or pickled."""
        return type(self), (self.code, self.message, self.value)


def _is_echoable(value: object) -> bool:
    """Return True when ``repr(value)`` stays inside CPython's limit for int-to-text conversion."""
    if isinstance(value, int):
        return value.bit_length() <= _MAX_ECHO_BITS
    if isinstance(value, tuple):
        return all(_is_echoable(item) for item in value)
    return True


def _echo(value: object) -> str:
    """Return at most 80 characters of ``repr(value)``; huge integers are named, not written out."""
    text = repr(value) if _is_echoable(value) else f"<{type(value).__name__}>"
    return text if len(text) <= _MAX_ECHO_LENGTH else text[: _MAX_ECHO_LENGTH - 3] + "..."


def _fail(code: TagErrorCode, problem: str, value: object) -> TagParseError:
    return TagParseError(
        code,
        f"Cannot parse {_echo(value)} as a DICOM tag: {problem}. {SUPPORTED_TAG_FORMATS}.",
        value,
    )


@dataclass(frozen=True, order=True)
class Tag:
    """A DICOM data element tag: group and element, each an integer in 0..0xFFFF."""

    group: int
    """Group number, e.g. ``0x0010``."""

    element: int
    """Element number, e.g. ``0x0010``."""

    def __post_init__(self) -> None:
        for name, value in (("group", self.group), ("element", self.element)):
            if isinstance(value, bool) or not isinstance(value, int):
                problem = (
                    f"the {name} is a boolean, which is no tag part"
                    if isinstance(value, bool)
                    else f"the {name} must be an integer in 0..0xFFFF, got {value!r}"
                )
                raise _fail(TagErrorCode.NOT_A_TAG, problem, (self.group, self.element))
            if not 0 <= value <= _MAX_UINT16:
                raise _fail(
                    TagErrorCode.OUT_OF_RANGE,
                    f"the {name} {_echo(value)} is outside 0..0xFFFF",
                    (self.group, self.element),
                )

    @classmethod
    def from_int(cls, value: int) -> Tag:
        """Build a tag from a decimal packed uint32: 0..0xFFFFFFFF."""
        if isinstance(value, bool):
            raise _fail(TagErrorCode.NOT_A_TAG, "booleans are not tags", value)
        if not isinstance(value, int):
            raise _fail(
                TagErrorCode.NOT_A_TAG,
                f"an integer is required, got {type(value).__name__}",
                value,
            )
        if value < 0 or value > _MAX_PACKED:
            raise _fail(
                TagErrorCode.OUT_OF_RANGE,
                "the packed tag value is outside 0..0xFFFFFFFF, the largest packed tag value",
                value,
            )
        return cls(value >> 16, value & _MAX_UINT16)

    @property
    def as_int(self) -> int:
        """Packed 32-bit value: ``(group << 16) | element``."""
        return (self.group << 16) | self.element

    @property
    def as_str(self) -> str:
        """Lowercase DICOM notation, e.g. ``"(0010,0010)"``."""
        return f"({self.group:04x},{self.element:04x})"

    @property
    def as_hex8(self) -> str:
        """Eight lowercase hex digits, e.g. ``"00100010"``."""
        return f"{self.as_int:08x}"

    def __str__(self) -> str:
        return self.as_str


def _unwrap_brackets(text: str) -> tuple[str | None, str | None]:
    """Return the bracketed body of ``text``, or a problem when the brackets are unbalanced."""
    if not any(ch in _OPENERS or ch in _CLOSERS for ch in text):
        return None, None
    if (
        len(text) >= 2
        and text[0] in _OPENERS
        and text[-1] == _CLOSERS[_OPENERS.index(text[0])]
        and not any(ch in _OPENERS or ch in _CLOSERS for ch in text[1:-1])
    ):
        return text[1:-1].strip(), None
    return None, "brackets around a tag must form a balanced pair such as (0010,0010)"


def _group_value(raw: str, digits: str, name: str) -> int:
    value = int(digits[2:] if digits[:2].lower() == "0x" else digits, 16)
    if value > _MAX_UINT16:
        raise _fail(
            TagErrorCode.OUT_OF_RANGE,
            f"the {name} {_echo(digits)} is above 0xFFFF; group and element are at most "
            "4 hex digits",
            raw,
        )
    return value


def _pair_problem(core: str, bracketed: bool) -> str:
    """Describe why ``core`` is no separated pair; ``bracketed`` tells whether it was wrapped."""
    if not core:
        return "the brackets are empty"
    if core.startswith(("+", "-")):
        return "signed numbers are not tags"
    if bracketed and _SPLIT_RE.search(core) is None:
        return "brackets are only allowed around a separated pair such as (0010,0010)"
    parts = _SPLIT_RE.split(core)
    if len(parts) == 2 and not all(_HEX_GROUP_RE.fullmatch(part) for part in parts):
        return "the two groups of a tag are hexadecimal digits only (0-9, A-F), e.g. 0010,0010"
    return "a separated tag has exactly two hexadecimal groups, e.g. 0010,0010"


def _from_decimal_string(raw: str, digits: str) -> Tag:
    """Read a digit-only string as a decimal packed value, judging the digit count first.

    CPython converts at most 4300 digits between an integer and text, so the length decides
    before anything is converted and only the significant digits (at most 10) ever are.
    """
    if len(digits) <= 4:
        raise _fail(
            TagErrorCode.NOT_A_TAG,
            f"{len(digits)} digits are too short for a tag: use 8 hex digits or a separated pair",
            raw,
        )
    significant = digits.lstrip("0") or "0"
    if len(significant) > _MAX_DECIMAL_DIGITS:
        raise _fail(
            TagErrorCode.OUT_OF_RANGE,
            "a decimal packed tag has at most 10 digits, so this value is above 0xFFFFFFFF, "
            "the largest packed tag value",
            raw,
        )
    value = int(significant)
    if value > _MAX_PACKED:
        raise _fail(
            TagErrorCode.OUT_OF_RANGE,
            f"the decimal value {significant} is above 0xFFFFFFFF, the largest packed tag value",
            raw,
        )
    if len(digits) > _MAX_DECIMAL_DIGITS:
        raise _fail(
            TagErrorCode.NOT_A_TAG,
            f"{len(digits)} digits are too many for a decimal packed tag: 5-7 or 9-10 digits "
            "(8 digits are hexadecimal)",
            raw,
        )
    return Tag(value >> 16, value & _MAX_UINT16)


def _from_token(raw: str, text: str) -> Tag:
    """Parse a string without separators or brackets: ``0x``-prefixed, hexadecimal or decimal."""
    if text[:2].lower() == "0x":
        digits = text[2:]
        if _HEX_TOKEN_RE.fullmatch(digits) and len(digits) == 8:
            return Tag.from_int(int(digits, 16))
        raise _fail(
            TagErrorCode.NOT_A_TAG,
            f"a 0x-prefixed tag has exactly 8 hex digits such as 0x00100010 (got {_echo(digits)})",
            raw,
        )
    if _HEX_TOKEN_RE.fullmatch(text):
        if len(text) == 8:
            return Tag.from_int(int(text, 16))
        if _DECIMAL_TOKEN_RE.fullmatch(text):
            return _from_decimal_string(raw, text)
        raise _fail(
            TagErrorCode.NOT_A_TAG,
            f"a bare hexadecimal tag has exactly 8 hex digits such as 00100010 (got {len(text)})",
            raw,
        )
    if _KEYWORD_RE.fullmatch(text):
        raise _fail(
            TagErrorCode.NOT_A_TAG,
            "it looks like a data element keyword, which is resolved against the registry "
            "instead of being parsed as a tag",
            raw,
        )
    raise _fail(TagErrorCode.NOT_A_TAG, "the value is neither a tag nor a number", raw)


def _from_text(raw: str) -> Tag:
    text = raw.strip()
    if not text:
        raise _fail(TagErrorCode.NOT_A_TAG, "the value is empty", raw)
    body, problem = _unwrap_brackets(text)
    if problem is not None:
        raise _fail(TagErrorCode.NOT_A_TAG, problem, raw)
    core = text if body is None else body
    pair = _PAIR_RE.fullmatch(core)
    if pair is not None:
        return Tag(
            _group_value(raw, pair.group("group"), "group"),
            _group_value(raw, pair.group("element"), "element"),
        )
    if body is not None or _SPLIT_RE.search(core) is not None:
        raise _fail(TagErrorCode.NOT_A_TAG, _pair_problem(core, body is not None), raw)
    return _from_token(raw, core)


def parse_tag(value: str | int) -> Tag:
    """Parse a tag in any notation of plan §5.8.

    Strings are trimmed and read in this order: a separated pair such as ``"0010,0010"``
    (brackets optional), ``"0x00100010"``, exactly 8 hex digits, then a digit-only string of
    5-7 or 9-10 digits as a decimal packed value. Integers are decimal packed values.
    """
    if isinstance(value, str):
        return _from_text(value)
    return Tag.from_int(value)


def looks_like_keyword(s: str) -> bool:
    """Return True when ``s`` has the shape of a DICOM keyword.

    The string is trimmed first, as :func:`parse_tag` does. Letters and digits only, starting
    with a letter: ``"PatientName"`` and ``" PatientName "`` yes, ``"Patient's Name"`` and
    ``"0010"`` no. The keyword itself is resolved against the registry elsewhere.
    """
    return isinstance(s, str) and _KEYWORD_RE.fullmatch(s.strip()) is not None


class TagClass(StrEnum):
    """Kind of a tag that is missing from the data element registry, with its citation."""

    COMMAND = (
        "command",
        "Command element: group 0000 holds the elements of the command set beside a data set.",
        (("PS3.7", ""),),
    )
    FILE_META = (
        "file_meta",
        "File meta information element: group 0002 holds the file meta information of a "
        "Part 10 file.",
        (("PS3.10", "7"),),
    )
    DELIMITER = (
        "delimiter",
        "Delimiter: group FFFE holds the item and sequence delimitation elements.",
        (("PS3.5", "7.5"),),
    )
    PRIVATE = (
        "private",
        "Private data element: the odd group is owned by a private creator, whose "
        "identification element (gggg,00xx) defines its meaning.",
        (("PS3.5", "7.8"), ("PS3.6", "5.8")),
    )
    GROUP_LENGTH = (
        "group_length",
        "Group length: element 0000 gives the byte length of the rest of the group in the "
        "legacy encoding.",
        (),
    )
    STANDARD = (
        "standard",
        "Standard data element: not defined in the data element registry of this edition.",
        (),
    )

    description: str
    """Short human-readable explanation."""

    citations: tuple[tuple[str, str], ...]
    """``(part id, section label)`` pairs named by plan §5.8, the primary citation first."""

    def __new__(cls, value: str, description: str, citations: tuple[tuple[str, str], ...]) -> Self:
        obj = str.__new__(cls, value)
        obj._value_ = value
        obj.description = description
        obj.citations = citations
        return obj

    @property
    def part(self) -> str | None:
        """Part id of the primary citation, e.g. ``"PS3.5"``; ``None`` when none is cited."""
        return self.citations[0][0] if self.citations else None

    @property
    def section_label(self) -> str:
        """Section label of the primary citation, e.g. ``"7.8"``; empty when none is cited."""
        return self.citations[0][1] if self.citations else ""

    @property
    def citation(self) -> str:
        """Citation as plan §5.8 names it, e.g. ``"PS3.5 §7.8 / PS3.6 §5.8"``; empty if none."""
        return " / ".join(f"{part} §{label}" if label else part for part, label in self.citations)

    def describe(self) -> str:
        """Return the description, followed by the citation in parentheses when there is one."""
        return f"{self.description} ({self.citation})" if self.citation else self.description


def classify_tag(tag: Tag) -> TagClass:
    """Classify a tag missing from the registry, in the precedence order of plan §5.8."""
    if tag.group == 0x0000:
        return TagClass.COMMAND
    if tag.group == 0x0002:
        return TagClass.FILE_META
    if tag.group == 0xFFFE:
        return TagClass.DELIMITER
    if tag.group % 2:
        return TagClass.PRIVATE
    if tag.element == 0x0000:
        return TagClass.GROUP_LENGTH
    return TagClass.STANDARD


_PAIR_FRAGMENT: Final = (
    r"(?P<open>[(\[{]\s*)?(?<![0-9A-Za-z])(?P<group>(?:0[xX])?[0-9A-Fa-f]{4})\s*,\s*"
    r"(?P<element>(?:0[xX])?[0-9A-Fa-f]{4})(?![0-9A-Za-z])\s*(?P<close>[)\]}])?"
)
_HEX8_FRAGMENT: Final = r"(?P<hex8>(?:0[xX])?[0-9A-Fa-f]{8})"
_NOT_ALNUM_BEFORE: Final = r"(?<![0-9A-Za-z])"
_NOT_ALNUM_AFTER: Final = r"(?![0-9A-Za-z])"

TAG_PATTERN: Final[re.Pattern[str]] = re.compile(_PAIR_FRAGMENT)
"""``(gggg,eeee)`` and bare ``gggg,eeee`` mentions: 4 hex digits per group, optional ``0x``.

Brackets around the pair, when present, are captured in the ``open`` and ``close`` groups. The
pattern does not judge bare digit-only pairs such as ``2019, 2020`` in prose: :func:`find_tags`
does.
"""

HEX8_PATTERN: Final[re.Pattern[str]] = re.compile(
    f"{_NOT_ALNUM_BEFORE}{_HEX8_FRAGMENT}{_NOT_ALNUM_AFTER}"
)
"""Standalone 8-hex-digit tokens with optional ``0x``; ambiguous (dates, numbers), so opt-in."""

_ANY_TAG_RE: Final[re.Pattern[str]] = re.compile(
    f"(?:{_PAIR_FRAGMENT}|{_NOT_ALNUM_BEFORE}{_HEX8_FRAGMENT}{_NOT_ALNUM_AFTER})"
)

_HAS_LETTER_RE: Final[re.Pattern[str]] = re.compile(r"[A-Za-z]")


def _is_tag_mention(match: re.Match[str]) -> bool:
    """Tell a tag mention from two 4-digit numbers that stand side by side in prose.

    A pair in matching brackets is always a tag mention. A bare pair counts only when one of its
    groups has a ``0x`` prefix or a hex letter: ``"7fe0,0010"`` and ``"0x0010,0010"`` do,
    ``"2019, 2020"`` and a bare ``"0010,0010"`` do not.
    """
    opener, closer = match.group("open"), match.group("close")
    if opener is not None and closer is not None:
        return closer == _CLOSERS[_OPENERS.index(opener[0])]
    return (
        _HAS_LETTER_RE.search(match.group("group")) is not None
        or _HAS_LETTER_RE.search(match.group("element")) is not None
    )


def find_tags(text: str, allow_bare_hex8: bool = False) -> list[Tag]:
    """Return the distinct tags mentioned in ``text``, in order of first appearance.

    Recognizes ``(gggg,eeee)`` in matching brackets and bare pairs such as ``7fe0,0010``
    (exactly 4 hex digits per group, optional ``0x``). A bare pair counts only when a group has
    a ``0x`` prefix or a hex letter, so two 4-digit numbers in prose are no tags. With
    ``allow_bare_hex8`` also standalone 8-hex-digit tokens such as ``00100010``.
    """
    found: list[Tag] = []
    seen: set[Tag] = set()
    for match in _ANY_TAG_RE.finditer(text):
        hex8 = match.group("hex8")
        if hex8 is not None:
            if not allow_bare_hex8:
                continue
            tag = Tag.from_int(int(hex8, 16))
        elif _is_tag_mention(match):
            tag = Tag(int(match.group("group"), 16), int(match.group("element"), 16))
        else:
            continue
        if tag not in seen:
            seen.add(tag)
            found.append(tag)
    return found
