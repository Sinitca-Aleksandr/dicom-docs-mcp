"""Unit tests of ``dicom_docs_mcp.domain``: tag parsing, classification and tag search, plus the
purity check of the whole package (no I/O, logging or mutable module state).

The tables follow §5.8 of the plan: every valid row and every error row is a case, plus the
boundary values decided for It1 (booleans, 0, 0xFFFFFFFF, groups above 0xFFFF).
"""

from __future__ import annotations

import ast
import copy
import pickle
from collections.abc import Callable, Iterator
from dataclasses import FrozenInstanceError
from pathlib import Path
from typing import Any, cast

import pytest

import dicom_docs_mcp.domain as domain
from dicom_docs_mcp.domain import tags
from dicom_docs_mcp.domain.tags import (
    HEX8_PATTERN,
    SUPPORTED_TAG_FORMATS,
    TAG_PATTERN,
    Tag,
    TagClass,
    TagErrorCode,
    TagParseError,
    classify_tag,
    find_tags,
    looks_like_keyword,
    parse_tag,
)

PACKAGE_DIR = Path(__file__).resolve().parents[3] / "src" / "dicom_docs_mcp" / "domain"

VALID_TAGS = [
    # §5.8 row 1: two hex groups, optional brackets, separator ", . : ; - /" or whitespace
    ("(0010,0010)", 0x0010, 0x0010),
    ("0010,0010", 0x0010, 0x0010),
    ("[7fe0,0010]", 0x7FE0, 0x0010),
    ("{7FE0,0010}", 0x7FE0, 0x0010),
    ("(7FE0,0010)", 0x7FE0, 0x0010),
    ("0010.0010", 0x0010, 0x0010),
    ("0010:0010", 0x0010, 0x0010),
    ("0010;0010", 0x0010, 0x0010),
    ("0010-0010", 0x0010, 0x0010),
    ("0010/0010", 0x0010, 0x0010),
    ("0010 0010", 0x0010, 0x0010),
    # §5.8 row 2: 0x prefix
    ("0x00100010", 0x0010, 0x0010),
    ("0x0010,0x0010", 0x0010, 0x0010),
    ("0x10,0x10", 0x0010, 0x0010),
    ("0x0010,0010", 0x0010, 0x0010),
    ("0X00100010", 0x0010, 0x0010),
    ("0X7FE0,0010", 0x7FE0, 0x0010),
    # §5.8 row 3: 8 hex digits
    ("00100010", 0x0010, 0x0010),
    ("7fe00010", 0x7FE0, 0x0010),
    ("7FE00010", 0x7FE0, 0x0010),
    # §5.8 row 4: short hex groups
    ("10,10", 0x0010, 0x0010),
    ("10.10", 0x0010, 0x0010),
    ("(10,10)", 0x0010, 0x0010),
    ("7fe0,0010", 0x7FE0, 0x0010),
    ("7FE0,10", 0x7FE0, 0x0010),
    # §5.8 row 5: packed uint32 as a JSON number (group = v >> 16, element = v & 0xFFFF)
    (0x00100010, 0x0010, 0x0010),
    (1048592, 0x0010, 0x0010),
    (1048608, 0x0010, 0x0020),
    (0, 0x0000, 0x0000),
    (0xFFFFFFFF, 0xFFFF, 0xFFFF),
    (2**32 - 1, 0xFFFF, 0xFFFF),
    (0x7FE00010, 0x7FE0, 0x0010),
    (2**31, 0x8000, 0x0000),
    # §5.8 row 6: strings are hex by DICOM convention
    ("10000010", 0x1000, 0x0010),
    ("ffffffff", 0xFFFF, 0xFFFF),
    # §5.8 row 7: decimal packed
    (10000010, 0x0098, 0x968A),
    # decimal fallback for digit-only strings of 5-7 or 9-10 digits
    ("1048592", 0x0010, 0x0010),
    ("1048608", 0x0010, 0x0020),
    ("9999999", 0x0098, 0x967F),
    ("4294967295", 0xFFFF, 0xFFFF),
    ("167772160", 0x0A00, 0x0000),
    ("0001048592", 0x0010, 0x0010),
    ("0000000010", 0x0000, 0x000A),
    # surrounding whitespace and whitespace around the separator
    ("  (0010,0010)  ", 0x0010, 0x0010),
    ("\t0010,0010\n", 0x0010, 0x0010),
    ("(0010, 0010)", 0x0010, 0x0010),
    ("0010 , 0010", 0x0010, 0x0010),
    ("( 0010 , 0010 )", 0x0010, 0x0010),
    (" \t0010\t0010\n", 0x0010, 0x0010),
    (" 0010 . 0010 ", 0x0010, 0x0010),
    ("0010, 0010", 0x0010, 0x0010),
    ("7FE0,0010", 0x7FE0, 0x0010),
    ("0x00000010", 0x0000, 0x0010),
]

INVALID_TAGS = [
    # §5.8 error row
    ("", "NOT_A_TAG"),
    ("0010", "NOT_A_TAG"),
    ("-1", "NOT_A_TAG"),
    (2**32, "OUT_OF_RANGE"),
    (True, "NOT_A_TAG"),
    ("Patient's Name", "NOT_A_TAG"),
    # too short, wrong digit count, wrong type
    ("0", "NOT_A_TAG"),
    ("10", "NOT_A_TAG"),
    ("1234", "NOT_A_TAG"),
    ("ABCDE", "NOT_A_TAG"),
    ("0x0010001", "NOT_A_TAG"),
    ("0x100000100", "NOT_A_TAG"),
    ("0x0000000001", "NOT_A_TAG"),
    ("0x10", "NOT_A_TAG"),
    ("0x", "NOT_A_TAG"),
    ("0xZZZZZZZZ", "NOT_A_TAG"),
    ("PatientName", "NOT_A_TAG"),
    (" Patient's ", "NOT_A_TAG"),
    ("#", "NOT_A_TAG"),
    (False, "NOT_A_TAG"),
    (None, "NOT_A_TAG"),
    (1.5, "NOT_A_TAG"),
    (1048608.0, "NOT_A_TAG"),
    (["0010,0010"], "NOT_A_TAG"),
    ({"tag": 1048608}, "NOT_A_TAG"),
    (b"00100010", "NOT_A_TAG"),
    # digit-only strings with more than 10 digits: the decimal fallback stops at 10
    ("000001048608", "NOT_A_TAG"),
    ("0000001048592", "NOT_A_TAG"),
    ("000000000000000010", "NOT_A_TAG"),
    # separated forms that are not exactly two hex groups
    ("gggg,eeee", "NOT_A_TAG"),
    ("0010,0010,0010", "NOT_A_TAG"),
    ("0010,,0010", "NOT_A_TAG"),
    ("(gggg,eeee)", "NOT_A_TAG"),
    ("2024-01-15", "NOT_A_TAG"),
    (" PatientName ", "NOT_A_TAG"),
    # unbalanced, nested or empty brackets; brackets around a single value
    ("(0010,0010", "NOT_A_TAG"),
    ("0010,0010)", "NOT_A_TAG"),
    ("[0010,0010}", "NOT_A_TAG"),
    ("((0010,0010))", "NOT_A_TAG"),
    ("(", "NOT_A_TAG"),
    ("0010,0010()", "NOT_A_TAG"),
    ("()", "NOT_A_TAG"),
    ("[ ]", "NOT_A_TAG"),
    ("(7fe0,0010]", "NOT_A_TAG"),
    ("(0x00100010)", "NOT_A_TAG"),
    ("[00100010]", "NOT_A_TAG"),
    ("{1048592}", "NOT_A_TAG"),
    # out of range
    (-1, "OUT_OF_RANGE"),
    (2**40, "OUT_OF_RANGE"),
    ("10000,0010", "OUT_OF_RANGE"),
    ("0010,100000", "OUT_OF_RANGE"),
    ("0x0010,0x100000", "OUT_OF_RANGE"),
    ("99999999999", "OUT_OF_RANGE"),
    ("4294967296", "OUT_OF_RANGE"),
    ("12345678901", "OUT_OF_RANGE"),
    ("1048592.0", "OUT_OF_RANGE"),
]


def _error(action: Callable[[], Any]) -> TagParseError:
    with pytest.raises(TagParseError) as info:
        action()
    return info.value


@pytest.mark.parametrize(("value", "group", "element"), VALID_TAGS, ids=repr)
def test_parse_tag_accepts_every_supported_format(
    value: str | int, group: int, element: int
) -> None:
    assert parse_tag(value) == Tag(group, element)


@pytest.mark.parametrize(("value", "code"), INVALID_TAGS, ids=repr)
def test_parse_tag_rejects_invalid_input(value: Any, code: str) -> None:
    error = _error(lambda: parse_tag(value))
    assert error.code == code
    assert isinstance(error, ValueError)
    assert error.value == value
    assert str(error) == error.message


def test_every_error_code_is_declared() -> None:
    assert [code.value for code in TagErrorCode] == ["NOT_A_TAG", "OUT_OF_RANGE"]


@pytest.mark.parametrize(("value", "code"), INVALID_TAGS, ids=repr)
def test_error_message_echoes_the_input_and_lists_the_formats(value: Any, code: str) -> None:
    message = _error(lambda: parse_tag(value)).message
    echo = repr(value)
    assert (echo if len(echo) <= 80 else echo[:77]) in message
    assert SUPPORTED_TAG_FORMATS in message


@pytest.mark.parametrize(
    ("value", "problem"),
    [
        ("", "empty"),
        ("()", "empty"),
        ("0010", "too short"),
        ("-1", "signed"),
        ("(0010,0010", "brackets"),
        ("[0010,0010}", "brackets"),
        ("(0x00100010)", "brackets are only allowed"),
        ("0x0010001", "exactly 8"),
        ("0x10", "exactly 8"),
        ("ABCDE", "exactly 8"),
        ("0010,0010,0010", "exactly two"),
        ("000001048608", "too many"),
        ("gggg,eeee", "hexadecimal"),
        ("PatientName", "keyword"),
        ("Patient's", "neither a tag nor a number"),
        (True, "booleans"),
        (None, "NoneType"),
        (1.5, "float"),
        (2**32, "0xFFFFFFFF"),
        ("4294967296", "0xFFFFFFFF"),
        ("10000,0010", "0xFFFF"),
    ],
)
def test_error_message_names_the_problem(value: Any, problem: str) -> None:
    assert problem in _error(lambda: parse_tag(value)).message


def test_error_message_truncates_long_input_to_80_characters() -> None:
    message = _error(lambda: parse_tag("x" * 500)).message
    assert "x" * 76 in message
    assert "x" * 77 not in message


def test_supported_formats_list_every_notation() -> None:
    for example in ("(0010,0010)", "0010,0010", "0x00100010", "00100010", "1048608"):
        assert example in SUPPORTED_TAG_FORMATS


def test_tag_renders_every_notation() -> None:
    tag = Tag(0x7FE0, 0x0010)
    assert tag.as_int == 0x7FE00010
    assert tag.as_str == "(7fe0,0010)"
    assert tag.as_hex8 == "7fe00010"
    assert str(tag) == "(7fe0,0010)"
    assert Tag(0, 0).as_str == "(0000,0000)"
    assert Tag(0xFFFF, 0xFFFF).as_str == "(ffff,ffff)"
    assert Tag(0xFFFF, 0xFFFF).as_hex8 == "ffffffff"
    assert Tag(0x0098, 0x968A).as_hex8 == "0098968a"


@pytest.mark.parametrize(
    "tag",
    [
        Tag(0x0002, 0x0001),
        Tag(0x0008, 0x0020),
        Tag(0x0010, 0x0010),
        Tag(0x7FE0, 0x0010),
        Tag(0xFFFF, 0xFFFF),
    ],
)
def test_tag_notations_round_trip(tag: Tag) -> None:
    assert parse_tag(tag.as_str) == tag
    assert parse_tag(tag.as_str.upper()) == tag
    assert parse_tag(tag.as_hex8) == tag
    assert parse_tag("0x" + tag.as_hex8) == tag
    assert parse_tag(tag.as_int) == tag
    assert parse_tag(str(tag.as_int)) == tag
    assert Tag.from_int(tag.as_int) == tag


def test_zero_tag_round_trips_through_every_notation_but_the_short_decimal_string() -> None:
    zero = Tag(0, 0)
    assert parse_tag(zero.as_str) == parse_tag(zero.as_hex8) == parse_tag(zero.as_int) == zero
    assert _error(lambda: parse_tag("0")).code == "NOT_A_TAG"


def test_tag_is_frozen_orderable_and_hashable() -> None:
    tag = Tag(0x0010, 0x0010)
    with pytest.raises(FrozenInstanceError):
        cast("Any", tag).group = 0x0011
    ordered = [Tag(0x0008, 0x9999), Tag(0x0010, 0x0001), Tag(0x0010, 0x0002), Tag(0x7FE0, 0x0010)]
    assert ordered == sorted(reversed(ordered))
    assert len(set(ordered + [Tag(0x0010, 0x0001)])) == 4
    assert tag == Tag(0x0010, 0x0010)
    assert tag != Tag(0x0010, 0x0011)
    assert tag != (0x0010, 0x0010)


@pytest.mark.parametrize(
    ("group", "element"),
    [
        (0x10000, 0),
        (0, 0x10000),
        (0x7FE00010, 0),
        (-1, 0),
        (0, -1),
        (True, 0),
        (0, False),
        ("0010", "0010"),
        (1.0, 0),
        (None, 0),
    ],
)
def test_tag_constructor_rejects_values_outside_uint16(group: Any, element: Any) -> None:
    error = _error(lambda: Tag(group, element))
    assert error.code == TagErrorCode.OUT_OF_RANGE


@pytest.mark.parametrize(
    "value",
    [True, "00100010", None, 1048608.0, -1, 2**32],
)
def test_from_int_rejects_invalid_packed_values(value: Any) -> None:
    with pytest.raises(TagParseError):
        Tag.from_int(value)


def test_from_int_codes() -> None:
    assert _error(lambda: Tag.from_int(True)).code == "NOT_A_TAG"
    assert _error(lambda: Tag.from_int(-1)).code == "OUT_OF_RANGE"
    assert _error(lambda: Tag.from_int(2**32)).code == "OUT_OF_RANGE"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("PatientName", True),
        ("patientname", True),
        ("A", True),
        ("Modality2", True),
        ("x", True),
        ("Patient's Name", False),
        ("0010", False),
        ("", False),
        ("_X", False),
        ("A B", False),
        ("A-B", False),
        ("A.B", False),
        ("(0010,0010)", False),
        (" PatientName ", False),
    ],
)
def test_looks_like_keyword(text: str, expected: bool) -> None:
    assert looks_like_keyword(text) is expected


def test_looks_like_keyword_rejects_non_strings() -> None:
    values: tuple[Any, ...] = (None, 5, 1.5, b"PatientName", ["PatientName"])
    for value in values:
        assert looks_like_keyword(value) is False


CLASS_CASES = [
    (0x0000, 0x0000, "COMMAND"),
    (0x0000, 0x0110, "COMMAND"),
    (0x0002, 0x0000, "FILE_META"),
    (0x0002, 0x0010, "FILE_META"),
    (0xFFFE, 0xE000, "DELIMITER"),
    (0xFFFE, 0xE00D, "DELIMITER"),
    (0xFFFE, 0xE0DD, "DELIMITER"),
    (0x0009, 0x0001, "PRIVATE"),
    (0x0001, 0x0000, "PRIVATE"),
    (0x000B, 0x0010, "PRIVATE"),
    (0x7FED, 0x0010, "PRIVATE"),
    (0xFFFD, 0x0001, "PRIVATE"),
    (0x0004, 0x0000, "GROUP_LENGTH"),
    (0x0008, 0x0000, "GROUP_LENGTH"),
    (0x7FE0, 0x0000, "GROUP_LENGTH"),
    (0x0008, 0x0020, "STANDARD"),
    (0x7FE0, 0x0010, "STANDARD"),
    (0xFFFC, 0x0001, "STANDARD"),
    (0xFFFF, 0xFFFF, "PRIVATE"),
]


@pytest.mark.parametrize(("group", "element", "expected"), CLASS_CASES, ids=repr)
def test_classify_tag(group: int, element: int, expected: str) -> None:
    assert classify_tag(Tag(group, element)) is TagClass[expected]


def test_packed_integer_is_a_decimal_uint32() -> None:
    """1048592 = 0x00100010 is (0010,0010); the earlier plan example 1048608 is (0010,0020)."""
    assert parse_tag(1048608) == Tag(0x0010, 0x0020)
    assert parse_tag("00100020") == parse_tag("0010,0020") == parse_tag(1048608)
    assert Tag(0x0010, 0x0010).as_int == 1048592
    assert parse_tag(1048592) == parse_tag("1048592") == Tag(0x0010, 0x0010)
    assert parse_tag(10000010) == Tag(0x0098, 0x968A)
    assert parse_tag("10000010") == Tag(0x1000, 0x0010)


def test_decimal_string_fallback_is_limited_to_5_7_or_9_10_digits() -> None:
    assert parse_tag("10000") == Tag(0x0000, 0x2710)
    assert parse_tag("100000000") == Tag(0x05F5, 0xE100)
    assert parse_tag("0000001000") == Tag(0x0000, 0x03E8)
    assert parse_tag("4294967295") == Tag(0xFFFF, 0xFFFF)
    assert _error(lambda: parse_tag("1000")).code == TagErrorCode.NOT_A_TAG
    assert _error(lambda: parse_tag("00000001000")).code == TagErrorCode.NOT_A_TAG
    assert _error(lambda: parse_tag("4294967296")).code == TagErrorCode.OUT_OF_RANGE
    assert _error(lambda: parse_tag("0000004294967296")).code == TagErrorCode.OUT_OF_RANGE


def test_tag_class_values_are_stable_and_ordered() -> None:
    assert [member.value for member in TagClass] == [
        "command",
        "file_meta",
        "delimiter",
        "private",
        "group_length",
        "standard",
    ]
    assert TagClass("private") is TagClass.PRIVATE
    assert TagClass.PRIVATE == "private"
    assert f"{TagClass.PRIVATE}" == "private"


def test_tag_class_citations_match_the_plan() -> None:
    assert TagClass.COMMAND.citation == "PS3.7"
    assert TagClass.FILE_META.citation == "PS3.10 §7"
    assert TagClass.DELIMITER.citation == "PS3.5 §7.5"
    assert TagClass.PRIVATE.citation == "PS3.5 §7.8 / PS3.6 §5.8"
    assert TagClass.GROUP_LENGTH.citation == ""
    assert TagClass.STANDARD.citation == ""
    assert (TagClass.PRIVATE.part, TagClass.PRIVATE.section_label) == ("PS3.5", "7.8")
    assert (TagClass.FILE_META.part, TagClass.FILE_META.section_label) == ("PS3.10", "7")
    assert (TagClass.COMMAND.part, TagClass.COMMAND.section_label) == ("PS3.7", "")
    assert TagClass.PRIVATE.citations == (("PS3.5", "7.8"), ("PS3.6", "5.8"))
    assert TagClass.GROUP_LENGTH.part is None
    assert TagClass.GROUP_LENGTH.section_label == ""


def test_tag_class_describe() -> None:
    for member in TagClass:
        assert member.description
        if member.citation:
            assert member.describe() == f"{member.description} ({member.citation})"
        else:
            assert member.describe() == member.description
    assert "PS3.5 §7.8 / PS3.6 §5.8" in TagClass.PRIVATE.describe()


FIND_TAGS_CASES = [
    (
        "Patient's Name (0010,0010) and Pixel Data (7fe0,0010).",
        [Tag(0x0010, 0x0010), Tag(0x7FE0, 0x0010)],
    ),
    ("tags 0010,0010 and 0020,0000 here", [Tag(0x0010, 0x0010), Tag(0x0020, 0x0000)]),
    ("0010,0010,0020,0000", [Tag(0x0010, 0x0010), Tag(0x0020, 0x0000)]),
    ("(0x0010,0x0010) 0x7fe0,0010", [Tag(0x0010, 0x0010), Tag(0x7FE0, 0x0010)]),
    ("(0010, 0010)", [Tag(0x0010, 0x0010)]),
    ("7FE0,0010 (0010,0010) 7fe0,0010", [Tag(0x7FE0, 0x0010), Tag(0x0010, 0x0010)]),
    ("(0010,0010) (0010,0010) (0020,0000)", [Tag(0x0010, 0x0010), Tag(0x0020, 0x0000)]),
    ("0010,0010.", [Tag(0x0010, 0x0010)]),
    ("(0010,0010", [Tag(0x0010, 0x0010)]),
    ("(0008,0020)\n(0008,0030)", [Tag(0x0008, 0x0020), Tag(0x0008, 0x0030)]),
    ("value 00100010", []),
    ("id 0x7fe00010", []),
    ("10,10 and (00110,0010) and 12345,0010", []),
    ("a00100010 00100010b x0010,0010", []),
    ("no tags here", []),
    ("", []),
]


@pytest.mark.parametrize(("text", "expected"), FIND_TAGS_CASES, ids=repr)
def test_find_tags_defaults_to_parenthesized_and_bare_pairs(text: str, expected: list[Tag]) -> None:
    assert find_tags(text) == expected


def test_find_tags_optionally_accepts_standalone_hex8_tokens() -> None:
    assert find_tags("value 00100010", allow_bare_hex8=True) == [Tag(0x0010, 0x0010)]
    assert find_tags("id 0x7fe00010", allow_bare_hex8=True) == [Tag(0x7FE0, 0x0010)]
    assert find_tags("date 20241231", allow_bare_hex8=True) == [Tag(0x2024, 0x1231)]
    assert find_tags("a00100010 00100010b", allow_bare_hex8=True) == []
    assert find_tags("(0010,0010) 00100010 7fe00010 (7FE0,0010)", allow_bare_hex8=True) == [
        Tag(0x0010, 0x0010),
        Tag(0x7FE0, 0x0010),
    ]
    assert find_tags("00100010 1234567", allow_bare_hex8=True) == [Tag(0x0010, 0x0010)]


def test_exported_patterns_expose_their_groups() -> None:
    assert TAG_PATTERN.findall("(0010,0010) 7fe0,0010") == [("0010", "0010"), ("7fe0", "0010")]
    assert TAG_PATTERN.search("10,10") is None
    assert HEX8_PATTERN.findall("00100010 0x7fe00010 1234567") == ["00100010", "0x7fe00010"]
    match = TAG_PATTERN.search("see (0x0010,0x0010)")
    assert match is not None and (match.group("group"), match.group("element")) == (
        "0x0010",
        "0x0010",
    )


def test_package_exports_the_public_api() -> None:
    assert domain.parse_tag is parse_tag
    assert domain.Tag is Tag is tags.Tag
    assert domain.TagParseError is TagParseError
    assert domain.TagClass is TagClass
    assert domain.find_tags is find_tags
    assert domain.looks_like_keyword is looks_like_keyword
    assert domain.classify_tag is classify_tag
    for name in domain.__all__:
        assert getattr(domain, name) is not None


def test_tag_errors_survive_copy_and_pickle() -> None:
    error = TagParseError(TagErrorCode.OUT_OF_RANGE, "message", "value")
    for clone in (copy.copy(error), copy.deepcopy(error), pickle.loads(pickle.dumps(error))):
        assert type(clone) is TagParseError
        assert clone.code is TagErrorCode.OUT_OF_RANGE
        assert (clone.message, clone.value) == ("message", "value")
        assert str(clone) == "message"
        assert clone.args == ("message",)


PURE_IMPORT_ROOTS = {"__future__", "re", "dataclasses", "enum", "typing", "collections", "types"}
"""Top-level modules the domain package may import: pure computation only."""

PURE_PROJECT_IMPORTS = {"dicom_docs_mcp.constants"}
"""Project modules the domain package may import besides its own."""

FORBIDDEN_CALLS = {
    "print",
    "open",
    "input",
    "breakpoint",
    "eval",
    "exec",
    "compile",
    "__import__",
    "globals",
    "locals",
    "vars",
}
"""Functions that write to a stream, open a file, or execute and expose code."""

FORBIDDEN_METHODS = {
    "open",
    "read",
    "write",
    "read_text",
    "read_bytes",
    "write_text",
    "write_bytes",
    "readline",
    "readlines",
    "writelines",
    "mkdir",
    "unlink",
    "rmdir",
    "rename",
    "iterdir",
    "rglob",
    "connect",
    "getLogger",
    "basicConfig",
    "import_module",
}
"""Method names that exist only on files, paths, connections, loggers and importers."""

FORBIDDEN_NAMES = {"__builtins__", "__import__", "__loader__", "__spec__"}
"""Names that give indirect access to imports and the module machinery."""

IMMUTABLE_CALLS = {"MappingProxyType", "tuple", "frozenset"}
"""Calls whose result is immutable whatever their arguments are."""


def _called_name(func: ast.expr) -> str:
    """Return the bare or attribute name of the callee ``func``, or ``""``."""
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return ""


def _is_re_compile(func: ast.expr) -> bool:
    """Return True only for ``re.compile``, which yields an immutable pattern."""
    return (
        isinstance(func, ast.Attribute)
        and func.attr == "compile"
        and isinstance(func.value, ast.Name)
        and func.value.id == "re"
    )


def _forbidden_call(node: ast.Call) -> str:
    """Return the callee's name when ``node`` does I/O, logging or code execution, else ``""``."""
    func = node.func
    if isinstance(func, ast.Name):
        return func.id if func.id in FORBIDDEN_CALLS else ""
    if isinstance(func, ast.Attribute):
        if _is_re_compile(func):
            return ""
        return func.attr if func.attr in FORBIDDEN_CALLS | FORBIDDEN_METHODS else ""
    return ""


def _import_paths(tree: ast.Module) -> list[tuple[str, int]]:
    """Return ``(dotted path, relative level)`` of every import of ``tree``."""
    paths: list[tuple[str, int]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            paths += [(alias.name, 0) for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            paths.append((node.module or "", node.level))
    return paths


def _scope_statements(stmts: list[ast.stmt]) -> Iterator[ast.stmt]:
    """Yield the statements of a module or class scope, descending into control flow only."""
    for stmt in stmts:
        yield stmt
        if isinstance(stmt, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
            continue
        for child in ast.iter_child_nodes(stmt):
            if isinstance(child, ast.stmt):
                yield from _scope_statements([child])
            elif isinstance(child, ast.ExceptHandler):
                yield from _scope_statements(child.body)


def _is_immutable(node: ast.expr) -> bool:
    """Return True when ``node`` can only evaluate to an immutable value."""
    if isinstance(node, ast.Constant | ast.Name | ast.Attribute | ast.Compare):
        return True
    if isinstance(node, ast.Tuple):
        return all(_is_immutable(item) for item in node.elts)
    if isinstance(node, ast.Call):
        return _called_name(node.func) in IMMUTABLE_CALLS or _is_re_compile(node.func)
    if isinstance(node, ast.UnaryOp):
        return _is_immutable(node.operand)
    if isinstance(node, ast.Subscript):
        return _is_immutable(node.value)
    if isinstance(node, ast.IfExp):
        return _is_immutable(node.body) and _is_immutable(node.orelse)
    if isinstance(node, ast.BoolOp):
        return all(_is_immutable(value) for value in node.values)
    if isinstance(node, ast.BinOp):
        return _is_immutable(node.left) and _is_immutable(node.right)
    if isinstance(node, ast.JoinedStr):
        return True
    return False


def _state_problems(stmts: list[ast.stmt], where: str) -> list[str]:
    """Return one message per statement of a module or class scope that creates mutable state."""
    problems: list[str] = []
    for stmt in _scope_statements(stmts):
        if isinstance(stmt, ast.AugAssign):
            problems.append(f"{where}:{stmt.lineno} augmented assignment {ast.unparse(stmt)}")
            continue
        if isinstance(stmt, ast.Assign):
            targets = stmt.targets
            value = stmt.value
        elif isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
            targets = [stmt.target]
            value = stmt.value
        else:
            continue
        if any(isinstance(target, ast.Name) and target.id == "__all__" for target in targets):
            continue
        if not all(isinstance(target, ast.Name) for target in targets):
            problems.append(f"{where}:{stmt.lineno} assignment to a part of an object")
        elif not _is_immutable(value):
            problems.append(f"{where}:{stmt.lineno} mutable value {ast.unparse(stmt)}")
    return problems


def _has_future_annotations(tree: ast.Module) -> bool:
    """Return True when the module starts with ``from __future__ import annotations``."""
    return any(
        isinstance(node, ast.ImportFrom)
        and node.module == "__future__"
        and "annotations" in [alias.name for alias in node.names]
        for node in tree.body
    )


def _purity_problems(tree: ast.Module, where: str) -> list[str]:
    """Return one message per import, call or statement through which a module is impure."""
    problems: list[str] = []
    for path, level in _import_paths(tree):
        allowed = level == 1 or (
            level == 0 and (path.split(".")[0] in PURE_IMPORT_ROOTS or path in PURE_PROJECT_IMPORTS)
        )
        if not allowed:
            problems.append(f"{where}: import of {'.' * level}{path}")
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            callee = _forbidden_call(node)
            if callee:
                problems.append(f"{where}:{node.lineno} call of {callee}()")
        elif isinstance(node, ast.Name) and node.id in FORBIDDEN_NAMES:
            problems.append(f"{where}:{node.lineno} use of {node.id}")
        elif isinstance(node, ast.Global | ast.Nonlocal):
            problems.append(f"{where}:{node.lineno} {type(node).__name__.lower()} statement")
    problems += _state_problems(tree.body, where)
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef):
            problems += _state_problems(node.body, f"{where}:{node.lineno}")
    if not _has_future_annotations(tree):
        problems.append(f"{where}: missing 'from __future__ import annotations'")
    return problems


DOMAIN_MODULES = {
    path.relative_to(PACKAGE_DIR).as_posix(): ast.parse(path.read_text(encoding="utf-8"))
    for path in sorted(PACKAGE_DIR.rglob("*.py"))
}


def test_purity_check_sees_the_whole_domain_package() -> None:
    assert {"__init__.py", "tags.py", "uids.py", "parts.py"} <= set(DOMAIN_MODULES)


@pytest.mark.parametrize("module", sorted(DOMAIN_MODULES))
def test_domain_modules_are_pure(module: str) -> None:
    assert _purity_problems(DOMAIN_MODULES[module], module) == []


IMPURE_SOURCES = [
    ("import os", "import of os"),
    ("import logging", "import of logging"),
    ("from pathlib import Path", "import of pathlib"),
    ("from dicom_docs_mcp.index import reader", "import of dicom_docs_mcp.index"),
    ("from ..constants import PARTS", "import of ..constants"),
    ("import dicom_docs_mcp.constants, sys", "import of sys"),
    ("X = []", "mutable value X = []"),
    ("X: dict[str, int] = {}", "mutable value"),
    ("X = set()", "mutable value"),
    ("X = [re.compile('a')]", "mutable value"),
    ("X = {i: i for i in range(3)}", "mutable value"),
    ("X = sorted([3, 1])", "mutable value"),
    ("X = make_mutable()", "mutable value"),
    ("COUNT = 0\nCOUNT += 1", "augmented assignment"),
    ("X = [1]\nX[0] = 2", "part of an object"),
    ("X = C()\nX.attr = 1", "part of an object"),
    ("if True:\n    X = []", "mutable value"),
    ("try:\n    X = []\nexcept ImportError:\n    pass", "mutable value"),
    ("class C:\n    NAMES = ['a']", "mutable value"),
    ("def f() -> None:\n    global X", "global statement"),
    ("def f() -> None:\n    def g() -> None:\n        nonlocal y", "nonlocal statement"),
    ("print('x')", "call of print()"),
    ("open('x')", "call of open()"),
    ("path.open('x')", "call of open()"),
    ("path.read_text()", "call of read_text()"),
    ("logging.getLogger('x')", "call of getLogger()"),
    ("eval('1')", "call of eval()"),
    ("compile('1', 'x', 'eval')", "call of compile()"),
    ("other.compile('x')", "call of compile()"),
    ("__import__('os')", "call of __import__()"),
    ("__builtins__['open']", "use of __builtins__"),
]


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        (f"from __future__ import annotations\n{source}", expected)
        for source, expected in IMPURE_SOURCES
    ],
    ids=[source for source, _ in IMPURE_SOURCES],
)
def test_purity_check_names_every_violation(source: str, expected: str) -> None:
    problems = _purity_problems(ast.parse(source), "bad.py")
    assert len([problem for problem in problems if expected in problem]) == 1


def test_purity_check_reports_a_missing_future_import() -> None:
    assert _purity_problems(ast.parse("X = 1"), "bad.py") == [
        "bad.py: missing 'from __future__ import annotations'"
    ]


PURE_SOURCE = """
from __future__ import annotations

import re
from types import MappingProxyType
from typing import TYPE_CHECKING

from dicom_docs_mcp.constants import PARTS

X = (1, "a")
RE = re.compile("a")
M = MappingProxyType({part.id: part for part in PARTS})
LABEL = f"part {len(PARTS)}"


def f(items: list[str]) -> list[str]:
    result = []
    for item in items:
        result.append(item)
    return result


class C:
    NAMES = ("a", "b")

    def __init__(self) -> None:
        self.values: list[int] = []


if TYPE_CHECKING:
    ALIAS = PARTS
"""


def test_purity_check_accepts_a_pure_module() -> None:
    assert _purity_problems(ast.parse(PURE_SOURCE), "good.py") == []
    assert (
        _purity_problems(ast.parse("from __future__ import annotations\n__all__ = []"), "g") == []
    )
