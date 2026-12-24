"""Unit tests of ``dicom_docs_mcp.domain.tags``: tag parsing, classification and tag search.

The tables follow §5.8 of the plan: every valid row and every error row is a case, plus the
boundary values decided for It1 (booleans, 0, 0xFFFFFFFF, groups above 0xFFFF) and inputs beyond
CPython's 4300-digit limit for the conversion between integers and text.
"""

from __future__ import annotations

import copy
import pickle
import sys
from collections.abc import Callable
from dataclasses import FrozenInstanceError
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

MAX_SAFE_MESSAGE_LENGTH = 700
"""Error messages echo at most 80 characters of the input, followed by the fixed format list."""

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
    pytest.param("0" * 5000 + "1048592", "NOT_A_TAG", id="5000-leading-zeros"),
    pytest.param("0" * 5000, "NOT_A_TAG", id="5000-zeros"),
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
    pytest.param("1" * 5000, "OUT_OF_RANGE", id="5000-digit-number"),
    pytest.param("9" * 4299 + "1", "OUT_OF_RANGE", id="4300-digit-number"),
    pytest.param("0" * 5000 + "4294967296", "OUT_OF_RANGE", id="zero-padded-out-of-range"),
]

HUGE_INPUTS = [
    pytest.param("1" * 5000, "OUT_OF_RANGE", id="5000-digit-number"),
    pytest.param("9" * 4299 + "1", "OUT_OF_RANGE", id="4300-digit-number"),
    pytest.param("0" * 5000 + "1048592", "NOT_A_TAG", id="5000-leading-zeros"),
    pytest.param("0" * 5000, "NOT_A_TAG", id="5000-zeros"),
    pytest.param("0" * 5000 + "4294967296", "OUT_OF_RANGE", id="zero-padded-out-of-range"),
    pytest.param("0x" + "1" * 5000, "NOT_A_TAG", id="5000-hex-digits-after-0x"),
    pytest.param("1" * 5000 + ",0010", "OUT_OF_RANGE", id="5000-digit-group"),
    pytest.param("1" * 5000 + ",00g0", "NOT_A_TAG", id="5000-digit-separated"),
    pytest.param(10**5000, "OUT_OF_RANGE", id="5001-digit-integer"),
    pytest.param(-(10**5000), "OUT_OF_RANGE", id="negative-huge-integer"),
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


@pytest.mark.parametrize(("value", "code"), HUGE_INPUTS)
def test_inputs_beyond_the_int_conversion_limit_raise_typed_errors(
    value: Any, code: TagErrorCode
) -> None:
    """CPython converts at most 4300 digits between an integer and text; no error path may try."""
    error = _error(lambda: parse_tag(value))
    assert type(error) is TagParseError
    assert error.code == code
    assert error.value == value
    assert len(error.message) < MAX_SAFE_MESSAGE_LENGTH
    assert SUPPORTED_TAG_FORMATS in error.message


def test_decimal_strings_are_judged_by_digit_count_before_any_conversion() -> None:
    """With the conversion limit at its minimum, converting a whole long string would raise."""
    limit = sys.get_int_max_str_digits()
    sys.set_int_max_str_digits(640)
    try:
        for value, code in [
            ("1" * 700, "OUT_OF_RANGE"),
            ("0" * 700 + "4294967296", "OUT_OF_RANGE"),
            ("0" * 700 + "1048592", "NOT_A_TAG"),
            ("0" * 700, "NOT_A_TAG"),
        ]:
            with pytest.raises(TagParseError) as info:
                parse_tag(value)
            assert info.value.code == code, value[:20]
    finally:
        sys.set_int_max_str_digits(limit)


def test_tag_constructor_error_messages_are_bounded() -> None:
    error = _error(lambda: Tag(10**5000, 0))
    assert error.code == TagErrorCode.OUT_OF_RANGE
    assert error.value == (10**5000, 0)
    assert len(error.message) < MAX_SAFE_MESSAGE_LENGTH
    assert SUPPORTED_TAG_FORMATS in error.message
    assert len(_error(lambda: Tag.from_int(10**5000)).message) < MAX_SAFE_MESSAGE_LENGTH


def test_supported_formats_state_the_decimal_rule() -> None:
    for part in (
        "(0010,0010)",
        "0010,0010",
        "0x00100010",
        "00100010",
        '"1048592"',
        "5-7",
        "9-10",
        "decimal",
        "8 digits are hexadecimal",
        "1-4 digits are too short",
    ):
        assert part in SUPPORTED_TAG_FORMATS
    assert "1048608" not in SUPPORTED_TAG_FORMATS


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
        pytest.param(10**5000, 0, id="huge-group"),
        pytest.param(0, -(10**5000), id="huge-negative-element"),
    ],
)
def test_tag_constructor_rejects_values_outside_uint16(group: Any, element: Any) -> None:
    error = _error(lambda: Tag(group, element))
    assert error.code == TagErrorCode.OUT_OF_RANGE
    assert error.value == (group, element)
    assert SUPPORTED_TAG_FORMATS in error.message


@pytest.mark.parametrize(
    ("group", "element"),
    [
        (True, 0),
        (0, False),
        ("0010", "0010"),
        (1.0, 0),
        (None, 0),
        ([16], 0),
    ],
    ids=repr,
)
def test_tag_constructor_rejects_parts_that_are_no_integers(group: Any, element: Any) -> None:
    error = _error(lambda: Tag(group, element))
    assert error.code == TagErrorCode.NOT_A_TAG
    assert error.value == (group, element)
    assert SUPPORTED_TAG_FORMATS in error.message


def test_tag_constructor_names_the_offending_part() -> None:
    nothing: Any = None
    assert "the group" in _error(lambda: Tag(True, 0)).message
    assert "the element" in _error(lambda: Tag(16, nothing)).message
    assert "the element" in _error(lambda: Tag(16, 0x10000)).message
    assert "boolean" in _error(lambda: Tag(16, False)).message


@pytest.mark.parametrize(
    "value",
    [True, "00100010", None, 1048608.0, -1, 2**32, pytest.param(10**5000, id="huge-integer")],
)
def test_from_int_rejects_invalid_packed_values(value: Any) -> None:
    error = _error(lambda: Tag.from_int(value))
    assert SUPPORTED_TAG_FORMATS in error.message
    assert len(error.message) < MAX_SAFE_MESSAGE_LENGTH


def test_from_int_codes() -> None:
    text: Any = "00100010"
    assert _error(lambda: Tag.from_int(True)).code == "NOT_A_TAG"
    assert _error(lambda: Tag.from_int(text)).code == "NOT_A_TAG"
    assert _error(lambda: Tag.from_int(-1)).code == "OUT_OF_RANGE"
    assert _error(lambda: Tag.from_int(2**32)).code == "OUT_OF_RANGE"
    assert _error(lambda: Tag.from_int(10**5000)).code == "OUT_OF_RANGE"
    assert "an integer is required" in _error(lambda: Tag.from_int(text)).message


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("PatientName", True),
        ("patientname", True),
        ("A", True),
        ("Modality2", True),
        ("x", True),
        (" PatientName ", True),
        ("\tPatientName\n", True),
        ("Patient's Name", False),
        ("0010", False),
        ("", False),
        (" _X ", False),
        ("A B", False),
        ("A-B", False),
        ("A.B", False),
        ("(0010,0010)", False),
    ],
)
def test_looks_like_keyword(text: str, expected: bool) -> None:
    assert looks_like_keyword(text) is expected


def test_looks_like_keyword_agrees_with_the_parse_error() -> None:
    """What ``parse_tag`` reports as a keyword is what ``looks_like_keyword`` recognizes."""
    for text in ("PatientName", " PatientName ", "\nPatientName\t", "patientname"):
        with pytest.raises(TagParseError) as info:
            parse_tag(text)
        assert "keyword" in info.value.message
        assert looks_like_keyword(text) is True
    for text in ("0010", "Patient's Name", "(0010,0010)", "1234,5678"):
        assert looks_like_keyword(text) is False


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
    ("(0x0010,0x0010) 0x7fe0,0010", [Tag(0x0010, 0x0010), Tag(0x7FE0, 0x0010)]),
    ("(0010, 0010)", [Tag(0x0010, 0x0010)]),
    ("7FE0,0010 (0010,0010) 7fe0,0010", [Tag(0x7FE0, 0x0010), Tag(0x0010, 0x0010)]),
    ("(0010,0010) (0010,0010) (0020,0000)", [Tag(0x0010, 0x0010), Tag(0x0020, 0x0000)]),
    ("(0008,0020)\n(0008,0030)", [Tag(0x0008, 0x0020), Tag(0x0008, 0x0030)]),
    ("value 00100010", []),
    ("id 0x7fe00010", []),
    ("10,10 and (00110,0010) and 12345,0010", []),
    ("a00100010 00100010b x0010,0010", []),
    ("no tags here", []),
    ("", []),
    # a pair in matching brackets is always a tag mention
    ("(0010,0010)", [Tag(0x0010, 0x0010)]),
    ("[7fe0,0010] and {0020,0000}", [Tag(0x7FE0, 0x0010), Tag(0x0020, 0x0000)]),
    ("( 0010 , 0010 )", [Tag(0x0010, 0x0010)]),
    ("(2019,2020)", [Tag(0x2019, 0x2020)]),
    ("tag(0010,0010) and (0010,0010)x", [Tag(0x0010, 0x0010)]),
    ("((0010,0010))", [Tag(0x0010, 0x0010)]),
    ("(0x0010,0x0010)", [Tag(0x0010, 0x0010)]),
    ("( 0x0010 , 0010 )", [Tag(0x0010, 0x0010)]),
    # a bare pair counts only with a 0x prefix or a hex letter in one of its groups
    ("see 7fe0,0010", [Tag(0x7FE0, 0x0010)]),
    ("0010,00a0", [Tag(0x0010, 0x00A0)]),
    ("0x0010,0010 and 0010,0x0010", [Tag(0x0010, 0x0010)]),
    ("(7fe0,0010 is unclosed but hexadecimal", [Tag(0x7FE0, 0x0010)]),
    # two 4-digit numbers in prose and bare digit-only pairs are no tag mentions
    ("since 2019, 2020", []),
    ("tags 0010,0010 and 0020,0000 here", []),
    ("0010,0010", []),
    ("0010,0010.", []),
    ("0010,0010,0020,0000", []),
    ("(0010,0010", []),
    ("0010,0010)", []),
    ("(0010,0010]", []),
    ("since 2019, 2020 and (0008,0020)", [Tag(0x0008, 0x0020)]),
    ("001a,0010,001b", [Tag(0x001A, 0x0010)]),
]


@pytest.mark.parametrize(("text", "expected"), FIND_TAGS_CASES, ids=repr)
def test_find_tags_takes_bracketed_pairs_and_unambiguous_bare_pairs(
    text: str, expected: list[Tag]
) -> None:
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
    mentions = [
        (match.group("group"), match.group("element"))
        for match in TAG_PATTERN.finditer("(0010,0010) 7fe0,0010")
    ]
    assert mentions == [("0010", "0010"), ("7fe0", "0010")]
    bracketed = TAG_PATTERN.search("( 0010 , 0010 )")
    assert bracketed is not None
    assert (bracketed.group("open"), bracketed.group("close")) == ("( ", ")")
    bare = TAG_PATTERN.search("see 0x7fe0,0010 here")
    assert bare is not None and (bare.group("open"), bare.group("close")) == (None, None)
    assert TAG_PATTERN.search("10,10") is None
    assert HEX8_PATTERN.findall("00100010 0x7fe00010 1234567") == ["00100010", "0x7fe00010"]
    match = TAG_PATTERN.search("see (0x0010,0x0010)")
    assert match is not None and (match.group("group"), match.group("element")) == (
        "0x0010",
        "0x0010",
    )


def test_raw_tag_pattern_leaves_the_bare_pair_decision_to_find_tags() -> None:
    """``TAG_PATTERN`` finds every pair; only :func:`find_tags` applies the bare-pair rule."""
    assert TAG_PATTERN.search("since 2019, 2020") is not None
    assert find_tags("since 2019, 2020") == []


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
