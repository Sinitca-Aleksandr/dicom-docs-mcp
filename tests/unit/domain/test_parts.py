"""Unit tests of ``dicom_docs_mcp.domain.parts``: DICOM Part id parsing."""

from __future__ import annotations

import copy
import pickle
from collections.abc import Callable, Iterator
from typing import Any

import pytest

from dicom_docs_mcp.constants import PARTS
from dicom_docs_mcp.domain.parts import (
    PartErrorCode,
    PartParseError,
    is_part_id,
    parse_part,
    parse_parts,
    part_folder,
    part_number,
)

VALID_PARTS = [
    ("3", "PS3.03"),
    ("03", "PS3.03"),
    ("003", "PS3.03"),
    ("PS3.03", "PS3.03"),
    ("ps3.3", "PS3.03"),
    ("PS03", "PS3.03"),
    ("part03", "PS3.03"),
    ("PS3.03", "PS3.03"),
    ("Part3", "PS3.03"),
    ("1", "PS3.01"),
    ("22", "PS3.22"),
    ("PS3.22", "PS3.22"),
    ("PS3.003", "PS3.03"),
    (" PS3.06 ", "PS3.06"),
    ("\tpart10\n", "PS3.10"),
    ("RN", "RN"),
    ("rn", "RN"),
    ("Rn ", "RN"),
    ("releasenotes", "RN"),
    ("release-notes", "RN"),
    ("release_notes", "RN"),
    ("ReleaseNotes", "RN"),
    (" Release Notes ", "RN"),
]

NOT_A_PART = [
    "",
    "   ",
    "foo",
    "PS3",
    "PS3.",
    "part",
    "ps",
    "3a",
    "PS3.3.1",
    "3 parts",
    "PS 3",
    "part 03",
    "09x",
    "PS3.1000",
]
UNKNOWN_PART = [
    "PS3.09",
    "PS3.13",
    "24",
    "09",
    "13",
    "99",
    "ps3.9",
    "part9",
    "PS3.000",
    "PS3.100",
]


def _error(action: Callable[[], Any]) -> PartParseError:
    with pytest.raises(PartParseError) as info:
        action()
    return info.value


def _part_error(value: Any) -> PartParseError:
    with pytest.raises(PartParseError) as info:
        parse_part(value)
    return info.value


@pytest.mark.parametrize(("value", "expected"), VALID_PARTS, ids=repr)
def test_parse_part_accepts_every_notation(value: str, expected: str) -> None:
    assert parse_part(value) == expected


@pytest.mark.parametrize("value", NOT_A_PART, ids=repr)
def test_parse_part_rejects_strings_that_are_no_part_notation(value: str) -> None:
    error = _error(lambda: parse_part(value))
    assert error.code == PartErrorCode.NOT_A_PART
    assert isinstance(error, ValueError)
    assert error.value == value
    assert str(error) == error.message


@pytest.mark.parametrize("value", UNKNOWN_PART, ids=repr)
def test_parse_part_rejects_numbers_without_a_part(value: str) -> None:
    error = _error(lambda: parse_part(value))
    assert error.code == PartErrorCode.UNKNOWN_PART
    assert value in error.message


@pytest.mark.parametrize("value", [None, 3, 3.03, True, ["PS3.03"], b"PS3.03"], ids=repr)
def test_parse_part_rejects_non_strings(value: Any) -> None:
    error = _error(lambda: parse_part(value))
    assert error.code == PartErrorCode.NOT_A_PART
    assert type(value).__name__ in error.message


def test_every_error_code_is_declared() -> None:
    assert [code.value for code in PartErrorCode] == ["NOT_A_PART", "UNKNOWN_PART"]


def test_error_messages_list_the_valid_ids() -> None:
    catalog = [part.id for part in PARTS]
    assert "PS3.09" not in catalog and "PS3.13" not in catalog
    for value in ("24", "PS3.09", "", "foo", None):
        message = _part_error(value).message
        assert repr(value) in message
        listed = message.split("Valid part ids: ", 1)[1].split(" (also accepted", 1)[0]
        assert listed.split(", ") == catalog
        for notation in ("03", "ps3.3", "part03", "releasenotes"):
            assert notation in message
    assert "PS3.24" in _error(lambda: parse_part("24")).message


def test_error_messages_name_the_problem() -> None:
    assert "empty" in _error(lambda: parse_part(" ")).message
    assert "no part PS3.09" in _error(lambda: parse_part("PS3.09")).message
    assert "not a part" in _error(lambda: parse_part("foo")).message.lower()
    assert "str" in _part_error(None).message


def test_part_number_and_folder() -> None:
    assert part_number("PS3.03") == "03"
    assert part_number("3") == "03"
    assert part_number("PS3.10") == "10"
    assert part_number("ps3.22") == "22"
    assert part_folder("PS3.03") == "part03"
    assert part_folder("10") == "part10"
    assert part_folder("RN") == "releasenotes"
    assert part_folder("release-notes") == "releasenotes"
    for part in PARTS:
        if part.number is None:
            continue
        assert part_number(part.id) == part.folder.removeprefix("part")
    with pytest.raises(PartParseError):
        part_folder("PS3.09")


def test_part_number_of_the_release_notes_is_an_error() -> None:
    error = _error(lambda: part_number("RN"))
    assert error.code == PartErrorCode.NOT_A_PART
    assert "RN" in error.message


def test_part_number_of_an_unknown_part_is_an_error() -> None:
    error = _error(lambda: part_number("9"))
    assert error.code == PartErrorCode.UNKNOWN_PART


@pytest.mark.parametrize(("value", "expected"), [(v, True) for v, _ in VALID_PARTS])
def test_is_part_id_accepts_every_notation(value: str, expected: bool) -> None:
    assert is_part_id(value) is expected


@pytest.mark.parametrize(
    "value",
    [*NOT_A_PART, *UNKNOWN_PART, None, 3, ["PS3.03"]],
    ids=repr,
)
def test_is_part_id_rejects_everything_else(value: Any) -> None:
    assert is_part_id(value) is False


def test_parse_parts_accepts_a_single_value_or_any_iterable() -> None:
    assert parse_parts("3") == ["PS3.03"]
    assert parse_parts(["3", "PS3.03", "rn", "05", "RN", "part10"]) == [
        "PS3.03",
        "RN",
        "PS3.05",
        "PS3.10",
    ]
    assert parse_parts(()) == []
    assert parse_parts(iter(["PS3.03", "3"])) == ["PS3.03"]

    def gen() -> Iterator[str]:
        yield from ["6", "7"]

    assert parse_parts(gen()) == ["PS3.06", "PS3.07"]
    assert parse_parts(("PS3.16", "PS3.17", "16")) == ["PS3.16", "PS3.17"]


def test_parse_parts_errors_mention_the_offending_value() -> None:
    error = _error(lambda: parse_parts(["PS3.03", "PS3.09"]))
    assert error.code == PartErrorCode.UNKNOWN_PART
    assert "'PS3.09'" in error.message
    assert "'PS3.03'" not in error.message
    with_none: Any = ["PS3.03", None]
    error = _error(lambda: parse_parts(with_none))
    assert error.code == PartErrorCode.NOT_A_PART
    assert "None" in error.message
    error = _error(lambda: parse_parts(["PS3.03", ""]))
    assert error.code == PartErrorCode.NOT_A_PART
    assert "empty" in error.message


@pytest.mark.parametrize("values", [None, 3, 3.03, True], ids=repr)
def test_parse_parts_rejects_values_that_are_neither_a_string_nor_iterable(values: Any) -> None:
    error = _error(lambda: parse_parts(values))
    assert error.code == PartErrorCode.NOT_A_PART


def test_part_errors_survive_copy_and_pickle() -> None:
    error = PartParseError(PartErrorCode.UNKNOWN_PART, "message", "value")
    for clone in (copy.copy(error), copy.deepcopy(error), pickle.loads(pickle.dumps(error))):
        assert type(clone) is PartParseError
        assert clone.code is PartErrorCode.UNKNOWN_PART
        assert (clone.message, clone.value) == ("message", "value")
        assert str(clone) == "message"


def test_brief_notations_resolve_to_the_canonical_part() -> None:
    assert parse_part("PS03") == "PS3.03"
    assert parse_part("rn") == "RN"
    assert part_number("PS03") == "03"
    assert part_folder("ps3.3") == "part03"
    assert _part_error("PS3.09").code == PartErrorCode.UNKNOWN_PART
