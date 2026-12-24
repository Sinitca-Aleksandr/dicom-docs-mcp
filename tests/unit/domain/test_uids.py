"""Unit tests of ``dicom_docs_mcp.domain.uids``: DICOM UID parsing and recognition."""

from __future__ import annotations

import copy
import pickle
from collections.abc import Callable
from typing import Any

import pytest

from dicom_docs_mcp.domain.uids import (
    UidErrorCode,
    UidParseError,
    is_uid,
    looks_like_uid,
    parse_uid,
)

CT_IMAGE_STORAGE = "1.2.840.10008.1.2.1"
UID_64 = "12" + ".1" * 31
UID_65 = "123" + ".1" * 31

VALID_UIDS = [
    (CT_IMAGE_STORAGE, CT_IMAGE_STORAGE),
    ("1.2.840.10008.1.2.4.59", "1.2.840.10008.1.2.4.59"),
    ("1", "1"),
    ("0", "0"),
    ("  1.2.3  ", "1.2.3"),
    ("\t1.2.3\n", "1.2.3"),
    ("1.2.3/", "1.2.3"),
    (" 1.2.3 / ", "1.2.3"),
    ("urn:oid:" + CT_IMAGE_STORAGE, CT_IMAGE_STORAGE),
    ("urn:oid:" + CT_IMAGE_STORAGE + "/", CT_IMAGE_STORAGE),
    ("URN:OID:1.2.3", "1.2.3"),
    (" urn:oid:1.2.3 ", "1.2.3"),
    ("urn:oid:1.2.3/", "1.2.3"),
    ("urn:oid:1.2.3 / ", "1.2.3"),
    ("urn:oid: 1.2.3", "1.2.3"),
    (UID_64, UID_64),
]

INVALID_UIDS = [
    ("", "NOT_A_UID"),
    ("   ", "NOT_A_UID"),
    ("urn:oid:", "NOT_A_UID"),
    ("/", "NOT_A_UID"),
    (".", "NOT_A_UID"),
    ("..", "NOT_A_UID"),
    ("1.", "NOT_A_UID"),
    (".1", "NOT_A_UID"),
    ("1.2..3", "NOT_A_UID"),
    ("1.2.840.", "NOT_A_UID"),
    ("1.2.3.4..", "NOT_A_UID"),
    ("urn:oid:1..2", "NOT_A_UID"),
    ("1.2.3//", "NOT_A_UID"),
    ("/1.2.3", "NOT_A_UID"),
    ("a.b", "NOT_A_UID"),
    ("1.2.3a", "NOT_A_UID"),
    ("1,2", "NOT_A_UID"),
    ("1. 2", "NOT_A_UID"),
    ("1 .2", "NOT_A_UID"),
    ("+1.2.3", "NOT_A_UID"),
    ("-1.2.3", "NOT_A_UID"),
    ("1.2.3.", "NOT_A_UID"),
    ("oid:1.2.3", "NOT_A_UID"),
    ("urn:oid:1.2.3:", "NOT_A_UID"),
    ("\uff11.\uff12", "NOT_A_UID"),
    ("1.\u200b2", "NOT_A_UID"),
    (UID_65, "TOO_LONG"),
    ("urn:oid:" + UID_65, "TOO_LONG"),
    (None, "NOT_A_UID"),
    (123, "NOT_A_UID"),
    (1.2, "NOT_A_UID"),
    ([CT_IMAGE_STORAGE], "NOT_A_UID"),
]


def _error(action: Callable[[], Any]) -> UidParseError:
    with pytest.raises(UidParseError) as info:
        action()
    return info.value


@pytest.mark.parametrize(("value", "expected"), VALID_UIDS, ids=repr)
def test_parse_uid_normalizes_valid_uids(value: str, expected: str) -> None:
    assert parse_uid(value) == expected


@pytest.mark.parametrize(("value", "code"), INVALID_UIDS, ids=repr)
def test_parse_uid_rejects_invalid_uids(value: Any, code: str) -> None:
    error = _error(lambda: parse_uid(value))
    assert error.code == code
    assert isinstance(error, ValueError)
    assert error.value == value
    assert str(error) == error.message


def test_every_error_code_is_declared() -> None:
    assert [code.value for code in UidErrorCode] == ["NOT_A_UID", "TOO_LONG"]


@pytest.mark.parametrize(("value", "code"), INVALID_UIDS, ids=repr)
def test_uid_error_message_echoes_the_input_and_states_the_rule(value: Any, code: str) -> None:
    message = _error(lambda: parse_uid(value)).message
    assert repr(value) in message
    assert "64" in message
    assert "1.2.840.10008.1.2.1" in message


def test_uid_error_messages_name_the_problem() -> None:
    assert "empty" in _error(lambda: parse_uid("")).message
    assert "non-empty" in _error(lambda: parse_uid("1..2")).message
    assert "only digits and dots" in _error(lambda: parse_uid("1,2")).message
    assert "65 characters" in _error(lambda: parse_uid(UID_65)).message
    number: Any = 123
    assert "int" in _error(lambda: parse_uid(number)).message


@pytest.mark.parametrize(("value", "expected"), VALID_UIDS, ids=repr)
def test_is_uid_accepts_valid_uids(value: str, expected: str) -> None:
    assert is_uid(value) is True


@pytest.mark.parametrize(("value", "code"), INVALID_UIDS, ids=repr)
def test_is_uid_rejects_invalid_uids(value: Any, code: str) -> None:
    assert is_uid(value) is False


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (CT_IMAGE_STORAGE, True),
        ("1", True),
        ("1.2.840", True),
        ("urn:oid:1.2", True),
        ("URN:OID:1.2", True),
        ("urn:oid: 1.2.3", True),
        (" 1.2.3/ ", True),
        ("1..2", True),
        ("...", False),
        ("1.2.3.4.", True),
        (UID_65, True),
        ("", False),
        ("   ", False),
        ("CT Image Storage", False),
        ("1,2", False),
        ("1.2 a", False),
        ("uid:1.2", False),
        ("urn:1.2", False),
        ("1.2.3//", False),
        (None, False),
        (123, False),
        ([CT_IMAGE_STORAGE], False),
    ],
)
def test_looks_like_uid_checks_characters_only(value: Any, expected: bool) -> None:
    assert looks_like_uid(value) is expected


def test_looks_like_uid_is_looser_than_is_uid() -> None:
    assert looks_like_uid("1..2") and not is_uid("1..2")
    assert looks_like_uid(UID_65) and not is_uid(UID_65)
    assert is_uid(CT_IMAGE_STORAGE) and looks_like_uid(CT_IMAGE_STORAGE)
    assert not is_uid("CT Image Storage") and not looks_like_uid("CT Image Storage")


@pytest.mark.parametrize(
    "value", [value for value, _ in VALID_UIDS] + [value for value, _ in INVALID_UIDS], ids=repr
)
def test_every_notation_parse_uid_accepts_looks_like_a_uid(value: Any) -> None:
    if is_uid(value):
        assert looks_like_uid(value) is True
    if not isinstance(value, str) or not looks_like_uid(value):
        assert is_uid(value) is False


def test_uid_errors_survive_copy_and_pickle() -> None:
    error = UidParseError(UidErrorCode.TOO_LONG, "message", "value")
    for clone in (copy.copy(error), copy.deepcopy(error), pickle.loads(pickle.dumps(error))):
        assert type(clone) is UidParseError
        assert clone.code is UidErrorCode.TOO_LONG
        assert (clone.message, clone.value) == ("message", "value")
        assert str(clone) == "message"
