"""Unit tests of the §5.1 part normalisation of the server context (plan §5.11; It14).

:func:`~dicom_docs_mcp.server.context.canonical_part` extends
:func:`~dicom_docs_mcp.domain.parts.parse_part` with the hyphen notation ``PS3-3`` and must
reject anything that is no part reference with a :class:`PartParseError`.
"""

from __future__ import annotations

import pytest

from dicom_docs_mcp.domain.parts import PartParseError
from dicom_docs_mcp.server.context import canonical_part


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("3", "PS3.03"),
        ("03", "PS3.03"),
        ("PS3.03", "PS3.03"),
        ("ps3.3", "PS3.03"),
        ("PS03", "PS3.03"),
        ("part03", "PS3.03"),
        ("PS3-3", "PS3.03"),
        (" ps3-3 ", "PS3.03"),
        ("PS3 - 3", "PS3.03"),
        ("1", "PS3.01"),
        ("RN", "RN"),
    ],
)
def test_canonical_part_accepts_every_notation(value: str, expected: str) -> None:
    """Every §5.1 notation, including the It14 hyphen form, normalises to the canonical id."""
    assert canonical_part(value) == expected


@pytest.mark.parametrize(
    "value",
    [
        "",
        "   ",
        "PS3",
        "abc",
        "X4.1",
        "99",
        "PS3.99",
        "PS3-99",
        "PS3-0",
        "(0010,0010)",
    ],
)
def test_canonical_part_rejects_bad_input(value: str) -> None:
    """Anything that is no part reference raises :class:`PartParseError`."""
    with pytest.raises(PartParseError):
        canonical_part(value)
