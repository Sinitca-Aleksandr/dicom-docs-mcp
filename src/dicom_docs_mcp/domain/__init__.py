"""Pure domain logic of dicom-docs-mcp: DICOM tag, UID and Part parsing.

No I/O, no logging and no mutable module state anywhere in this package.
"""

from __future__ import annotations

from .parts import (
    PartErrorCode,
    PartParseError,
    is_part_id,
    parse_part,
    parse_parts,
    part_folder,
    part_number,
)
from .tags import (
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
from .uids import UidErrorCode, UidParseError, is_uid, looks_like_uid, parse_uid

__all__ = [
    "HEX8_PATTERN",
    "SUPPORTED_TAG_FORMATS",
    "TAG_PATTERN",
    "Tag",
    "TagClass",
    "TagErrorCode",
    "TagParseError",
    "UidErrorCode",
    "UidParseError",
    "PartErrorCode",
    "PartParseError",
    "classify_tag",
    "find_tags",
    "is_part_id",
    "is_uid",
    "looks_like_keyword",
    "looks_like_uid",
    "parse_part",
    "parse_parts",
    "parse_tag",
    "parse_uid",
    "part_folder",
    "part_number",
]
