"""Project-wide constants: part catalog, default URLs, namespace names and versions.

Pure data only: no I/O and no mutable module state.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Final

DEFAULT_SOURCE_BASE_URL: Final = "https://dicom.nema.org/medical/dicom/current/source/docbook"
DEFAULT_HTML_BASE_URL: Final = "https://dicom.nema.org/medical/dicom/current/output/html"

DOCBOOK_NAMESPACE: Final = "http://docbook.org/ns/docbook"
XHTML_NAMESPACE: Final = "http://www.w3.org/1999/xhtml"
XML_NAMESPACE: Final = "http://www.w3.org/XML/1998/namespace"
XML_ID_ATTR: Final = f"{{{XML_NAMESPACE}}}id"

DEFAULT_LOCAL_EMBEDDING_MODEL: Final = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

EXTRACTOR_VERSION: Final = "1"
SCHEMA_VERSION: Final = 1


@dataclass(frozen=True)
class PartSpec:
    """One component of the standard: a numbered part or the release notes."""

    id: str
    """Canonical id such as ``PS3.06`` or ``RN``."""

    folder: str
    """Source folder and file stem, e.g. ``part06`` or ``releasenotes``."""

    title: str
    """Short human title, e.g. ``Data Dictionary``."""

    number: int | None
    """Part number; ``None`` for the release notes."""


RELEASE_NOTES_ID: Final = "RN"

PART_NUMBERS: Final = (1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 12, 14, 15, 16, 17, 18, 19, 20, 21, 22)
"""The 20 published parts: 01-08, 10-12 and 14-22; there is no PS3.09 and no PS3.13."""

_PART_TITLES: Final[Mapping[int, str]] = MappingProxyType(
    {
        1: "Introduction and Overview",
        2: "Conformance",
        3: "Information Object Definitions",
        4: "Service Class Specifications",
        5: "Data Structures and Encoding",
        6: "Data Dictionary",
        7: "Message Exchange",
        8: "Network Communication Support for Message Exchange",
        10: "Media Storage and File Format for Media Interchange",
        11: "Media Storage Application Profiles",
        12: "Media Formats and Physical Media for Media Interchange",
        14: "Grayscale Standard Display Function",
        15: "Security and System Management Profiles",
        16: "Content Mapping Resource",
        17: "Explanatory Information",
        18: "Web Services",
        19: "Application Hosting",
        20: "Imaging Reports using HL7 Clinical Document Architecture",
        21: "Transformations between DICOM and other Representations",
        22: "Real-Time Communication",
    }
)
"""Titles of edition 2026e; identical in every ``<subtitle>`` (verified by the census, see
``docs/source-structure-notes.md``). The published listing is at
https://www.dicomstandard.org/current."""

PARTS: Final[tuple[PartSpec, ...]] = tuple(
    PartSpec(id=f"PS3.{n:02d}", folder=f"part{n:02d}", title=_PART_TITLES[n], number=n)
    for n in PART_NUMBERS
) + (PartSpec(id=RELEASE_NOTES_ID, folder="releasenotes", title="Release Notes", number=None),)
"""All indexed components in source order: the 20 parts, then the release notes."""

PART_BY_ID: Final[Mapping[str, PartSpec]] = MappingProxyType({part.id: part for part in PARTS})
"""Read-only lookup of :data:`PARTS` by canonical id."""
