"""Schema tests of the packaged ``resources/iod_modalities.yaml`` (plan §5.9; iteration It16).

The tests read the resource through :func:`dicom_docs_mcp.index.scopes.load_iod_modalities` and
through the raw packaged file; they need neither the network nor a real index. No DICOM Standard
text is copied anywhere: only IOD names and Modality code values appear below.
"""

from __future__ import annotations

import importlib.resources
from typing import Final

import pytest

from dicom_docs_mcp.domain.modalities import MODALITIES
from dicom_docs_mcp.index.scopes import load_iod_modalities

_RESOURCE_NAME: Final = "iod_modalities.yaml"

# The 25 anchor IODs of the It16 brief, spelled with the exact IOD names of the 2026e index
# ("Digital Radiography Image" is "Digital X-Ray Image", "Mammography Image" is "Digital
# Mammography X-Ray Image", "Implant" is "Generic Implant Template").
_ANCHORS: Final[dict[str, tuple[str, ...]]] = {
    "CT Image": ("CT",),
    "Enhanced CT Image": ("CT",),
    "MR Image": ("MR",),
    "Enhanced MR Image": ("MR",),
    "Ultrasound Image": ("US",),
    "Digital X-Ray Image": ("DX",),
    "Computed Radiography Image": ("CR",),
    "Digital Mammography X-Ray Image": ("MG",),
    "Nuclear Medicine Image": ("NM",),
    "Positron Emission Tomography Image": ("PT",),
    "RT Image": ("RTIMAGE",),
    "X-Ray Angiographic Image": ("XA",),
    "Segmentation": ("SEG",),
    "Surface Segmentation": ("SEG",),
    "RT Plan": ("RTPLAN",),
    "RT Dose": ("RTDOSE",),
    "RT Structure Set": ("RTSTRUCT",),
    "Color Palette": (),
    "Generic Implant Template": (),
    "Encapsulated PDF": (),
    "Encapsulated STL": (),
    "Basic Text SR": (),
    "Encapsulated OBJ": (),
    "Encapsulated MTL": (),
    "Implantation Plan SR Document": (),
}


def test_loader_returns_non_empty_mapping_with_valid_schema() -> None:
    mapping = load_iod_modalities()
    assert mapping, "the packaged mapping must not be empty"
    for name, codes in mapping.items():
        assert isinstance(name, str) and name.strip(), "every entry needs a non-empty IOD name"
        assert isinstance(codes, tuple), "every value is a tuple of modality codes"
        assert len(set(codes)) == len(codes), f"duplicate code in the entry of {name!r}"
        for code in codes:
            assert code in MODALITIES, f"code {code!r} of {name!r} is outside CID 33"


def test_no_duplicate_iod_names_in_raw_file() -> None:
    reference = importlib.resources.files("dicom_docs_mcp.resources").joinpath(_RESOURCE_NAME)
    with importlib.resources.as_file(reference) as path:
        lines = path.read_text(encoding="utf-8").splitlines()
    names: list[str] = []
    for raw in lines:
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        name, separator, _rest = line.partition(":")
        assert separator and name.strip(), f"malformed mapping line: {line!r}"
        names.append(name.strip())
    assert len(names) == len(set(names)), "the file maps some IOD name twice"


def test_empty_list_means_modality_agnostic_and_is_allowed() -> None:
    mapping = load_iod_modalities()
    agnostic = [name for name, codes in mapping.items() if not codes]
    assert agnostic, "modality-agnostic IODs (empty lists) must be representable"
    assert "Color Palette" in agnostic


@pytest.mark.parametrize("iod_name", sorted(_ANCHORS))
def test_anchor_iod_mapping(iod_name: str) -> None:
    mapping = load_iod_modalities()
    assert iod_name in mapping, f"anchor IOD {iod_name!r} is missing from the mapping"
    assert mapping[iod_name] == _ANCHORS[iod_name]


def test_every_code_used_is_a_known_modality() -> None:
    mapping = load_iod_modalities()
    used = {code for codes in mapping.values() for code in codes}
    assert used, "the mapping must use at least one modality code"
    assert used <= MODALITIES
