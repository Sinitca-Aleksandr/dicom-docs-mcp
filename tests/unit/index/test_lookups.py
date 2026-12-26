"""Read-lookup tests over one small synthetic index (plan §5.11; iteration It12).

The corpus holds two mapped IODs (``CT Image``, ``MR Image``, real entries of the packaged
``resources/iod_modalities.yaml``), one module, one macro with an include edge, the data element
``(0010,0010)`` with three attribute usages plus a retired element ``(0010,0011)``, a registry
placeholder, one CID context group, one table, one anchor, three UIDs and one SOP class, over
eleven sections. The fixture is module-scoped because every test only reads the index and
building the corpus is the slow part. Every name and value is invented test data; no DICOM
Standard text is copied anywhere.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Final, cast

import pytest

from dicom_docs_mcp.docbook.records import (
    AnchorRecord,
    CodeRecord,
    ContextGroupRecord,
    DataElementRecord,
    IodModuleRecord,
    IodRecord,
    PartRecord,
    PlaceholderElementRecord,
    SectionRecord,
    SopClassRecord,
    TableRecord,
    UidRecord,
    UsageRecord,
)
from dicom_docs_mcp.domain.modalities import MODALITY_CODES, FilterError
from dicom_docs_mcp.domain.uids import UidParseError
from dicom_docs_mcp.embedding.fake import FakeEmbedding
from dicom_docs_mcp.index.chunker import ChunkKind, ChunkRecord
from dicom_docs_mcp.index.lookups import list_catalog, lookup_tags, lookup_uids, read_section
from dicom_docs_mcp.index.reader import IndexReader
from dicom_docs_mcp.index.scopes import compute_scopes
from dicom_docs_mcp.index.writer import IndexWriter
from dicom_docs_mcp.models import CatalogKind

PART: Final = "PS3.03"
"""The single part of the lookup corpus."""

EDITION: Final = "2026z"
"""Edition code of the lookup corpus."""

FINGERPRINT: Final = "f" * 64
"""Embedding fingerprint written into the READY file."""

DIM: Final = 8
"""Vector dimension of the corpus."""

TAG: Final = 0x00100010
"""The invented data element tag ``(0010,0010)`` used across the corpus."""


def _section(
    writer: IndexWriter,
    section_id: str,
    *,
    parent: str = "",
    role: str = "",
    title: str | None = None,
    label: str | None = None,
    text_md: str = "x",
) -> None:
    """Insert one invented section of the lookup corpus."""
    writer.insert_section(
        SectionRecord(
            part=PART,
            section_id=section_id,
            kind="section",
            label=label if label is not None else section_id,
            title=title if title is not None else f"Title {section_id}",
            breadcrumb=f"PS3.3 › {section_id}",
            parent_id=parent,
            depth=0,
            ord=0,
            text_md=text_md,
            embed_prose=True,
            role=role,
        )
    )


def _build_corpus(directory: Path) -> IndexReader:
    """Build the lookup corpus into ``directory`` and return its open reader."""
    provider = FakeEmbedding(dim=DIM, seed=1)
    writer = IndexWriter.open(
        directory,
        dim=DIM,
        provider="fake",
        model="fake-8",
        fingerprint=FINGERPRINT,
        edition=EDITION,
    )
    writer.insert_part(
        PartRecord(part=PART, edition=EDITION, title="Content Mapping Resource", xml_id="book3")
    )
    _section(writer, "sect_ct", role="iod")
    _section(writer, "sect_mr", role="iod")
    _section(writer, "sect_img", parent="sect_ct", role="module")
    _section(writer, "sect_macro", role="macro")
    _section(writer, "sect_plain")
    _section(writer, "sect_CID_7", role="context_group")
    _section(writer, "sect_def", parent="sect_plain", title="Patient's Name")
    _section(writer, "sect_lbl", label="C.7.6")
    _section(writer, "sect_page", text_md="A" * 100)
    _section(writer, "sect_uid")
    _section(writer, "sect_sop")
    ct = writer.insert_iod(IodRecord(part=PART, name="CT Image", title="CT", section_id="sect_ct"))
    writer.insert_iod(IodRecord(part=PART, name="MR Image", title="MR", section_id="sect_mr"))
    img = writer.insert_module(PART, "sect_img", "Image Pixel Module")
    writer.insert_iod_module(
        ct,
        img,
        IodModuleRecord(
            part=PART,
            iod_name="CT Image",
            ie="N",
            module_name="Image Pixel Module",
            usage="M",
            reference_id="",
            reference_targetdoc="",
        ),
    )
    macro = writer.insert_macro(PART, "sect_macro", "Person Name Macro")
    writer.insert_include("module", img, macro)
    writer.insert_data_element(
        DataElementRecord(
            tag_int=TAG,
            group_n=0x0010,
            element_n=0x0010,
            tag_str="(0010,0010)",
            name="Patient's Name",
            keyword="PatientName",
            vr="PN",
            vm="1",
            registry="data",
            retired=False,
            part=PART,
            section_id="sect_plain",
            anchor_id="a",
        )
    )
    writer.insert_data_element(
        DataElementRecord(
            tag_int=0x00100011,
            group_n=0x0010,
            element_n=0x0011,
            tag_str="(0010,0011)",
            name="Invented Retired Element",
            keyword="RetiredElement",
            vr="CS",
            vm="0",
            registry="data",
            retired=True,
            part=PART,
            section_id="sect_plain",
            anchor_id="ar",
        )
    )
    writer.insert_placeholder(
        PlaceholderElementRecord(
            part=PART,
            section_id="sect_plain",
            anchor_id="ph",
            tag_str="(50xx,xxxx)",
            name="Reserved Element",
            keyword="TestPlaceholderKeyword",
            vr="UL",
            vm="1",
            registry="data",
        )
    )
    writer.insert_context_group(
        ContextGroupRecord(
            part=PART,
            cid="CID 7",
            title="Laterality",
            uid="1.2.840.10008.2.16.4",
            keyword="Laterality",
            section_id="sect_CID_7",
            description_md="Laterality codes.",
        )
    )
    writer.insert_code(
        CodeRecord(
            part=PART, cid="CID 7", code_value="L", scheme="DCM", meaning="Left", retired=False
        )
    )
    writer.insert_table(
        TableRecord(
            part=PART,
            table_id="tbl_plain",
            section_id="sect_plain",
            label="Table 9-1",
            caption="Patient Name Attribute Table",
            role="attribute",
            header=("Tag", "Name"),
            rows=(("(0010,0010)", "Patient's Name"),),
            markdown="| Tag | Name |\n| --- | --- |\n| (0010,0010) | Patient's Name |",
        )
    )
    writer.insert_anchors(
        [
            AnchorRecord(
                part=PART,
                xml_id="tbl_plain_anchor",
                kind="table",
                label="Table 9-1",
                title="Patient Name Attribute Table",
                section_id="sect_plain",
            )
        ]
    )
    writer.insert_usage(
        UsageRecord(
            part=PART,
            section_id="sect_img",
            anchor_id="u1",
            table_id="tbl_img",
            row_ord=0,
            owner_kind="module",
            owner_name="Image Pixel Module",
            tag_int=TAG,
            name="Patient's Name",
            type_code="1",
            description_md="The patient's name as printed on the image.",
        )
    )
    writer.insert_usage(
        UsageRecord(
            part=PART,
            section_id="sect_macro",
            anchor_id="u2",
            table_id="tbl_macro",
            row_ord=0,
            owner_kind="macro",
            owner_name="Person Name Macro",
            tag_int=TAG,
            name="Patient's Name",
            type_code="2",
            description_md="Patient name macro usage.",
        )
    )
    writer.insert_usage(
        UsageRecord(
            part=PART,
            section_id="sect_plain",
            anchor_id="u3",
            table_id="tbl_plain",
            row_ord=0,
            owner_kind="other",
            owner_name="",
            tag_int=TAG,
            name="Patient's Name",
            type_code="3",
            description_md="General mention.",
        )
    )
    specs: tuple[tuple[str, str, tuple[int, ...]], ...] = (
        ("sect_ct", "CT image pixel data description", ()),
        ("sect_img", "CT image pixel module attributes", ()),
        (
            "sect_plain",
            "general documentation prose about the standard (0010,0010) PatientName",
            (TAG,),
        ),
        ("sect_plain", "another general prose chunk", (TAG,)),
        ("sect_ct", "CT content number two in the same section", ()),
        ("sect_CID_7", "CID context group description text", ()),
        ("sect_ct", "CT data once more in the iod section", ()),
        ("sect_def", "Definition of Patient's Name element", ()),
    )
    chunks = [
        ChunkRecord(
            part=PART,
            section_id=section_id,
            anchor_id=f"anchor_{section_id}_{ord_}",
            kind=ChunkKind.NARRATIVE,
            ord=ord_,
            context_hdr="PS3.3",
            text=text,
            embed_text=text,
            token_count=max(1, len(text) // 3),
            content_hash=f"h{ord_}",
            is_generic=False,
            tags=tags,
        )
        for ord_, (section_id, text, tags) in enumerate(specs)
    ]
    ids = writer.insert_chunks(chunks, provider.embed([chunk.text for chunk in chunks]))
    assert ids == list(range(len(chunks))), ids
    writer.insert_chunk_tags(ids[2], [TAG])
    writer.insert_chunk_tags(ids[3], [TAG])
    writer.insert_uid(
        UidRecord(
            part=PART,
            section_id="sect_uid",
            table_id="tbl_uid",
            anchor_id="uid_row_1",
            uid="1.2.840.10008.5.1.4.1.1.2",
            name="CT Image Storage",
            uid_type="SOP Class",
        )
    )
    writer.insert_uid(
        UidRecord(
            part=PART,
            section_id="sect_uid",
            table_id="tbl_uid",
            anchor_id="uid_row_2",
            uid="1.2.840.10008.1.1",
            name="Verification SOP Class",
            uid_type="SOP Class",
        )
    )
    writer.insert_uid(
        UidRecord(
            part=PART,
            section_id="sect_uid",
            table_id="tbl_uid",
            anchor_id="uid_row_3",
            uid="1.2.840.10008.2.16.4",
            name="Laterality",
            uid_type="Context ID",
        )
    )
    writer.insert_sop_class(
        SopClassRecord(
            part=PART,
            section_id="sect_sop",
            uid="1.2.840.10008.5.1.4.1.1.2",
            name="CT Image Storage",
            iod_section_id="sect_ct",
        ),
        ct,
    )
    report = compute_scopes(writer)
    assert (report.chunks, report.generic_chunks, report.mapped_iods) == (8, 4, 2), report
    writer.build_fts()
    assert not writer.integrity_check()
    writer.write_ready(FINGERPRINT)
    writer.close()
    return IndexReader.open(directory)


@pytest.fixture(scope="module")
def reader(tmp_path_factory: pytest.TempPathFactory) -> Iterator[IndexReader]:
    """Yield the shared read-only lookup corpus; its reader is closed afterwards."""
    instance = _build_corpus(tmp_path_factory.mktemp("lookups") / "index")
    yield instance
    instance.close()


def test_lookup_tag_basic(reader: IndexReader) -> None:
    """A registry tag returns the parsed input, the registry row, scoped usages, definitions
    and mentions."""
    result = lookup_tags(reader, "(0010,0010)").results[0]
    assert result.input == "(0010,0010)"
    assert result.parsed.tag_int == TAG and result.parsed.tag_str == "(0010,0010)"
    assert result.parsed.keyword == "PatientName" and result.parsed.match_kind == "registry"
    assert result.registry is not None
    assert result.registry.name == "Patient's Name"
    assert result.registry.vr == "PN" and result.registry.vm == "1"
    assert result.registry.registry == "data"
    assert result.registry.part == "PS3.03" and result.registry.section_label == "sect_plain"
    assert result.registry.url == "" and result.hint is None
    assert len(result.usages) == 3 and result.usage_total == 3
    assert result.usages[0].owner == "Person Name Macro" and result.usages[0].type_code == "2"
    assert result.usages[0].iods == ["CT Image"] and result.usages[0].modalities == ["CT"]
    assert result.usages[0].iod_count == 1 and result.usages[0].section_label == "sect_macro"
    assert result.usages[1].owner == "Image Pixel Module" and result.usages[1].type_code == "1"
    assert result.usages[1].iods == ["CT Image"] and result.usages[1].modalities == ["CT"]
    assert result.usages[2].owner == "" and result.usages[2].type_code == "3"
    assert result.usages[2].iods == [] and result.usages[2].iod_count == 0
    assert result.usages[2].modalities == []
    assert [definition.section_label for definition in result.definitions] == [
        "sect_img",
        "sect_macro",
        "sect_plain",
        "sect_def",
    ]
    assert result.definitions[3].title == "Patient's Name"
    assert result.definitions[0].text_md.startswith("The patient")
    assert len(result.mentions) == 2 and result.mentions[0].section_label == "sect_plain"
    assert "(0010,0010)" in result.mentions[0].snippet
    assert len(result.mentions[0].snippet) <= 500


def test_lookup_tag_int_and_keyword(reader: IndexReader) -> None:
    """A packed int and a bare keyword both resolve to the registry row."""
    assert lookup_tags(reader, TAG).results[0].parsed.match_kind == "registry"
    keyword = lookup_tags(reader, "PatientName").results[0]
    assert keyword.parsed.tag_int == TAG and keyword.parsed.match_kind == "registry"


def test_lookup_tag_retired(reader: IndexReader) -> None:
    """A retired registry row resolves with ``match_kind="retired"`` and keeps the flag."""
    result = lookup_tags(reader, "(0010,0011)").results[0]
    assert result.parsed.tag_str == "(0010,0011)"
    assert result.parsed.keyword == "RetiredElement" and result.parsed.match_kind == "retired"
    assert result.registry is not None and result.registry.retired is True
    assert result.hint is None and result.usage_total == 0


def test_lookup_tag_unknown_variants(reader: IndexReader) -> None:
    """Unknown tags, keywords and placeholder keywords return actionable hints, never errors."""
    unknown = lookup_tags(reader, "(9999,9999)").results[0]
    assert unknown.parsed.match_kind == "not_found" and unknown.parsed.tag_str == "(9999,9999)"
    assert unknown.registry is None and unknown.hint
    assert unknown.usage_total == 0 and unknown.usages == []
    not_keyword = lookup_tags(reader, "NotAKeyword").results[0]
    assert not_keyword.parsed.tag_str == "" and not_keyword.hint == "unknown keyword"
    placeholder = lookup_tags(reader, "TestPlaceholderKeyword").results[0]
    assert placeholder.hint is not None
    assert "repeating-group placeholder" in placeholder.hint and "(50xx,xxxx)" in placeholder.hint
    garbage = lookup_tags(reader, "hello world").results[0]
    assert garbage.hint == "unknown keyword"


def test_lookup_tag_caps_and_filters(reader: IndexReader) -> None:
    """``max_usages`` caps the list without hiding the total; modality and IOD filters scope
    the usages, definitions and mentions."""
    capped = lookup_tags(reader, "(0010,0010)", max_usages=2).results[0]
    assert len(capped.usages) == 2 and capped.usage_total == 3
    mr = lookup_tags(reader, "(0010,0010)", modality="MR").results[0]
    assert len(mr.usages) == 1 and mr.usage_total == 1 and mr.usages[0].owner == ""
    strict = lookup_tags(reader, "(0010,0010)", modality="MR", include_generic=False).results[0]
    assert strict.usages == [] and strict.usage_total == 0
    ct = lookup_tags(reader, "(0010,0010)", modality="CT").results[0]
    assert len(ct.usages) == 3 and ct.usage_total == 3
    iod_ct = lookup_tags(reader, "(0010,0010)", iod="ct image").results[0]
    assert len(iod_ct.usages) == 3
    iod_mr = lookup_tags(reader, "(0010,0010)", iod="mr image").results[0]
    assert len(iod_mr.usages) == 1 and iod_mr.usage_total == 1
    scoped = lookup_tags(reader, "(0010,0010)", modality="CT", include_generic=False).results[0]
    assert [definition.section_label for definition in scoped.definitions] == [
        "sect_img",
        "sect_macro",
    ]
    assert scoped.mentions == []


def test_lookup_tag_multiple_inputs(reader: IndexReader) -> None:
    """Several inputs return one result each, in input order."""
    multi = lookup_tags(reader, ["(0010,0010)", "PatientName", "(9999,9999)"])
    assert [result.input for result in multi.results] == [
        "(0010,0010)",
        "PatientName",
        "(9999,9999)",
    ]


def test_lookup_tag_input_limits(reader: IndexReader) -> None:
    """More than fifty inputs or an out-of-range ``max_usages`` raise ``ValueError``."""
    with pytest.raises(ValueError, match="1..50"):
        lookup_tags(reader, ["(0010,0010)"] * 51)
    for bad in (0, 101):
        with pytest.raises(ValueError, match="1..100"):
            lookup_tags(reader, "(0010,0010)", max_usages=bad)


def test_lookup_tag_url(reader: IndexReader) -> None:
    """``html_base_url`` builds the deep link of the registry row."""
    result = lookup_tags(reader, "(0010,0010)", html_base_url="https://dicom.invalid").results[0]
    assert result.registry is not None
    assert result.registry.url.startswith("https://dicom.invalid")


def test_lookup_uid_exact(reader: IndexReader) -> None:
    """An exact UID returns its row and the SOP class context with both section ids."""
    result = lookup_uids(reader, "1.2.840.10008.5.1.4.1.1.2").results[0]
    assert result.uid == "1.2.840.10008.5.1.4.1.1.2" and result.name == "CT Image Storage"
    assert result.uid_type == "SOP Class" and result.part == "PS3.03"
    assert result.section_label == "sect_uid"
    assert result.sop_class is not None and result.sop_class.iod == "CT Image"
    assert (
        result.sop_class.ps3_3_section == "sect_ct" and result.sop_class.ps3_4_section == "sect_sop"
    )
    urn = lookup_uids(reader, "urn:oid:1.2.840.10008.5.1.4.1.1.2").results[0]
    assert urn.uid == result.uid


def test_lookup_uid_prefix(reader: IndexReader) -> None:
    """A prefix search returns the matching UIDs sorted, honouring the limit."""
    prefix = lookup_uids(reader, "1.2.840", prefix=True, limit=10)
    assert [result.uid for result in prefix.results] == [
        "1.2.840.10008.1.1",
        "1.2.840.10008.2.16.4",
        "1.2.840.10008.5.1.4.1.1.2",
    ]
    assert len(lookup_uids(reader, "1.2.840", prefix=True, limit=2).results) == 2


def test_lookup_uid_name_and_unknown(reader: IndexReader) -> None:
    """A name search finds the UID; a non-SOP-class UID has no context; an unknown UID is
    empty."""
    named = lookup_uids(reader, name="CT Image Storage")
    assert len(named.results) == 1 and named.results[0].uid == "1.2.840.10008.5.1.4.1.1.2"
    plain = lookup_uids(reader, "1.2.840.10008.1.1").results[0]
    assert plain.sop_class is None
    assert lookup_uids(reader, "1.2.3").results == []


def test_lookup_uid_errors(reader: IndexReader) -> None:
    """Neither a UID nor a name raises; a malformed UID raises ``UidParseError``."""
    with pytest.raises(ValueError, match="uid or a name"):
        lookup_uids(reader)
    with pytest.raises(UidParseError):
        lookup_uids(reader, "not a uid!!")


def test_lookup_uid_url(reader: IndexReader) -> None:
    """``html_base_url`` builds the deep link of the UID section."""
    result = lookup_uids(
        reader, "1.2.840.10008.5.1.4.1.1.2", html_base_url="https://dicom.invalid"
    ).results[0]
    assert result.url.startswith("https://dicom.invalid")


def test_read_section_basic(reader: IndexReader) -> None:
    """Reading by section id returns the refs, the text, the tables and the paging fields."""
    section = read_section(reader, "ps3.3", "sect_plain")
    assert section.part == "PS3.03" and section.section_id == "sect_plain"
    assert section.label == "sect_plain" and section.title == "Title sect_plain"
    assert section.parent is None and section.url == ""
    assert [(child.section_id, child.title) for child in section.children] == [
        ("sect_def", "Patient's Name")
    ]
    assert section.text_md == "x" and section.char_count == 1 and section.next_offset is None
    assert len(section.tables) == 1 and section.tables[0].label == "Table 9-1"
    assert section.tables[0].caption == "Patient Name Attribute Table"
    assert section.tables[0].markdown.startswith("| Tag | Name |")


def test_read_section_resolvers(reader: IndexReader) -> None:
    """A label, an anchor id and a table id all resolve to their section."""
    assert read_section(reader, "PS3.03", "C.7.6").section_id == "sect_lbl"
    assert read_section(reader, "PS3.03", "tbl_plain_anchor").section_id == "sect_plain"
    assert read_section(reader, "PS3.03", "tbl_plain").section_id == "sect_plain"


def test_read_section_subsections(reader: IndexReader) -> None:
    """``include_subsections`` concatenates the child prose; the parent ref and the child list
    come from the section tree."""
    merged = read_section(reader, "PS3.03", "sect_ct", include_subsections=True)
    assert "### sect_img" in merged.text_md and "Title sect_img" in merged.text_md
    assert read_section(reader, "PS3.03", "sect_ct").text_md == "x"
    child = read_section(reader, "PS3.03", "sect_img")
    assert child.parent is not None and child.parent.section_id == "sect_ct"
    assert child.parent.title == "Title sect_ct" and child.children == []
    parent = read_section(reader, "PS3.03", "sect_ct")
    assert [child.section_id for child in parent.children] == ["sect_img"]
    no_tables = read_section(reader, "PS3.03", "sect_plain", include_tables=False)
    assert no_tables.tables == []


@pytest.fixture
def cycle_reader(tmp_path: Path) -> Iterator[IndexReader]:
    """Yield a tiny index whose two sections form a corrupt ``parent_id`` cycle."""
    directory = tmp_path / "index"
    provider = FakeEmbedding(dim=DIM, seed=1)
    writer = IndexWriter.open(
        directory,
        dim=DIM,
        provider="fake",
        model="fake-8",
        fingerprint=FINGERPRINT,
        edition=EDITION,
    )
    writer.insert_part(
        PartRecord(part=PART, edition=EDITION, title="Content Mapping Resource", xml_id="book3")
    )
    _section(writer, "sect_cyc_a", parent="sect_cyc_b", text_md="prose a")
    _section(writer, "sect_cyc_b", parent="sect_cyc_a", text_md="prose b")
    chunk = ChunkRecord(
        part=PART,
        section_id="sect_cyc_a",
        anchor_id="anchor_0",
        kind=ChunkKind.NARRATIVE,
        ord=0,
        context_hdr="PS3.3",
        text="cycle prose a",
        embed_text="cycle prose a",
        token_count=3,
        content_hash="h0",
        is_generic=False,
        tags=(),
    )
    writer.insert_chunks([chunk], provider.embed([chunk.text]))
    writer.build_fts()
    writer.write_ready(FINGERPRINT)
    writer.close()
    instance = IndexReader.open(directory)
    try:
        yield instance
    finally:
        instance.close()


def test_read_section_parent_cycle_terminates(cycle_reader: IndexReader) -> None:
    """A corrupt ``parent_id`` cycle does not make ``include_subsections`` recurse forever;
    the visited set stops the walk at the repeated section."""
    section = read_section(cycle_reader, "PS3.03", "sect_cyc_a", include_subsections=True)
    assert section.text_md.startswith("prose a")
    assert "### sect_cyc_b" in section.text_md and "prose b" in section.text_md


def test_read_section_paging(reader: IndexReader) -> None:
    """Paging walks the section text in ``max_chars`` pages and stops past the end."""
    page = read_section(reader, "PS3.03", "sect_page", max_chars=40)
    assert page.text_md == "A" * 40 and page.char_count == 100 and page.next_offset == 40
    second = read_section(reader, "PS3.03", "sect_page", offset=40, max_chars=40)
    assert second.next_offset == 80
    third = read_section(reader, "PS3.03", "sect_page", offset=80, max_chars=40)
    assert third.text_md == "A" * 20 and third.next_offset is None
    past = read_section(reader, "PS3.03", "sect_page", offset=150, max_chars=40)
    assert past.text_md == "" and past.next_offset is None


def test_read_section_limits(reader: IndexReader) -> None:
    """A negative offset, an out-of-range ``max_chars`` and an unknown section raise."""
    with pytest.raises(ValueError):
        read_section(reader, "PS3.03", "sect_page", offset=-1)
    with pytest.raises(ValueError):
        read_section(reader, "PS3.03", "sect_page", max_chars=0)
    with pytest.raises(ValueError):
        read_section(reader, "PS3.03", "sect_page", max_chars=50000)
    with pytest.raises(ValueError, match="no section id"):
        read_section(reader, "PS3.03", "nope")


def test_read_section_url(reader: IndexReader) -> None:
    """``html_base_url`` builds the deep link of the section."""
    section = read_section(reader, "ps3.3", "sect_plain", html_base_url="https://dicom.invalid")
    assert section.url.startswith("https://dicom.invalid")


def test_catalog_parts(reader: IndexReader) -> None:
    """The parts catalog lists the indexed parts with their titles."""
    parts = list_catalog(reader, "parts")
    assert parts.kind == "parts" and parts.total == 1
    assert parts.items[0].id == "PS3.03" and parts.items[0].title == "Content Mapping Resource"


def test_catalog_modalities(reader: IndexReader) -> None:
    """The modalities catalog lists all 74 known codes with their chunk counts."""
    modalities = list_catalog(reader, "modalities")
    assert modalities.total == len(MODALITY_CODES) == 74
    by_code = {item.id: item for item in modalities.items}
    assert by_code["CT"].chunk_count == 4 and by_code["MR"].chunk_count == 0


def test_catalog_iods(reader: IndexReader) -> None:
    """The IODs catalog carries the chunk counts and titles and filters by query and
    modality."""
    iods = list_catalog(reader, "iods")
    assert iods.total == 2
    ct = [item for item in iods.items if item.id == "CT Image"][0]
    assert ct.chunk_count == 4 and ct.title == "CT"
    assert len(list_catalog(reader, "iods", query="ct").items) == 1
    assert list_catalog(reader, "iods", query="zzz").total == 0
    assert [item.id for item in list_catalog(reader, "iods", modality="MR").items] == ["MR Image"]
    assert [item.id for item in list_catalog(reader, "iods", modality="CT").items] == ["CT Image"]


def test_catalog_iods_filter_errors(reader: IndexReader) -> None:
    """An unknown modality raises ``FilterError``; the modality filter only applies to IODs."""
    with pytest.raises(FilterError):
        list_catalog(reader, "iods", modality="xx")
    with pytest.raises(ValueError, match="applies to kind='iods'"):
        list_catalog(reader, "modules", modality="CT")


def test_catalog_modules_and_macros(reader: IndexReader) -> None:
    """The modules and macros catalogs list the owners with their IOD counts."""
    modules = list_catalog(reader, "modules")
    assert modules.total == 1 and modules.items[0].id == "Image Pixel Module"
    assert modules.items[0].iod_count == 1
    macros = list_catalog(reader, "macros")
    assert macros.total == 1 and macros.items[0].id == "Person Name Macro"
    assert macros.items[0].iod_count == 1


def test_catalog_context_groups_and_uid_types(reader: IndexReader) -> None:
    """The context-group catalog lists the CIDs and the UID-type catalog the distinct types."""
    groups = list_catalog(reader, "context_groups")
    assert groups.total == 1 and groups.items[0].id == "CID 7"
    assert groups.items[0].name == "Laterality" and groups.items[0].code_count == 0
    types = list_catalog(reader, "uid_types")
    assert [item.id for item in types.items] == ["Context ID", "SOP Class"]


def test_catalog_paging(reader: IndexReader) -> None:
    """Paging walks the catalog in pages and keeps the total before the page."""
    first = list_catalog(reader, "iods", limit=1, offset=0)
    assert first.total == 2 and len(first.items) == 1 and first.items[0].id == "CT Image"
    second = list_catalog(reader, "iods", limit=1, offset=1)
    assert len(second.items) == 1 and second.items[0].id == "MR Image"


def test_catalog_errors(reader: IndexReader) -> None:
    """An unknown kind and a negative offset raise ``ValueError``."""
    with pytest.raises(ValueError, match="unknown catalog kind"):
        list_catalog(reader, cast(CatalogKind, "bogus"))
    with pytest.raises(ValueError, match="offset"):
        list_catalog(reader, "parts", offset=-1)


@pytest.fixture
def generic_owner_reader(tmp_path: Path) -> Iterator[IndexReader]:
    """Yield a tiny index whose module owner binds a mapped and an unmapped IOD (§5.9 edge)."""
    directory = tmp_path / "index"
    provider = FakeEmbedding(dim=DIM, seed=1)
    writer = IndexWriter.open(
        directory,
        dim=DIM,
        provider="fake",
        model="fake-8",
        fingerprint=FINGERPRINT,
        edition=EDITION,
    )
    writer.insert_part(
        PartRecord(part=PART, edition=EDITION, title="Content Mapping Resource", xml_id="book3")
    )
    _section(writer, "sect_ct", role="iod")
    _section(writer, "sect_unmapped", role="iod")
    _section(writer, "sect_img", parent="sect_ct", role="module")
    ct = writer.insert_iod(IodRecord(part=PART, name="CT Image", title="CT", section_id="sect_ct"))
    unmapped = writer.insert_iod(
        IodRecord(part=PART, name="Invented IOD 99", title="Unmapped", section_id="sect_unmapped")
    )
    img = writer.insert_module(PART, "sect_img", "Image Pixel Module")
    for iod_id, iod_name in ((ct, "CT Image"), (unmapped, "Invented IOD 99")):
        writer.insert_iod_module(
            iod_id,
            img,
            IodModuleRecord(
                part=PART,
                iod_name=iod_name,
                ie="N",
                module_name="Image Pixel Module",
                usage="M",
                reference_id="",
                reference_targetdoc="",
            ),
        )
    writer.insert_usage(
        UsageRecord(
            part=PART,
            section_id="sect_img",
            anchor_id="u1",
            table_id="tbl_img",
            row_ord=0,
            owner_kind="module",
            owner_name="Image Pixel Module",
            tag_int=TAG,
            name="Patient's Name",
            type_code="1",
            description_md="Invented usage of a mixed-scope owner.",
        )
    )
    chunk = ChunkRecord(
        part=PART,
        section_id="sect_ct",
        anchor_id="anchor_0",
        kind=ChunkKind.NARRATIVE,
        ord=0,
        context_hdr="PS3.3",
        text="invented prose",
        embed_text="invented prose",
        token_count=3,
        content_hash="h0",
        is_generic=False,
        tags=(),
    )
    writer.insert_chunks([chunk], provider.embed([chunk.text]))
    compute_scopes(writer)
    writer.build_fts()
    writer.write_ready(FINGERPRINT)
    writer.close()
    instance = IndexReader.open(directory)
    try:
        yield instance
    finally:
        instance.close()


def test_lookup_tag_generic_owner_stays_under_filters(
    generic_owner_reader: IndexReader,
) -> None:
    """An owner bound to an unmapped IOD is generic (§5.9): its usages stay under any filter
    they do not satisfy while ``include_generic`` is set, and drop in the strict mode."""
    mr = lookup_tags(generic_owner_reader, TAG, modality="MR").results[0]
    assert len(mr.usages) == 1 and mr.usage_total == 1
    assert set(mr.usages[0].iods) == {"CT Image", "Invented IOD 99"}
    assert mr.usages[0].modalities == ["CT"]
    strict = lookup_tags(generic_owner_reader, TAG, modality="MR", include_generic=False).results[0]
    assert strict.usages == [] and strict.usage_total == 0
    ct = lookup_tags(generic_owner_reader, TAG, modality="CT").results[0]
    assert len(ct.usages) == 1 and ct.usage_total == 1
    iod = lookup_tags(generic_owner_reader, TAG, iod="ct image").results[0]
    assert len(iod.usages) == 1 and iod.usage_total == 1
