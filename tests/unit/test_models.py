"""Result model tests of :mod:`dicom_docs_mcp.models` (plan §5.11; iteration It12).

Pure Pydantic tests: every result shape carries ``edition`` and ``update_available`` through
:class:`~dicom_docs_mcp.models.ToolResult`, enforces its §5.11 constraints at runtime and
serialises to and from JSON without loss. Invalid literal or bound violations are checked
through ``model_validate`` so the call sites stay type-correct.
"""

from __future__ import annotations

from typing import get_args

import pytest
from pydantic import ValidationError

from dicom_docs_mcp.models import (
    CatalogItem,
    CatalogKind,
    CatalogListing,
    SearchCodeMatch,
    SearchExtra,
    SearchFilters,
    SearchHit,
    SearchResult,
    SearchTagMatch,
    SectionRead,
    SectionRef,
    SectionTable,
    StatusIndex,
    StatusJob,
    StatusResult,
    StatusStorage,
    TagDefinition,
    TagLookupResult,
    TagLookupResults,
    TagMention,
    TagParsed,
    TagRegistry,
    TagUsage,
    ToolResult,
    UidLookupResult,
    UidLookupResults,
    UidSopClass,
    UpdateChanged,
    UpdateResult,
)


def _hit(**overrides: object) -> SearchHit:
    """Return a minimal valid search hit with the overrides applied."""
    fields: dict[str, object] = {
        "rank": 1,
        "score": 1.0,
        "sources": ["vector"],
        "part": "PS3.03",
        "section_label": "C.7-10",
        "section_title": "Image Pixel Module",
        "breadcrumb": "PS3.3 › C.7-10",
        "kind": "narrative",
        "snippet": "an invented snippet",
        "tags": ["(0010,0010)"],
        "anchor_id": "anchor_1",
        "section_id": "sect_img",
        "url": "",
        "extra": None,
    }
    fields.update(overrides)
    return SearchHit.model_validate(fields)


def test_tool_result_defaults() -> None:
    """Every result starts with no edition and no pending update."""
    result = ToolResult()
    assert result.edition is None and result.update_available is False


def test_search_hit_bounds() -> None:
    """The rank starts at 1 and the score stays within 0..1."""
    with pytest.raises(ValidationError):
        _hit(rank=0)
    with pytest.raises(ValidationError):
        _hit(score=1.5)
    with pytest.raises(ValidationError):
        _hit(score=-0.1)


def test_search_hit_source_literal() -> None:
    """A hit source is ``vector`` or ``keyword`` and nothing else."""
    hit = _hit()
    with pytest.raises(ValidationError):
        SearchHit.model_validate({**hit.model_dump(), "sources": ["bm25"]})


def test_search_filters_defaults() -> None:
    """The filter echo starts empty and keeps the generic chunks."""
    filters = SearchFilters()
    assert filters.part is None
    assert filters.modality is None
    assert filters.iod is None
    assert filters.include_generic is True


def test_search_result_defaults_and_carry() -> None:
    """The result carries edition and update flag and defaults the optional fields."""
    result = SearchResult(
        hits=[_hit()],
        filters=SearchFilters(modality="CT"),
        candidate_count=7,
        edition="2026z",
        update_available=True,
    )
    assert result.codes == [] and result.tag_match is None and result.degraded is None
    assert result.edition == "2026z" and result.update_available is True
    assert result.filters.modality == "CT" and result.candidate_count == 7


def test_search_result_degraded_literal() -> None:
    """The degraded mode is one of the two documented reasons, or nothing."""
    for mode in ("vector_unavailable", "no_vectors"):
        result = SearchResult.model_validate(
            {"hits": [], "filters": {}, "candidate_count": 0, "degraded": mode}
        )
        assert result.degraded == mode
    with pytest.raises(ValidationError):
        SearchResult.model_validate(
            {"hits": [], "filters": {}, "candidate_count": 0, "degraded": "broken"}
        )


def test_search_result_json_round_trip() -> None:
    """A full result serialises to JSON and parses back equal."""
    result = SearchResult(
        hits=[_hit(extra=SearchExtra(module="Image Pixel Module", iods=["CT Image"]))],
        codes=[
            SearchCodeMatch(
                cid="CID 7",
                title="Laterality",
                code_value="L",
                scheme="DCM",
                meaning="Left",
                url="",
            )
        ],
        tag_match=SearchTagMatch(
            tag_str="(0010,0010)", name="Patient's Name", keyword="PatientName", vr="PN"
        ),
        filters=SearchFilters(part="PS3.03", modality="CT", iod="CT Image"),
        candidate_count=7,
        edition="2026z",
    )
    parsed = SearchResult.model_validate_json(result.model_dump_json())
    assert parsed == result
    assert parsed.hits[0].extra is not None
    assert parsed.hits[0].extra.module == "Image Pixel Module"
    assert parsed.codes[0].meaning == "Left"
    assert parsed.tag_match is not None and parsed.tag_match.keyword == "PatientName"


def test_tag_lookup_result_shapes() -> None:
    """The tag lookup shapes carry the registry row, usages, definitions and mentions."""
    parsed = TagParsed(tag_int=0x00100010, tag_str="(0010,0010)", match_kind="registry")
    registry = TagRegistry(
        name="Patient's Name",
        keyword="PatientName",
        vr="PN",
        vm="1",
        retired=False,
        registry="data",
        part="PS3.03",
        section_label="6-1",
        url="",
    )
    usage = TagUsage(
        part="PS3.03",
        owner_kind="module",
        owner="Image Pixel Module",
        type_code="1",
        description="An invented description.",
        iods=["CT Image"],
        iod_count=1,
        modalities=["CT"],
        section_label="C.7-10",
        url="",
    )
    definition = TagDefinition(
        part="PS3.03", section_label="C.7-10", title="Module", text_md="Definition.", url=""
    )
    mention = TagMention(
        part="PS3.03", section_label="C.7-10", title="Module", snippet="Snippet.", url=""
    )
    result = TagLookupResult(
        input="(0010,0010)",
        parsed=parsed,
        registry=registry,
        usages=[usage],
        usage_total=1,
        definitions=[definition],
        mentions=[mention],
    )
    assert result.hint is None
    assert result.usages[0].iod_count == 1 and result.mentions[0].snippet == "Snippet."
    empty = TagLookupResult(
        input="(9999,9999)", parsed=TagParsed(tag_str="", match_kind="not_found"), usage_total=0
    )
    assert empty.usages == [] and empty.definitions == [] and empty.mentions == []
    assert empty.registry is None and empty.hint is None


def test_tag_lookup_result_requires_usage_total() -> None:
    """The usage total before the cap is required."""
    with pytest.raises(ValidationError):
        TagLookupResult.model_validate(
            {
                "input": "(0010,0010)",
                "parsed": {"tag_str": "(0010,0010)", "match_kind": "not_found"},
            }
        )


def test_tag_parsed_match_kind_literal() -> None:
    """The match kind is registry, retired or not_found."""
    for kind in ("registry", "retired", "not_found"):
        parsed = TagParsed.model_validate({"tag_str": "", "match_kind": kind})
        assert parsed.match_kind == kind
        assert parsed.tag_int is None and parsed.keyword is None
    with pytest.raises(ValidationError):
        TagParsed.model_validate({"tag_str": "", "match_kind": "bogus"})


def test_tag_lookup_results_carry() -> None:
    """The result list carries the edition and update flag."""
    entry = TagLookupResult(
        input="(0010,0010)", parsed=TagParsed(tag_str="", match_kind="not_found"), usage_total=0
    )
    results = TagLookupResults(results=[entry], edition="2026z", update_available=False)
    parsed = TagLookupResults.model_validate_json(results.model_dump_json())
    assert parsed == results and parsed.edition == "2026z"


def test_uid_models() -> None:
    """The UID shapes carry the SOP class context as an optional block."""
    sop = UidSopClass(iod="CT Image", ps3_3_section="sect_ct", ps3_4_section="sect_sop")
    result = UidLookupResult(
        uid="1.2.840.10008.5.1.4.1.1.2",
        name="CT Image Storage",
        uid_type="SOP Class",
        part="PS3.03",
        section_label="B.5-1",
        title="Standard SOP Classes",
        url="",
        sop_class=sop,
    )
    assert result.sop_class is not None and result.sop_class.iod == "CT Image"
    plain = UidLookupResult(
        uid="1.2.840.10008.1.1",
        name="Verification",
        uid_type="SOP Class",
        part="PS3.03",
        section_label="B.5-1",
        title="Standard SOP Classes",
        url="",
    )
    assert plain.sop_class is None
    listing = UidLookupResults(results=[result])
    assert listing.edition is None and listing.update_available is False


def test_section_read_models() -> None:
    """The section shape carries the refs, the tables and the paging fields."""
    section = SectionRead(
        part="PS3.03",
        section_id="sect_img",
        label="C.7-10",
        title="Image Pixel Module",
        breadcrumb="PS3.3 › C.7-10",
        parent=SectionRef(label="C.7", title="Modules", section_id="sect_ct"),
        children=[SectionRef(label="C.7-10.1", title="Sub", section_id="sect_sub")],
        text_md="Prose.",
        tables=[SectionTable(label="C.7-10", caption="Attributes", markdown="| Tag |")],
        char_count=6,
        next_offset=40000,
        url="",
    )
    assert section.parent is not None and section.parent.section_id == "sect_ct"
    assert len(section.children) == 1 and section.next_offset == 40000
    top = SectionRead(
        part="PS3.03",
        section_id="sect_plain",
        label="6",
        title="Registry",
        breadcrumb="PS3.3 › 6",
        text_md="Prose.",
        char_count=6,
        url="",
    )
    assert top.parent is None and top.children == [] and top.tables == []
    assert top.next_offset is None


def test_catalog_kind_values() -> None:
    """The catalog kind covers exactly the seven documented listings."""
    assert set(get_args(CatalogKind)) == {
        "parts",
        "modalities",
        "iods",
        "modules",
        "macros",
        "context_groups",
        "uid_types",
    }


def test_catalog_listing_shapes() -> None:
    """The listing carries the page metadata; the item fields beyond id and name are optional."""
    item = CatalogItem(id="CT Image", name="CT Image", title="CT", chunk_count=4)
    listing = CatalogListing(kind="iods", total=2, offset=0, items=[item])
    assert listing.edition is None and listing.update_available is False
    bare = CatalogItem(id="CT", name="CT")
    assert bare.title is None and bare.label is None and bare.chunk_count is None
    assert bare.iod_count is None and bare.code_count is None
    empty = CatalogListing(kind="parts", total=0, offset=0)
    assert empty.items == []


def test_status_models() -> None:
    """The status shape carries the index state, the job and the storage paths."""
    index = StatusIndex(status="ready", key="2026z-abcd1234", chunk_count=7)
    job = StatusJob(stage="finalize", done=2, total=4, message="scopes")
    storage = StatusStorage(xml_dir="xml", cache_dir="cache", config_path=None)
    status = StatusResult(index=index, job=job, storage=storage, edition="2026z")
    assert status.index.status == "ready" and status.job is not None
    assert status.job.done == 2 and status.storage.config_path is None
    assert status.unmapped_iods == [] and status.remote_edition is None
    with pytest.raises(ValidationError):
        StatusIndex.model_validate({"status": "broken"})


def test_update_models() -> None:
    """The update shape starts idle and reports what a build changed."""
    update = UpdateResult(started=True, edition="2026z")
    assert update.already_running is False and update.up_to_date is False
    assert update.job is None and update.previous_edition is None and update.changed is None
    assert update.error is None and update.retry_after_seconds is None
    changed = UpdateChanged(downloaded_files=2, reused_files=1, chunks_embedded=100)
    filled = UpdateResult(already_running=True, changed=changed, previous_edition="2025d")
    assert filled.changed is not None and filled.changed.chunks_embedded == 100
    assert filled.previous_edition == "2025d" and filled.edition is None
