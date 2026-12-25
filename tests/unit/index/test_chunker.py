"""Unit tests of the It7 chunker: ``split_prose`` and ``build_chunks`` (plan §5.4, §5.7).

Every text below is invented; the tag numbers, keywords, captions and section labels are the
ones the plan itself quotes as examples. The token counter counts whitespace-separated words,
so every expectation is exact.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Final

import pytest

from dicom_docs_mcp.docbook.records import (
    AnchorRecord,
    CodeRecord,
    ContextGroupRecord,
    DataElementRecord,
    IncludeRecord,
    IodModuleRecord,
    IodRecord,
    PartRecord,
    PlaceholderElementRecord,
    Record,
    SectionRecord,
    SopClassRecord,
    TableRecord,
    UidRecord,
    UsageRecord,
    WarningRecord,
)
from dicom_docs_mcp.embedding.base import HashTokenCounter
from dicom_docs_mcp.index.chunker import (
    ChunkKind,
    ChunkPolicy,
    build_chunks,
    chunk_tags_tokens,
    split_prose,
)

PART: Final = "PS3.06"
SECTION_ID: Final = "sect_test"
LABEL: Final = "C.7.6.2"
TITLE: Final = "Invented Module Title"
HDR: Final = f"{PART} {LABEL} {TITLE}"
POINTER: Final = "structured table, see lookup tools"


class _WordCounter:
    """Token counter that counts whitespace-separated words; deterministic for tests."""

    def count_tokens(self, texts: Sequence[str]) -> list[int]:
        """Return one word count per text."""
        return [len(text.split()) for text in texts]


COUNTER = _WordCounter()
POLICY = ChunkPolicy(max_tokens=40, overlap_pct=12.0)


def _section(
    text_md: str = "",
    *,
    embed_prose: bool = True,
    label: str = LABEL,
    title: str = TITLE,
    section_id: str = SECTION_ID,
    part: str = PART,
) -> SectionRecord:
    """Return a section record with invented content; the keyword arguments replace fields."""
    return SectionRecord(
        part=part,
        section_id=section_id,
        kind="section",
        label=label,
        title=title,
        breadcrumb=f"{part} › {label} {title}".strip(),
        parent_id="",
        depth=1,
        ord=0,
        text_md=text_md,
        embed_prose=embed_prose,
        role="",
    )


def _table(
    role: str = "generic",
    header: tuple[str, ...] = (),
    rows: tuple[tuple[str, ...], ...] = (),
    table_id: str = "table_x",
    markdown: str = "",
) -> TableRecord:
    """Return a table record with invented content."""
    return TableRecord(
        part=PART,
        table_id=table_id,
        section_id=SECTION_ID,
        label="",
        caption="",
        role=role,
        header=header,
        rows=rows,
        markdown=markdown,
    )


def _usage(
    name: str = "Invented Name",
    tag_int: int = 0x00100010,
    type_code: str = "1",
    description_md: str = "Invented description.",
    anchor_id: str = "",
) -> UsageRecord:
    """Return an attribute usage record with invented content."""
    return UsageRecord(
        part=PART,
        section_id=SECTION_ID,
        anchor_id=anchor_id,
        table_id="table_x",
        row_ord=0,
        owner_kind="module",
        owner_name="Invented Module",
        tag_int=tag_int,
        name=name,
        type_code=type_code,
        description_md=description_md,
    )


def _data_element(
    name: str = "Invented Name",
    tag_str: str = "(0010,0010)",
    tag_int: int = 0x00100010,
    vr: str = "CS",
    vm: str = "1",
    retired: bool = False,
    anchor_id: str = "",
) -> DataElementRecord:
    """Return a registry row record with invented content."""
    return DataElementRecord(
        tag_int=tag_int,
        group_n=0x0010,
        element_n=0x0010,
        tag_str=tag_str,
        name=name,
        keyword="InventedName",
        vr=vr,
        vm=vm,
        registry="data",
        retired=retired,
        part=PART,
        section_id=SECTION_ID,
        anchor_id=anchor_id,
    )


def _placeholder(
    name: str = "Invented Placeholder",
    tag_str: str = "(50xx,xxxx)",
    anchor_id: str = "",
) -> PlaceholderElementRecord:
    """Return a placeholder registry row record with invented content."""
    return PlaceholderElementRecord(
        part=PART,
        section_id=SECTION_ID,
        anchor_id=anchor_id,
        tag_str=tag_str,
        name=name,
        keyword="InventedPlaceholder",
        vr="",
        vm="",
        registry="data",
    )


def _uid(
    name: str = "Invented UID Name",
    uid: str = "1.2.840.10008.1.2",
    uid_type: str = "SOP Class",
    anchor_id: str = "",
) -> UidRecord:
    """Return a UID row record with invented content."""
    return UidRecord(
        part=PART,
        section_id=SECTION_ID,
        table_id="table_u",
        anchor_id=anchor_id,
        uid=uid,
        name=name,
        uid_type=uid_type,
    )


def _context_group(
    cid: str = "CID 29",
    title: str = "Invented Group Title",
    description_md: str = "Invented group description.",
) -> ContextGroupRecord:
    """Return a context group record with invented content."""
    return ContextGroupRecord(
        part=PART,
        cid=cid,
        title=title,
        uid="1.0.5.0",
        keyword="InventedKeyword",
        section_id=SECTION_ID,
        description_md=description_md,
    )


def _code(
    cid: str = "CID 29",
    code_value: str = "1",
    scheme: str = "DCM",
    meaning: str = "Invented meaning",
) -> CodeRecord:
    """Return a code record with invented content."""
    return CodeRecord(
        part=PART,
        cid=cid,
        code_value=code_value,
        scheme=scheme,
        meaning=meaning,
        retired=False,
    )


# --- split_prose ------------------------------------------------------------------------------


def test_split_prose_token_cap_holds_with_reserved_prefix() -> None:
    """Every chunk holds at most ``max_tokens - reserved_tokens`` tokens."""
    text = " ".join(f"w{i}" for i in range(30))
    chunks = split_prose(text, 10, 0.0, COUNTER, reserved_tokens=4)
    assert chunks
    for chunk_text, _offset in chunks:
        assert len(chunk_text.split()) <= 6


def test_split_prose_keeps_blocks_whole_and_splits_between_them() -> None:
    """Blocks stay whole and chunks split between blocks when they do not fit together."""
    text = "alpha beta gamma\n\ndelta epsilon zeta"
    chunks = split_prose(text, 4, 0.0, COUNTER)
    assert [chunk_text.strip() for chunk_text, _offset in chunks] == [
        "alpha beta gamma",
        "delta epsilon zeta",
    ]


def test_split_prose_splits_a_long_block_at_sentence_boundaries() -> None:
    """A block over the budget is split at its sentence boundaries."""
    first = "First invented sentence."
    second = "Second invented sentence."
    text = f"{first} {second} {first} {second}"
    chunks = split_prose(text, 4, 0.0, COUNTER)
    assert [chunk_text.strip() for chunk_text, _offset in chunks] == [
        first,
        second,
        first,
        second,
    ]


def test_split_prose_hard_splits_a_sentence_longer_than_the_budget() -> None:
    """A sentence over the budget is hard-split at token boundaries and covers the text."""
    text = " ".join(f"tok{i}" for i in range(20))
    chunks = split_prose(text, 5, 0.0, COUNTER)
    assert chunks
    for chunk_text, _offset in chunks:
        assert len(chunk_text.split()) <= 5
    assert "".join(chunk_text for chunk_text, _offset in chunks) == text


def test_split_prose_offsets_point_at_the_chunk_start() -> None:
    """The offset of a chunk is its start in the text; chunks are contiguous."""
    text = "alpha beta gamma delta epsilon zeta"
    chunks = split_prose(text, 4, 0.0, COUNTER)
    assert len(chunks) == 2
    assert chunks[0][1] == 0
    assert chunks[1][1] > chunks[0][1]
    assert chunks[0][0] == text[: len(chunks[0][0])]


def test_split_prose_overlaps_consecutive_chunks() -> None:
    """Consecutive chunks share a suffix/prefix of up to ``overlap_pct`` % of the smaller."""
    blocks = [" ".join(f"b{i}w{j}" for j in range(6)) for i in range(4)]
    text = "\n\n".join(blocks)
    chunks = split_prose(text, 8, 50.0, COUNTER)
    assert len(chunks) == 4
    for chunk_text, _offset in chunks:
        assert len(chunk_text.split()) <= 8
    for (first_text, _), (second_text, _) in zip(chunks, chunks[1:], strict=False):
        first_words = first_text.split()
        second_words = second_text.split()
        shared = 0
        for length in range(1, min(len(first_words), len(second_words)) + 1):
            if first_words[-length:] == second_words[:length]:
                shared = length
        assert 1 <= shared <= 3


def test_split_prose_overlapped_offsets_are_exact() -> None:
    """With overlap, every offset points at the start of its returned chunk text."""
    blocks = [" ".join(f"b{i}w{j}" for j in range(6)) for i in range(4)]
    text = "\n\n".join(blocks)
    chunks = split_prose(text, 8, 50.0, COUNTER)
    assert len(chunks) == 4
    overlaps = any(
        first.split()[-length:] == second.split()[:length]
        for (first, _), (second, _) in zip(chunks, chunks[1:], strict=False)
        for length in range(1, 4)
    )
    assert overlaps
    for chunk_text, offset in chunks:
        assert text[offset : offset + len(chunk_text)] == chunk_text


def test_split_prose_cap_holds_for_the_joined_chunk_text() -> None:
    """The cap is checked on the joined chunk text, not on the sum of the piece counts."""
    counter = HashTokenCounter()
    text = "ab\n\ncd\n\nef\n\ngh\n\nij"
    chunks = split_prose(text, 4, 0.0, counter)
    assert len(chunks) == 2
    for chunk_text, _offset in chunks:
        assert counter.count_tokens([chunk_text])[0] <= 4


def test_split_prose_empty_text_gives_no_chunks() -> None:
    """Empty and whitespace-only text give no chunks."""
    assert split_prose("", 10, 12.0, COUNTER) == []
    assert split_prose("  \n\n  ", 10, 12.0, COUNTER) == []


def test_split_prose_single_short_block_is_one_chunk() -> None:
    """A single short block is one chunk at offset 0."""
    assert split_prose("one two three", 10, 12.0, COUNTER) == [("one two three", 0)]


def test_split_prose_rejects_invalid_overlap() -> None:
    """An overlap outside 0-50 raises ``ValueError``."""
    with pytest.raises(ValueError):
        split_prose("text", 10, 51.0, COUNTER)
    with pytest.raises(ValueError):
        split_prose("text", 10, -1.0, COUNTER)


def test_split_prose_rejects_reserved_at_or_above_the_budget() -> None:
    """A ``reserved_tokens`` filling or exceeding the budget raises instead of clamping."""
    with pytest.raises(ValueError, match="reserved_tokens"):
        split_prose("text", 10, 0.0, COUNTER, reserved_tokens=10)
    with pytest.raises(ValueError, match="max_tokens"):
        split_prose("text", 10, 0.0, COUNTER, reserved_tokens=11)


def test_split_prose_zero_overlap_keeps_chunks_disjoint() -> None:
    """With ``overlap_pct=0`` consecutive chunks share no token."""
    text = " ".join(f"word{i}" for i in range(12))
    chunks = split_prose(text, 4, 0.0, COUNTER)
    assert chunks
    for (first_text, _), (second_text, _) in zip(chunks, chunks[1:], strict=False):
        assert not set(first_text.split()) & set(second_text.split())


# --- ChunkPolicy ------------------------------------------------------------------------------


def test_chunk_policy_default_uses_eighty_five_percent_of_the_window() -> None:
    """The default policy takes 85 % of a known model window with 12 % overlap."""
    policy = ChunkPolicy.default(128)
    assert policy.max_tokens == 108
    assert policy.overlap_pct == 12.0


def test_chunk_policy_default_without_a_window_uses_the_fallback() -> None:
    """Without a model window the fallback budget applies and is configurable."""
    assert ChunkPolicy.default(None).max_tokens == 512
    assert ChunkPolicy.default(None, fallback_max_tokens=256).max_tokens == 256


def test_chunk_policy_rejects_invalid_values() -> None:
    """A budget below 1 and an overlap outside 0-50 raise ``ValueError``."""
    with pytest.raises(ValueError):
        ChunkPolicy(max_tokens=0, overlap_pct=12.0)
    with pytest.raises(ValueError):
        ChunkPolicy(max_tokens=10, overlap_pct=50.5)


# --- build_chunks: narrative ------------------------------------------------------------------


def test_build_chunks_counts_the_context_prefix() -> None:
    """The narrative chunk carries the context header and counts its tokens."""
    section = _section("Some invented prose words here.")
    chunks = build_chunks(section, [], POLICY, COUNTER)
    assert len(chunks) == 1
    chunk = chunks[0]
    assert chunk.kind is ChunkKind.NARRATIVE
    assert chunk.context_hdr == HDR
    assert chunk.text == "Some invented prose words here."
    assert chunk.embed_text == f"{HDR}\nSome invented prose words here."
    assert chunk.token_count == COUNTER.count_tokens([chunk.embed_text])[0]
    assert chunk.token_count <= POLICY.max_tokens
    assert chunk.is_generic is False


def test_build_chunks_omits_empty_parts_of_the_context_header() -> None:
    """An empty label and title leave them out of the context header."""
    section = _section("Some prose.", label="", title="")
    chunks = build_chunks(section, [], POLICY, COUNTER)
    assert chunks[0].context_hdr == PART


def test_build_chunks_token_cap_holds_with_the_prefix() -> None:
    """Every narrative chunk stays within the budget with its context prefix included."""
    text = " ".join(f"w{i}" for i in range(40))
    section = _section(text)
    policy = ChunkPolicy(max_tokens=12, overlap_pct=0.0)
    chunks = build_chunks(section, [], policy, COUNTER)
    assert len(chunks) > 1
    for chunk in chunks:
        assert chunk.token_count <= 12
        assert chunk.embed_text.startswith(f"{HDR}\n")


def test_build_chunks_pointer_only_section_has_no_narrative_chunk() -> None:
    """A section whose whole prose is a table pointer line produces no narrative chunk."""
    section = _section(f"[Table A — Invented Caption: {POINTER}]")
    chunks = build_chunks(section, [_table(role="attribute")], POLICY, COUNTER)
    assert chunks == []


def test_build_chunks_two_pointer_lines_have_no_narrative_chunk() -> None:
    """Several pointer lines are still no prose."""
    section = _section(f"[Table A — First: {POINTER}]\n\n[Table B — Second: {POINTER}]")
    assert build_chunks(section, [], POLICY, COUNTER) == []


def test_build_chunks_front_matter_is_not_embedded() -> None:
    """A section with ``embed_prose`` False gives no narrative chunk."""
    section = _section("Front matter prose.", embed_prose=False)
    assert build_chunks(section, [], POLICY, COUNTER) == []


def test_build_chunks_raises_when_the_header_fills_the_budget() -> None:
    """A context header that reaches the budget raises instead of yielding over-budget chunks."""
    section = _section("Some prose.", title=" ".join(f"w{i}" for i in range(20)))
    policy = ChunkPolicy(max_tokens=12, overlap_pct=0.0)
    with pytest.raises(ValueError, match="reserved_tokens"):
        build_chunks(section, [], policy, COUNTER)


# --- build_chunks: tables ---------------------------------------------------------------------


def test_build_chunks_small_generic_table_stays_in_prose() -> None:
    """A generic table within the §5.7 threshold gives no ``table_row`` chunk."""
    section = _section("Prose around the table.")
    table = _table(header=("Name", "VR"), rows=(("Name", "VR"), ("Invented", "CS")))
    chunks = build_chunks(section, [table], POLICY, COUNTER)
    assert [chunk.kind for chunk in chunks] == [ChunkKind.NARRATIVE]


def test_build_chunks_large_generic_table_becomes_table_row_chunks() -> None:
    """A generic table over 3 rows becomes one chunk per data row with the header prefix."""
    section = _section("")
    table = _table(
        header=("Name", "VR"),
        rows=(
            ("Name", "VR"),
            ("First invented row", "CS"),
            ("Second invented row", "LO"),
            ("Third invented row", "US"),
            ("Fourth invented row", "UT"),
        ),
        markdown="| Name | VR |",
    )
    chunks = build_chunks(section, [table], POLICY, COUNTER)
    rows = [chunk for chunk in chunks if chunk.kind is ChunkKind.TABLE_ROW]
    assert len(rows) == 4
    assert rows[0].text == "Name · VR: First invented row · CS"
    assert rows[0].embed_text == f"{HDR}\nName · VR: First invented row · CS"
    assert rows[0].anchor_id == "table_x"
    assert [chunk.ord for chunk in chunks] == [0, 1, 2, 3]


def test_build_chunks_large_table_by_token_threshold() -> None:
    """A table of few rows but over 250 tokens becomes ``table_row`` chunks."""
    section = _section("")
    long_cell = "x" * 900
    table = _table(
        header=("Value",),
        rows=(("Value",), (long_cell,)),
        markdown=f"| {long_cell} |",
    )
    chunks = build_chunks(section, [table], POLICY, HashTokenCounter())
    rows = [chunk for chunk in chunks if chunk.kind is ChunkKind.TABLE_ROW]
    assert len(rows) == 1


def test_build_chunks_generic_table_row_threshold_boundary() -> None:
    """Exactly 3 rows stay in the prose; the 4th row turns the table into ``table_row`` chunks."""
    section = _section("")
    three = _table(
        header=("Name", "VR"), rows=(("Name", "VR"), ("First invented", "CS"), ("Second", "LO"))
    )
    assert build_chunks(section, [three], POLICY, COUNTER) == []
    four = _table(
        header=("Name", "VR"),
        rows=(("Name", "VR"), ("First invented", "CS"), ("Second", "LO"), ("Third", "US")),
    )
    chunks = build_chunks(section, [four], POLICY, COUNTER)
    assert [chunk.kind for chunk in chunks] == [ChunkKind.TABLE_ROW] * 3


# --- build_chunks: row formats ----------------------------------------------------------------


def test_build_chunks_attribute_row_formats() -> None:
    """The ``attribute_row`` text omits its empty parts gracefully."""
    section = _section("")
    records = [
        _usage(),
        _usage(type_code=""),
        _usage(description_md=""),
        _usage(name=""),
        _usage(type_code="", description_md=""),
    ]
    chunks = build_chunks(section, records, POLICY, COUNTER)
    assert [chunk.text for chunk in chunks] == [
        "Invented Name (0010,0010) Type 1: Invented description.",
        "Invented Name (0010,0010): Invented description.",
        "Invented Name (0010,0010) Type 1",
        "(0010,0010) Type 1: Invented description.",
        "Invented Name (0010,0010)",
    ]
    assert all(chunk.kind is ChunkKind.ATTRIBUTE_ROW for chunk in chunks)
    assert chunks[0].anchor_id == SECTION_ID
    anchored = build_chunks(section, [_usage(anchor_id="row_9")], POLICY, COUNTER)
    assert anchored[0].anchor_id == "row_9"


def test_build_chunks_registry_entry_formats() -> None:
    """The ``registry_entry`` text carries VR, VM and the retired flag; placeholders have none."""
    section = _section("")
    chunks = build_chunks(
        section,
        [
            _data_element(),
            _data_element(retired=True),
            _data_element(vr="", vm=""),
            _placeholder(),
        ],
        POLICY,
        COUNTER,
    )
    assert [chunk.text for chunk in chunks] == [
        "Invented Name (0010,0010) VR CS VM 1",
        "Invented Name (0010,0010) VR CS VM 1 (retired)",
        "Invented Name (0010,0010)",
        "Invented Placeholder (50xx,xxxx)",
    ]
    assert all(chunk.kind is ChunkKind.REGISTRY_ENTRY for chunk in chunks)


def test_build_chunks_uid_entry_formats() -> None:
    """The ``uid_entry`` text omits its empty parts gracefully."""
    section = _section("")
    chunks = build_chunks(section, [_uid(), _uid(uid_type=""), _uid(name="")], POLICY, COUNTER)
    assert [chunk.text for chunk in chunks] == [
        "Invented UID Name (1.2.840.10008.1.2): SOP Class",
        "Invented UID Name (1.2.840.10008.1.2)",
        "(1.2.840.10008.1.2): SOP Class",
    ]
    assert all(chunk.kind is ChunkKind.UID_ENTRY for chunk in chunks)


def test_build_chunks_code_group_and_code_formats() -> None:
    """``code_group`` chunks always come; ``code`` chunks only with ``embed_codes``."""
    section = _section("")
    records = [_context_group(), _context_group(description_md=""), _code(), _code(scheme="")]
    chunks = build_chunks(section, records, POLICY, COUNTER)
    assert [chunk.text for chunk in chunks] == [
        "CID 29 Invented Group Title: Invented group description.",
        "CID 29 Invented Group Title",
    ]
    assert [chunk.kind for chunk in chunks] == [ChunkKind.CODE_GROUP, ChunkKind.CODE_GROUP]

    code_chunks = build_chunks(section, records, POLICY, COUNTER, embed_codes=True)
    assert [chunk.text for chunk in code_chunks] == [
        "CID 29 Invented Group Title: Invented group description.",
        "CID 29 Invented Group Title",
        "CID 29 1 (DCM): Invented meaning",
        "CID 29 1: Invented meaning",
    ]
    assert [chunk.kind for chunk in code_chunks[2:]] == [ChunkKind.CODE, ChunkKind.CODE]


# --- build_chunks: tags, hashes, order, anchors ------------------------------------------------


def test_build_chunks_extracts_tags_from_the_text() -> None:
    """Tags come from parenthesized and bare mentions of the chunk text, sorted and distinct."""
    section = _section("Mentions (0010,0010) and 7fe0,0010 and (0010,0010) again in prose.")
    chunks = build_chunks(section, [], POLICY, COUNTER)
    assert chunks[0].tags == (0x00100010, 0x7FE00010)


def test_build_chunks_content_hash_is_stable_and_distinct() -> None:
    """The content hash is stable across calls and differs for different texts."""
    section = _section("Stable prose for hashing.")
    first = build_chunks(section, [], POLICY, COUNTER)
    second = build_chunks(section, [], POLICY, COUNTER)
    assert [chunk.content_hash for chunk in first] == [chunk.content_hash for chunk in second]
    assert len(first[0].content_hash) == 64
    other = build_chunks(_section("Different invented prose."), [], POLICY, COUNTER)
    assert first[0].content_hash != other[0].content_hash


def test_build_chunks_content_hash_differs_when_only_ord_differs() -> None:
    """Two chunks with the same part, section, kind and text hash differently when ``ord``
    differs."""
    section = _section("")
    chunks = build_chunks(
        section, [_usage(name="Same Name"), _usage(name="Same Name")], POLICY, COUNTER
    )
    assert chunks[0].text == chunks[1].text
    assert chunks[0].ord != chunks[1].ord
    assert chunks[0].content_hash != chunks[1].content_hash


def test_build_chunks_ord_counts_from_zero_in_document_order() -> None:
    """``ord`` counts the returned chunks from 0; narrative chunks come first."""
    section = _section(" ".join(f"w{i}" for i in range(30)))
    policy = ChunkPolicy(max_tokens=12, overlap_pct=0.0)
    chunks = build_chunks(section, [_usage()], policy, COUNTER)
    assert [chunk.ord for chunk in chunks] == list(range(len(chunks)))
    assert chunks[0].kind is ChunkKind.NARRATIVE
    assert chunks[-1].kind is ChunkKind.ATTRIBUTE_ROW


def test_build_chunks_anchor_id_comes_from_the_offsets() -> None:
    """A narrative chunk takes the ``xml_id`` whose offset falls inside its character range."""
    section = _section("alpha beta gamma delta epsilon zeta", label="", title="")
    policy = ChunkPolicy(max_tokens=5, overlap_pct=0.0)
    offsets = {"para_first": 2, "para_second": 20}
    chunks = build_chunks(section, [], policy, COUNTER, offsets=offsets)
    assert len(chunks) == 2
    assert chunks[0].anchor_id == "para_first"
    assert chunks[1].anchor_id == "para_second"


def test_build_chunks_anchor_id_falls_back_to_the_section_id() -> None:
    """Without a matching offset the anchor id is the section id."""
    section = _section("alpha beta gamma delta epsilon zeta", label="", title="")
    policy = ChunkPolicy(max_tokens=5, overlap_pct=0.0)
    chunks = build_chunks(section, [], policy, COUNTER, offsets={"para_far": 500})
    assert len(chunks) == 2
    assert all(chunk.anchor_id == SECTION_ID for chunk in chunks)


def test_build_chunks_ignores_records_that_give_no_chunk() -> None:
    """Anchors, warnings, part and section records and structured tables give no chunk."""
    section = _section("Some prose.")
    records: list[Record] = [
        PartRecord(PART, "2026e", "Invented Part Title", "book_1"),
        AnchorRecord(PART, "para_x", "para", "", "", SECTION_ID),
        WarningRecord(PART, SECTION_ID, "Invented warning message."),
        _table(role="attribute"),
        IodRecord(
            part=PART,
            name="Invented IOD",
            title="Invented Title",
            section_id=SECTION_ID,
        ),
        IodModuleRecord(
            part=PART,
            iod_name="Invented IOD",
            ie="Invented IE",
            module_name="Invented Module",
            usage="M",
            reference_id="sect_x",
            reference_targetdoc="",
        ),
        SopClassRecord(
            part=PART,
            uid="1.2.840.10008.1.2",
            name="Invented SOP Class",
            iod_section_id="sect_iod",
            section_id=SECTION_ID,
        ),
        IncludeRecord(
            part=PART,
            parent_kind="macro",
            parent_section_id=SECTION_ID,
            target_id="table_y",
        ),
    ]
    chunks = build_chunks(section, records, POLICY, COUNTER)
    assert [chunk.kind for chunk in chunks] == [ChunkKind.NARRATIVE]


# --- chunk_tags_tokens --------------------------------------------------------------------------


def test_chunk_tags_tokens() -> None:
    """Packed tag values become ``t`` + 8 hex digits FTS tokens."""
    assert chunk_tags_tokens([0x00100010, 0x7FE00010]) == ("t00100010", "t7fe00010")
    assert chunk_tags_tokens([]) == ()
