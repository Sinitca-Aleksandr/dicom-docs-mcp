"""Structure-aware chunking of the extractor records (plan §5.4, §5.7; iteration It7).

:func:`build_chunks` turns one :class:`~dicom_docs_mcp.docbook.records.SectionRecord` and the
records of its section into :class:`ChunkRecord` values: narrative chunks from the section
prose, ``table_row`` chunks from large generic tables and one chunk per attribute usage, data
element, UID, context group or code. :func:`split_prose` does the prose splitting: at block
boundaries first, then at sentence boundaries, then at token boundaries, under a token budget
that reserves room for the context header. :func:`chunk_tags_tokens` builds the FTS ``tags``
tokens of plan §5.7. Pure functions only: no I/O, no module-level mutable state.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Final, Protocol, runtime_checkable

from dicom_docs_mcp.docbook.records import (
    TABLE_POINTER,
    CodeRecord,
    ContextGroupRecord,
    DataElementRecord,
    PlaceholderElementRecord,
    Record,
    SectionRecord,
    TableRecord,
    UidRecord,
    UsageRecord,
)
from dicom_docs_mcp.domain.tags import Tag, find_tags

__all__ = [
    "ChunkKind",
    "ChunkPolicy",
    "ChunkRecord",
    "TokenCounter",
    "build_chunks",
    "chunk_tags_tokens",
    "split_prose",
]

_TABLE_ROW_TOKEN_THRESHOLD: Final = 250
"""A generic table above this token count becomes ``table_row`` chunks (plan §5.7)."""

_TABLE_ROW_ROW_THRESHOLD: Final = 3
"""A generic table with more rows than this becomes ``table_row`` chunks (plan §5.7)."""

_DEFAULT_FALLBACK_MAX_TOKENS: Final = 512
"""Token budget when the model window is unknown (plan §5.7, brief of It7)."""

_BLOCK_SEPARATOR: Final = re.compile(r"(\n\s*\n)")
"""Blank-line-separated block separator; kept as a capture group to stay exact."""

_SENTENCE_END: Final = re.compile(r"""[.!?]+["')\]]*\s+""")
"""Sentence end: closing punctuation, optional closing quotes or brackets, then whitespace."""


class ChunkKind(StrEnum):
    """Kind of a chunk (plan §5.4, table ``chunks``)."""

    NARRATIVE = "narrative"
    """Prose of a section, context header included in ``embed_text``."""

    ATTRIBUTE_ROW = "attribute_row"
    """One row of an attribute table: one use of one data element."""

    TABLE_ROW = "table_row"
    """One row of a large generic table, header row as prefix."""

    REGISTRY_ENTRY = "registry_entry"
    """One row of a data element registry, including a placeholder row."""

    UID_ENTRY = "uid_entry"
    """One row of a UID table."""

    CODE_GROUP = "code_group"
    """One CID context group with its description."""

    CODE = "code"
    """One code of a context group; only when the caller enables per-code embedding."""


@dataclass(frozen=True, slots=True)
class ChunkRecord:
    """One searchable chunk of a section (plan §5.4, table ``chunks``, without ``chunk_id``).

    ``chunk_id`` is assigned sequentially by the store (plan §5.5, iteration It9).
    """

    part: str
    """Canonical part id of the section the chunk comes from."""

    section_id: str
    """``section_id`` of the section the chunk comes from."""

    anchor_id: str
    """First ``xml:id`` inside the chunk of a narrative, the record's own anchor id of a row
    chunk, else the ``section_id``."""

    kind: ChunkKind
    """Kind of the chunk."""

    ord: int
    """0-based index of the chunk in document order within the chunks of this section."""

    context_hdr: str
    """Context header ``"{part} {label} {title}"`` without its empty parts (plan §5.7)."""

    text: str
    """The chunk text as stored and searched."""

    embed_text: str
    """``context_hdr`` + newline + ``text``; the token budget applies to this whole string."""

    token_count: int
    """Token count of ``embed_text``."""

    content_hash: str
    """Stable sha256 hex digest of ``(part, section_id, kind, ord, text)``."""

    is_generic: bool
    """Whether the chunk is generic; always False here, the scope layer of It12 overrides it."""

    tags: tuple[int, ...]
    """Sorted distinct packed tag values of every ``(gggg,eeee)`` in ``text`` (plan §5.7)."""


@runtime_checkable
class TokenCounter(Protocol):
    """Counts the tokens of texts; an :class:`~dicom_docs_mcp.embedding.base.EmbeddingProvider`
    satisfies it structurally."""

    def count_tokens(self, texts: Sequence[str]) -> list[int]:
        """Return one token count per text, in the order of ``texts``."""
        ...


@dataclass(frozen=True, slots=True)
class ChunkPolicy:
    """Token budget and overlap of the chunker (plan §5.7)."""

    max_tokens: int
    """Token budget for the whole ``embed_text`` of a chunk, context header included."""

    overlap_pct: float
    """Overlap between consecutive prose chunks, a percentage of the smaller chunk (0-50)."""

    def __post_init__(self) -> None:
        """Reject a budget below 1 token and an overlap outside 0-50 percent."""
        if self.max_tokens < 1:
            raise ValueError(f"ChunkPolicy.max_tokens must be at least 1, got {self.max_tokens}")
        if not 0.0 <= self.overlap_pct <= 50.0:
            raise ValueError(f"ChunkPolicy.overlap_pct must be within 0-50, got {self.overlap_pct}")

    @classmethod
    def default(
        cls,
        model_max_tokens: int | None,
        *,
        fallback_max_tokens: int = _DEFAULT_FALLBACK_MAX_TOKENS,
    ) -> ChunkPolicy:
        """Return the policy of plan §5.7: 85 % of the model window when it is known, else
        ``fallback_max_tokens``, with 12 % overlap."""
        max_tokens = (
            fallback_max_tokens if model_max_tokens is None else int(0.85 * model_max_tokens)
        )
        return cls(max_tokens=max_tokens, overlap_pct=12.0)


def chunk_tags_tokens(tags: Sequence[int]) -> tuple[str, ...]:
    """Return the FTS ``tags`` tokens of packed tag values: ``0x00100010`` gives ``t00100010``
    (plan §5.7, table ``chunks_fts``)."""
    return tuple(f"t{tag:08x}" for tag in tags)


def split_prose(
    text: str,
    max_tokens: int,
    overlap_pct: float,
    counter: TokenCounter,
    *,
    reserved_tokens: int = 0,
) -> list[tuple[str, int]]:
    """Split ``text`` into chunks of at most ``max_tokens - reserved_tokens`` tokens.

    Blocks (blank-line separated) stay whole when they fit; a block that does not fit is split
    at sentence boundaries and a sentence that still does not fit at token boundaries.
    Consecutive chunks overlap by up to ``overlap_pct`` % of the smaller chunk's tokens, and
    every chunk stays within the budget with the overlap included. ``reserved_tokens`` reserves
    room for a context header the caller adds later (plan §5.7); ``reserved_tokens`` must be
    below ``max_tokens``. Every returned pair is
    ``(chunk_text, start_char_offset_in_text)`` and ``chunk_text`` is an exact substring of
    ``text``. Empty text gives no chunks.
    """
    if not 0.0 <= overlap_pct <= 50.0:
        raise ValueError(f"overlap_pct must be within 0-50, got {overlap_pct}")
    if reserved_tokens >= max_tokens:
        raise ValueError(
            f"reserved_tokens ({reserved_tokens}) must be below max_tokens ({max_tokens}), "
            "the context header alone would fill or exceed the chunk budget"
        )
    if not text.strip():
        return []
    budget = max_tokens - reserved_tokens
    pieces = _pieces(text, budget, counter)
    return _pack(pieces, budget, overlap_pct, counter)


def build_chunks(
    section: SectionRecord,
    records: Sequence[Record],
    policy: ChunkPolicy,
    counter: TokenCounter,
    *,
    offsets: Mapping[str, int] | None = None,
    embed_codes: bool = False,
) -> list[ChunkRecord]:
    """Return the chunks of ``section`` from its prose and its ``records`` (plan §5.7).

    ``records`` must be the records of this section, in document order; records that give no
    chunk (anchors, warnings, part and section records, structured tables, IOD and SOP class
    records, includes) are ignored. Narrative chunks come first, then one chunk per record.
    ``offsets`` is the ``{xml_id: char_offset}`` map of
    :func:`~dicom_docs_mcp.docbook.render.render_blocks` for the narrative anchors;
    ``embed_codes`` enables one ``code`` chunk per :class:`CodeRecord` (the ``index.embed_codes``
    flag of §5.10 is decided by the caller). ``is_generic`` is False for every chunk and
    ``chunk_id`` is not set here (the store of It9 assigns it).
    """
    context_hdr = _context_header(section.part, section.label, section.title)
    items: list[tuple[ChunkKind, str, str]] = []
    if section.embed_prose and not _is_pointer_only(section.text_md):
        items.extend(_narrative_items(section, policy, counter, offsets))
    for record in records:
        items.extend(_record_items(record, section, counter, embed_codes))
    embed_texts = [f"{context_hdr}\n{text}" for _kind, _anchor, text in items]
    token_counts = counter.count_tokens(embed_texts) if embed_texts else []
    return [
        ChunkRecord(
            part=section.part,
            section_id=section.section_id,
            anchor_id=anchor_id,
            kind=kind,
            ord=ord_,
            context_hdr=context_hdr,
            text=text,
            embed_text=embed_text,
            token_count=token_counts[ord_],
            content_hash=_content_hash(section.part, section.section_id, kind, ord_, text),
            is_generic=False,
            tags=tuple(sorted({tag.as_int for tag in find_tags(text)})),
        )
        for ord_, ((kind, anchor_id, text), embed_text) in enumerate(
            zip(items, embed_texts, strict=True)
        )
    ]


def _context_header(part: str, label: str, title: str) -> str:
    """Return ``"{part} {label} {title}"`` with its empty parts omitted (plan §5.7)."""
    return " ".join(value for value in (part.strip(), label.strip(), title.strip()) if value)


def _is_pointer_only(text_md: str) -> bool:
    """Return True when ``text_md`` is empty or holds table pointer lines only (no prose)."""
    stripped = text_md.strip()
    if not stripped:
        return True
    return all(_is_pointer_line(line) for line in stripped.splitlines() if line.strip())


def _is_pointer_line(line: str) -> bool:
    """Return True when ``line`` is a table pointer line of
    :func:`~dicom_docs_mcp.docbook.roles.table_pointer`."""
    stripped = line.strip()
    return stripped.startswith("[") and stripped.endswith("]") and TABLE_POINTER in stripped


def _narrative_items(
    section: SectionRecord,
    policy: ChunkPolicy,
    counter: TokenCounter,
    offsets: Mapping[str, int] | None,
) -> list[tuple[ChunkKind, str, str]]:
    """Return the narrative items of ``section``, split under the budget with the header's room."""
    context_hdr = _context_header(section.part, section.label, section.title)
    reserved = counter.count_tokens([context_hdr + "\n"])[0] + 1
    items: list[tuple[ChunkKind, str, str]] = []
    for piece_text, piece_offset in split_prose(
        section.text_md,
        policy.max_tokens,
        policy.overlap_pct,
        counter,
        reserved_tokens=reserved,
    ):
        anchor_id = _anchor_in_range(
            offsets, piece_offset, piece_offset + len(piece_text), section.section_id
        )
        items.append((ChunkKind.NARRATIVE, anchor_id, piece_text))
    return items


def _anchor_in_range(offsets: Mapping[str, int] | None, start: int, end: int, fallback: str) -> str:
    """Return the ``xml_id`` whose offset falls inside ``[start, end)``, else ``fallback``."""
    if offsets:
        candidates = [
            (offset, xml_id) for xml_id, offset in offsets.items() if start <= offset < end
        ]
        if candidates:
            return min(candidates)[1]
    return fallback


def _content_hash(part: str, section_id: str, kind: ChunkKind, ord_: int, text: str) -> str:
    """Return the stable sha256 hex digest of the chunk identity (plan §5.4 ``content_hash``)."""
    digest = hashlib.sha256()
    for value in (part, section_id, str(kind), str(ord_), text):
        digest.update(value.encode("utf-8"))
        digest.update(b"\x00")
    return digest.hexdigest()


def _record_items(
    record: Record,
    section: SectionRecord,
    counter: TokenCounter,
    embed_codes: bool,
) -> list[tuple[ChunkKind, str, str]]:
    """Return the ``(kind, anchor_id, text)`` items one record of the section gives."""
    match record:
        case TableRecord(role="generic"):
            return _generic_table_items(record, section, counter)
        case UsageRecord():
            return [(_usage_item(record, section))]
        case DataElementRecord():
            return [(_registry_item(record, section))]
        case PlaceholderElementRecord():
            return [(_placeholder_item(record, section))]
        case UidRecord():
            return [(_uid_item(record, section))]
        case ContextGroupRecord():
            return [(_code_group_item(record, section))]
        case CodeRecord() if embed_codes:
            return [(_code_item(record, section))]
        case _:
            return []


def _row_anchor(record_anchor_id: str, section: SectionRecord) -> str:
    """Return the record's own anchor id when it has one, else the section id."""
    return record_anchor_id or section.section_id


def _usage_item(record: UsageRecord, section: SectionRecord) -> tuple[ChunkKind, str, str]:
    """Return the ``attribute_row`` item of one usage (plan §5.7)."""
    tag_str = Tag.from_int(record.tag_int).as_str
    text = f"{record.name} {tag_str}" if record.name else tag_str
    if record.type_code:
        text += f" Type {record.type_code}"
    if record.description_md.strip():
        text += f": {record.description_md}"
    return ChunkKind.ATTRIBUTE_ROW, _row_anchor(record.anchor_id, section), text


def _registry_item(record: DataElementRecord, section: SectionRecord) -> tuple[ChunkKind, str, str]:
    """Return the ``registry_entry`` item of one registry row (plan §5.7)."""
    text = f"{record.name} {record.tag_str}" if record.name else record.tag_str
    if record.vr:
        text += f" VR {record.vr}"
    if record.vm:
        text += f" VM {record.vm}"
    if record.retired:
        text += " (retired)"
    return ChunkKind.REGISTRY_ENTRY, _row_anchor(record.anchor_id, section), text


def _placeholder_item(
    record: PlaceholderElementRecord, section: SectionRecord
) -> tuple[ChunkKind, str, str]:
    """Return the ``registry_entry`` item of one placeholder row; it has no VR or VM."""
    text = f"{record.name} {record.tag_str}" if record.name else record.tag_str
    return ChunkKind.REGISTRY_ENTRY, _row_anchor(record.anchor_id, section), text


def _uid_item(record: UidRecord, section: SectionRecord) -> tuple[ChunkKind, str, str]:
    """Return the ``uid_entry`` item of one UID row (plan §5.7)."""
    text = f"{record.name} ({record.uid})" if record.name else f"({record.uid})"
    if record.uid_type:
        text += f": {record.uid_type}"
    return ChunkKind.UID_ENTRY, _row_anchor(record.anchor_id, section), text


def _code_group_item(
    record: ContextGroupRecord, section: SectionRecord
) -> tuple[ChunkKind, str, str]:
    """Return the ``code_group`` item of one context group (plan §5.7)."""
    text = f"{record.cid} {record.title}".strip()
    if record.description_md.strip():
        text += f": {record.description_md}"
    return ChunkKind.CODE_GROUP, section.section_id, text


def _code_item(record: CodeRecord, section: SectionRecord) -> tuple[ChunkKind, str, str]:
    """Return the ``code`` item of one code of a context group."""
    text = f"{record.cid} {record.code_value}"
    if record.scheme:
        text += f" ({record.scheme})"
    if record.meaning:
        text += f": {record.meaning}"
    return ChunkKind.CODE, section.section_id, text


def _generic_table_items(
    table: TableRecord, section: SectionRecord, counter: TokenCounter
) -> list[tuple[ChunkKind, str, str]]:
    """Return the ``table_row`` items of a generic table above the §5.7 threshold, else none."""
    tokens = counter.count_tokens([table.markdown])[0]
    if len(table.rows) <= _TABLE_ROW_ROW_THRESHOLD and tokens <= _TABLE_ROW_TOKEN_THRESHOLD:
        return []
    header = " · ".join(table.header) if table.header else ""
    anchor_id = table.table_id if not table.table_id.startswith("auto_") else section.section_id
    items: list[tuple[ChunkKind, str, str]] = []
    for row in table.rows:
        if table.header and tuple(row) == table.header:
            continue
        if not any(cell.strip() for cell in row):
            continue
        body = " · ".join(row)
        text = f"{header}: {body}" if header else body
        items.append((ChunkKind.TABLE_ROW, anchor_id, text))
    return items


def _pieces(text: str, budget: int, counter: TokenCounter) -> list[tuple[str, int]]:
    """Return the atomic pieces of ``text`` as ``(piece, offset)`` pairs.

    A block that fits the budget stays one piece; a longer block is split at sentence
    boundaries and a sentence that still does not fit at token boundaries. Every piece holds
    at most ``budget`` tokens.
    """
    pieces: list[tuple[str, int]] = []
    for block, block_offset in _blocks(text):
        block_tokens = counter.count_tokens([block])[0]
        if block_tokens <= budget:
            pieces.append((block, block_offset))
            continue
        for sentence, sentence_offset in _sentences(block, block_offset):
            sentence_tokens = counter.count_tokens([sentence])[0]
            if sentence_tokens <= budget:
                pieces.append((sentence, sentence_offset))
                continue
            cursor = 0
            for part in _hard_split(sentence, budget, counter):
                pieces.append((part, sentence_offset + cursor))
                cursor += len(part)
    return pieces


def _blocks(text: str) -> list[tuple[str, int]]:
    """Return the blank-line-separated blocks of ``text`` as ``(block, offset)`` pairs.

    Every block is an exact substring of ``text``; the separator behind a block belongs to it,
    a whitespace-only block merges into the block before it and a leading one is dropped, so
    consecutive blocks stay contiguous.
    """
    parts = _BLOCK_SEPARATOR.split(text)
    blocks: list[tuple[str, int]] = []
    offset = 0
    for index in range(0, len(parts), 2):
        segment = parts[index]
        separator = parts[index + 1] if index + 1 < len(parts) else ""
        length = len(segment) + len(separator)
        if segment.strip():
            blocks.append((text[offset : offset + length], offset))
        elif blocks:
            previous_text, previous_offset = blocks[-1]
            blocks[-1] = (text[previous_offset : offset + length], previous_offset)
        offset += length
    return blocks


def _sentences(block: str, offset: int) -> list[tuple[str, int]]:
    """Return the sentences of ``block`` as ``(sentence, offset)`` pairs.

    A sentence ends after its closing punctuation and the whitespace behind it, so consecutive
    sentences are exact contiguous substrings of ``block``.
    """
    sentences: list[tuple[str, int]] = []
    start = 0
    for match in _SENTENCE_END.finditer(block):
        if block[start : match.end()].strip():
            sentences.append((block[start : match.end()], offset + start))
        start = match.end()
    if block[start:].strip():
        sentences.append((block[start:], offset + start))
    return sentences


def _hard_split(sentence: str, budget: int, counter: TokenCounter) -> list[str]:
    """Return ``sentence`` split into pieces of at most ``budget`` tokens.

    The pieces are proportional character slices; a piece that still holds too many tokens is
    split again, so the budget holds for every returned piece whatever the counter does.
    """
    total = counter.count_tokens([sentence])[0]
    if total <= budget or len(sentence) <= 1:
        return [sentence]
    parts = -(-total // budget)
    length = len(sentence)
    pieces: list[str] = []
    for index in range(parts):
        start = index * length // parts
        end = (index + 1) * length // parts
        if end > start:
            pieces.extend(_hard_split(sentence[start:end], budget, counter))
    return pieces or [sentence]


def _pack(
    pieces: list[tuple[str, int]],
    budget: int,
    overlap_pct: float,
    counter: TokenCounter,
) -> list[tuple[str, int]]:
    """Pack contiguous pieces into chunks of at most ``budget`` tokens and overlap them.

    A chunk joins its pieces while the joined text itself stays within the budget, so the cap
    holds for the chunk as stored, whatever the counter does between the pieces. Consecutive
    chunks overlap by up to ``overlap_pct`` % of the smaller chunk's tokens; the overlap never
    pushes a chunk above the budget.
    """
    chunks: list[tuple[int, str]] = []
    current_start = -1
    current_text = ""
    for piece_text, piece_offset in pieces:
        if current_start < 0:
            current_start = piece_offset
            current_text = piece_text
        elif counter.count_tokens([current_text + piece_text])[0] <= budget:
            current_text += piece_text
        else:
            chunks.append((current_start, current_text))
            current_start = piece_offset
            current_text = piece_text
    if current_start >= 0:
        chunks.append((current_start, current_text))

    result: list[tuple[str, int]] = []
    previous_start = 0
    previous_text = ""
    previous_tokens = 0
    for start, text in chunks:
        tokens = counter.count_tokens([text])[0]
        if overlap_pct > 0.0 and previous_text:
            target = int(overlap_pct * min(previous_tokens, tokens) / 100.0)
            suffix = _overlap_suffix(previous_text, text, target, budget, counter)
            if suffix:
                start = previous_start + len(previous_text) - len(suffix)
                text = suffix + text
                tokens = counter.count_tokens([text])[0]
        result.append((text, start))
        previous_start, previous_text, previous_tokens = start, text, tokens
    return result


def _overlap_suffix(
    previous_text: str, chunk_text: str, target_tokens: int, budget: int, counter: TokenCounter
) -> str:
    """Return the longest suffix of ``previous_text`` that may start ``chunk_text`` again.

    The suffix holds at most ``target_tokens`` tokens and the overlapped chunk stays within
    ``budget`` tokens; the empty suffix when no suffix qualifies.
    """
    if target_tokens <= 0 or not previous_text or not chunk_text:
        return ""
    best = ""
    low = 0
    high = len(previous_text)
    while low <= high:
        mid = (low + high) // 2
        candidate = previous_text[len(previous_text) - mid :] if mid else ""
        if (
            counter.count_tokens([candidate])[0] <= target_tokens
            and counter.count_tokens([candidate + chunk_text])[0] <= budget
        ):
            best = candidate
            low = mid + 1
        else:
            high = mid - 1
    return best
