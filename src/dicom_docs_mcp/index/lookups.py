"""Read lookups over the index: tags, UIDs, sections and catalogs (plan §5.11; iteration It12).

:func:`lookup_tags`, :func:`lookup_uids`, :func:`read_section` and :func:`list_catalog` answer
the read tools over a finished index and return the models of :mod:`dicom_docs_mcp.models`. The
output caps of §5.11 are applied here (usages, definitions, mentions, snippets, the 40000-character
section page and the catalog pages); the ``part`` / ``modality`` / ``iod`` filters of
:func:`lookup_tags` follow the scope semantics of §5.9 through
:func:`~dicom_docs_mcp.index.search.resolve_filters`. ``html_base_url`` builds the deep links;
an empty base leaves every ``url`` empty.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final, Literal

from dicom_docs_mcp.docbook.anchors import part_link
from dicom_docs_mcp.docbook.records import DataElementRecord, SectionRecord, UsageRecord
from dicom_docs_mcp.domain.modalities import MODALITY_CODES, validate_modality
from dicom_docs_mcp.domain.parts import parse_part
from dicom_docs_mcp.domain.tags import (
    Tag,
    TagParseError,
    classify_tag,
    looks_like_keyword,
    parse_tag,
)
from dicom_docs_mcp.domain.uids import parse_uid
from dicom_docs_mcp.index.reader import IndexReader, UidRow
from dicom_docs_mcp.index.search import CandidateSet, resolve_filters
from dicom_docs_mcp.models import (
    CatalogItem,
    CatalogKind,
    CatalogListing,
    SearchFilters,
    SectionRead,
    SectionRef,
    SectionTable,
    TagDefinition,
    TagLookupResult,
    TagLookupResults,
    TagMention,
    TagParsed,
    TagRegistry,
    TagUsage,
    UidLookupResult,
    UidLookupResults,
    UidSopClass,
)

__all__ = ["list_catalog", "lookup_tags", "lookup_uids", "read_section"]

logger: Final = logging.getLogger("dicom_docs_mcp.index.lookups")

_TAGS_LIMIT: Final = 50
"""Largest number of tag inputs one ``lookup_tags`` call takes (§5.11)."""

_MAX_USAGES_MAX: Final = 100
"""Largest ``max_usages`` one ``lookup_tags`` call takes (§5.11)."""

_MAX_DEFINITIONS: Final = 5
"""Largest number of definitions of one tag (§5.11)."""

_MAX_MENTIONS: Final = 15
"""Largest number of mentioning chunks of one tag (§5.11)."""

_USAGE_DESC_CHARS: Final = 600
"""Characters per usage description (§5.11)."""

_DEFINITION_CHARS: Final = 2500
"""Characters per definition text (§5.11)."""

_MENTION_SNIPPET_CHARS: Final = 500
"""Characters per mention snippet."""

_IOD_NAMES: Final = 8
"""Largest number of IOD names of one usage (§5.11)."""

_UID_LIMIT_MAX: Final = 100
"""Largest ``limit`` of :func:`lookup_uids` (§5.11)."""

_READ_MAX_CHARS: Final = 40000
"""Largest ``max_chars`` of :func:`read_section` (§5.11)."""

_CATALOG_LIMIT_MAX: Final = 1000
"""Largest ``limit`` of :func:`list_catalog` (§5.11)."""

_CATALOG_KINDS: Final[frozenset[str]] = frozenset(
    {"parts", "modalities", "iods", "modules", "macros", "context_groups", "uid_types"}
)
"""The seven catalog kinds of §5.11."""


@dataclass(frozen=True, slots=True)
class _OwnerScope:
    """The IOD scope of one attribute-table owner (module or macro) of plan §5.9."""

    iods: tuple[str, ...]
    """Names of the IODs the owner belongs to."""

    iod_count: int
    """Total number of those IODs."""

    modalities: tuple[str, ...]
    """Modality codes of those IODs, sorted."""

    generic: bool
    """Whether the scope holds an unmapped IOD, the ``is_generic`` case of plan §5.9."""


def _tag_values(tags: str | int | Sequence[str | int]) -> list[str | int]:
    """Return the tag inputs of one call as a list; a single value counts as one input."""
    values: list[str | int] = [tags] if isinstance(tags, (str, int)) else list(tags)
    if not 1 <= len(values) <= _TAGS_LIMIT:
        raise ValueError(f"lookup_tags needs 1..{_TAGS_LIMIT} tag inputs, got {len(values)}")
    return values


def _element_by_keyword(reader: IndexReader, keyword: str) -> DataElementRecord | None:
    """Return the registry row of a DICOM keyword, ``None`` when the registry has none."""
    row = (
        reader.connection()
        .execute(
            "SELECT tag_int FROM data_elements WHERE LOWER(keyword) = ? LIMIT 1",
            (keyword.lower(),),
        )
        .fetchone()
    )
    return reader.data_element(int(row[0])) if row is not None else None


def _parse_tag_input(reader: IndexReader, value: str | int) -> tuple[Tag | None, str | None]:
    """Return the tag of one lookup input and the hint of an input that is no known tag.

    A tag parses with :func:`~dicom_docs_mcp.domain.tags.parse_tag`; a keyword-shaped input is
    resolved against the registry and, failing that, against the repeating-group placeholder rows
    of §5.4; anything else gives the hint ``"unknown keyword"`` (§5.1, §5.11).
    """
    try:
        return parse_tag(value), None
    except TagParseError:
        pass
    text = value.strip() if isinstance(value, str) else ""
    if not looks_like_keyword(text):
        return None, "unknown keyword"
    element = _element_by_keyword(reader, text)
    if element is not None:
        return Tag.from_int(element.tag_int), None
    row = (
        reader.connection()
        .execute(
            "SELECT tag_str, name, registry FROM data_element_placeholders "
            "WHERE LOWER(keyword) = ? LIMIT 1",
            (text.lower(),),
        )
        .fetchone()
    )
    if row is not None:
        return None, (
            f"unknown keyword; the {row[2]} registry holds the repeating-group placeholder row "
            f"{row[0]} ({row[1]}) that covers a range of tags"
        )
    return None, "unknown keyword"


def _registry_model(
    reader: IndexReader, element: DataElementRecord, html_base_url: str
) -> TagRegistry:
    """Build the registry model of one data element row (§5.11 ``registry``)."""
    section = reader.section(element.part, element.section_id)
    return TagRegistry(
        name=element.name,
        keyword=element.keyword,
        vr=element.vr,
        vm=element.vm,
        retired=bool(element.retired),
        registry=element.registry,
        part=element.part,
        section_label=section.label if section is not None else "",
        url=part_link(element.part, element.section_id, html_base_url) or "",
    )


def _owner_scope(
    reader: IndexReader,
    part: str,
    owner_kind: str,
    owner_name: str,
    cache: dict[tuple[str, str, str], _OwnerScope],
) -> _OwnerScope:
    """Return the IOD scope of one attribute-table owner, computing and caching it once.

    A module owner binds the IODs of its ``iod_modules`` rows; a macro owner binds the IODs of
    the modules that include it directly (the transitive scope of §5.9 bounds narrative chunks,
    the usage rows themselves belong to the direct modules).
    """
    key = (part, owner_kind, owner_name)
    cached = cache.get(key)
    if cached is not None:
        return cached
    conn = reader.connection()
    iod_ids: list[int] = []
    if owner_kind == "module" and owner_name:
        row = conn.execute(
            "SELECT module_id FROM modules WHERE part = ? AND name = ? LIMIT 1",
            (part, owner_name),
        ).fetchone()
        if row is not None:
            iod_ids = [
                int(found[0])
                for found in conn.execute(
                    "SELECT iod_id FROM iod_modules WHERE module_id = ?", (int(row[0]),)
                )
            ]
    elif owner_kind == "macro" and owner_name:
        row = conn.execute(
            "SELECT macro_id FROM macros WHERE part = ? AND name = ? LIMIT 1",
            (part, owner_name),
        ).fetchone()
        if row is not None:
            for (module_id,) in conn.execute(
                "SELECT parent_id FROM includes WHERE parent_kind = 'module' AND macro_id = ?",
                (int(row[0]),),
            ):
                iod_ids.extend(
                    int(found[0])
                    for found in conn.execute(
                        "SELECT iod_id FROM iod_modules WHERE module_id = ?", (int(module_id),)
                    )
                )
    iod_ids = list(dict.fromkeys(iod_ids))
    names: tuple[str, ...] = ()
    modalities: tuple[str, ...] = ()
    generic = False
    if iod_ids:
        placeholders = ",".join(str(iod_id) for iod_id in iod_ids)
        names = tuple(
            dict.fromkeys(
                str(found[0])
                for found in conn.execute(f"SELECT name FROM iods WHERE iod_id IN ({placeholders})")
            )
        )
        modalities = tuple(
            sorted(
                {
                    str(found[0])
                    for found in conn.execute(
                        f"SELECT DISTINCT modality FROM iod_modalities "
                        f"WHERE iod_id IN ({placeholders})"
                    )
                }
            )
        )
        generic = (
            conn.execute(
                f"SELECT 1 FROM iods WHERE iod_id IN ({placeholders}) AND is_generic = 1 LIMIT 1"
            ).fetchone()
            is not None
        )
    scope = _OwnerScope(iods=names, iod_count=len(names), modalities=modalities, generic=generic)
    cache[key] = scope
    return scope


def _usage_matches(filters: SearchFilters, part: str, scope: _OwnerScope) -> bool:
    """Return whether the usages of one owner stay in the result (the §5.9 filter semantics).

    An owner whose scope is empty or holds an unmapped (generic) IOD stays when
    ``include_generic`` is set; a part filter always applies.
    """
    if filters.part is not None and part != filters.part:
        return False
    if filters.modality is None and filters.iod is None:
        return True
    satisfies = True
    if filters.modality is not None:
        satisfies = filters.modality in scope.modalities
    if filters.iod is not None:
        needle = filters.iod.casefold()
        satisfies = satisfies and any(name.casefold() == needle for name in scope.iods)
    if satisfies:
        return True
    return (scope.generic or scope.iod_count == 0) and filters.include_generic


def _usages(
    reader: IndexReader,
    tag_int: int,
    candidates: CandidateSet,
    max_usages: int,
    html_base_url: str,
    cache: dict[tuple[str, str, str], _OwnerScope],
) -> tuple[list[TagUsage], int]:
    """Return the filtered usages of a tag grouped per (part, owner) and their total count.

    The groups are ordered by (part, owner kind, owner name); ``usage_total`` counts every
    usage that passed the filters, the returned list stops at ``max_usages`` (§5.11).
    """
    grouped: dict[tuple[str, str, str], list[UsageRecord]] = {}
    for usage in reader.usages_by_tag(tag_int):
        grouped.setdefault((usage.part, usage.owner_kind, usage.owner_name), []).append(usage)
    filters = candidates.filters
    matching: list[tuple[_OwnerScope, list[UsageRecord]]] = []
    total = 0
    for key in sorted(grouped):
        part, owner_kind, owner_name = key
        scope = _owner_scope(reader, part, owner_kind, owner_name, cache)
        if not _usage_matches(filters, part, scope):
            continue
        rows = sorted(grouped[key], key=lambda usage: (usage.section_id, usage.row_ord))
        total += len(rows)
        matching.append((scope, rows))
    kept: list[TagUsage] = []
    for scope, rows in matching:
        for usage in rows:
            if len(kept) >= max_usages:
                return kept, total
            section = reader.section(usage.part, usage.section_id)
            kept.append(
                TagUsage(
                    part=usage.part,
                    owner_kind=usage.owner_kind,
                    owner=usage.owner_name,
                    type_code=usage.type_code,
                    description=usage.description_md[:_USAGE_DESC_CHARS],
                    iods=list(scope.iods[:_IOD_NAMES]),
                    iod_count=scope.iod_count,
                    modalities=list(scope.modalities),
                    section_label=section.label if section is not None else "",
                    url=part_link(usage.part, usage.section_id, html_base_url) or "",
                )
            )
    return kept, total


def _definitions(
    reader: IndexReader,
    tag: Tag,
    element: DataElementRecord | None,
    candidates: CandidateSet,
    html_base_url: str,
    cache: dict[tuple[str, str, str], _OwnerScope],
) -> list[TagDefinition]:
    """Return up to five definitions of a tag (§5.11 ``definitions[]``).

    The sources are the attribute rows with the longest descriptions of the tag (filtered like
    the usages, one definition per section) and then the narrative sections whose title equals
    the attribute name and that hold a candidate chunk.
    """
    definitions: list[TagDefinition] = []
    seen: set[tuple[str, str]] = set()
    filters = candidates.filters
    best: dict[tuple[str, str], tuple[int, UsageRecord]] = {}
    for usage in reader.usages_by_tag(tag.as_int):
        scope = _owner_scope(reader, usage.part, usage.owner_kind, usage.owner_name, cache)
        if not _usage_matches(filters, usage.part, scope):
            continue
        key = (usage.part, usage.section_id)
        current = best.get(key)
        if current is None or len(usage.description_md) > current[0]:
            best[key] = (len(usage.description_md), usage)
    ordered = sorted(
        best.values(), key=lambda entry: (-entry[0], entry[1].part, entry[1].section_id)
    )
    for _length, usage in ordered:
        if len(definitions) >= _MAX_DEFINITIONS:
            break
        seen.add((usage.part, usage.section_id))
        section = reader.section(usage.part, usage.section_id)
        definitions.append(
            TagDefinition(
                part=usage.part,
                section_label=section.label if section is not None else "",
                title=section.title if section is not None else "",
                text_md=usage.description_md[:_DEFINITION_CHARS],
                url=part_link(usage.part, usage.section_id, html_base_url) or "",
            )
        )
    if element is not None and element.name:
        rows = (
            reader.connection()
            .execute(
                "SELECT part, section_id, label, title, text_md FROM sections "
                "WHERE LOWER(title) = ? ORDER BY part, section_id",
                (element.name.lower(),),
            )
            .fetchall()
        )
        for part, section_id, label, title, text_md in rows:
            if len(definitions) >= _MAX_DEFINITIONS:
                break
            key = (str(part), str(section_id))
            if key in seen:
                continue
            if not _section_in_candidates(reader, str(part), str(section_id), candidates):
                continue
            seen.add(key)
            definitions.append(
                TagDefinition(
                    part=str(part),
                    section_label=str(label),
                    title=str(title),
                    text_md=str(text_md)[:_DEFINITION_CHARS],
                    url=part_link(str(part), str(section_id), html_base_url) or "",
                )
            )
    return definitions


def _section_in_candidates(
    reader: IndexReader, part: str, section_id: str, candidates: CandidateSet
) -> bool:
    """Return whether any chunk of one section stays in the candidate set."""
    if candidates.candidate_sql is None:
        return True
    row = (
        reader.connection()
        .execute(
            f"SELECT 1 FROM chunks WHERE part = ? AND section_id = ? "
            f"AND chunk_id IN ({candidates.candidate_sql}) LIMIT 1",
            (part, section_id),
        )
        .fetchone()
    )
    return row is not None


def _tag_snippet(text: str, tag: Tag) -> str:
    """Return at most :data:`_MENTION_SNIPPET_CHARS` characters of a chunk around the tag."""
    lowered = text.lower()
    start = -1
    for needle in (tag.as_str, tag.as_hex8, f"{tag.group:04x},{tag.element:04x}"):
        found = lowered.find(needle.lower())
        if found >= 0:
            start = max(0, found - _MENTION_SNIPPET_CHARS // 2)
            break
    if start < 0:
        return text[:_MENTION_SNIPPET_CHARS]
    return text[start : start + _MENTION_SNIPPET_CHARS]


def _mentions(
    reader: IndexReader, tag: Tag, candidates: CandidateSet, html_base_url: str
) -> list[TagMention]:
    """Return up to fifteen chunks mentioning the tag (§5.11 ``mentions[]``)."""
    sql = "SELECT chunk_id FROM chunk_tags WHERE tag_int = ?"
    params: list[object] = [tag.as_int]
    if candidates.candidate_sql is not None:
        sql += f" AND chunk_id IN ({candidates.candidate_sql})"
    sql += " ORDER BY chunk_id LIMIT ?"
    params.append(_MAX_MENTIONS)
    mentions: list[TagMention] = []
    for (chunk_id,) in reader.connection().execute(sql, params):
        row = reader.get_chunk(int(chunk_id))
        if row is None:
            continue
        section = reader.section(row.part, row.section_id)
        mentions.append(
            TagMention(
                part=row.part,
                section_label=section.label if section is not None else "",
                title=section.title if section is not None else "",
                snippet=_tag_snippet(row.text, tag),
                url=part_link(row.part, row.anchor_id, html_base_url) or "",
            )
        )
    return mentions


def _lookup_one_tag(
    reader: IndexReader,
    value: str | int,
    candidates: CandidateSet,
    max_usages: int,
    html_base_url: str,
) -> TagLookupResult:
    """Build the result of one ``lookup_tag`` input (plan §5.11 ``results[]``)."""
    tag, hint = _parse_tag_input(reader, value)
    if tag is None:
        parsed = TagParsed(tag_str="", match_kind="not_found")
        return TagLookupResult(input=str(value), parsed=parsed, hint=hint, usage_total=0)
    cache: dict[tuple[str, str, str], _OwnerScope] = {}
    element = reader.data_element(tag.as_int)
    if element is not None:
        match_kind: Literal["registry", "retired", "not_found"] = (
            "retired" if element.retired else "registry"
        )
        registry: TagRegistry | None = _registry_model(reader, element, html_base_url)
    else:
        match_kind = "not_found"
        registry = None
        hint = classify_tag(tag).describe()
    usages, usage_total = _usages(reader, tag.as_int, candidates, max_usages, html_base_url, cache)
    return TagLookupResult(
        input=str(value),
        parsed=TagParsed(
            tag_int=tag.as_int,
            tag_str=tag.as_str,
            keyword=element.keyword if element is not None else None,
            match_kind=match_kind,
        ),
        registry=registry,
        hint=hint,
        usages=usages,
        usage_total=usage_total,
        definitions=_definitions(reader, tag, element, candidates, html_base_url, cache),
        mentions=_mentions(reader, tag, candidates, html_base_url),
    )


def lookup_tags(
    reader: IndexReader,
    tags: str | int | Sequence[str | int],
    *,
    part: str | None = None,
    modality: str | None = None,
    iod: str | None = None,
    include_generic: bool = True,
    max_usages: int = 40,
    html_base_url: str = "",
) -> TagLookupResults:
    """Look up data elements by tag or keyword (plan §5.11 ``lookup_tag``).

    One to fifty inputs; every result carries the parsed tag, the registry row (always returned
    when the tag is known, §5.9), the hint of an unknown tag, the grouped usages (capped at
    ``max_usages``, 1..100), up to five definitions and up to fifteen mentions. The ``part``,
    ``modality`` and ``iod`` filters apply to the usages, definitions and mentions (§5.9); an
    invalid modality or an ambiguous IOD raises
    :class:`~dicom_docs_mcp.domain.modalities.FilterError`.
    """
    values = _tag_values(tags)
    if not 1 <= max_usages <= _MAX_USAGES_MAX:
        raise ValueError(f"max_usages must be in 1..{_MAX_USAGES_MAX}, got {max_usages}")
    candidates = resolve_filters(reader, part, modality, iod, include_generic)
    results = [
        _lookup_one_tag(reader, value, candidates, max_usages, html_base_url) for value in values
    ]
    logger.debug(
        "looked up %d tag input(s) over %d candidate chunks", len(values), candidates.count
    )
    return TagLookupResults(results=results)


def _uid_result(reader: IndexReader, row: UidRow, html_base_url: str) -> UidLookupResult:
    """Build the result model of one UID row, with its SOP class context when it has one."""
    section = reader.section(row.part, row.section_id)
    sop_class: UidSopClass | None = None
    sop = reader.sop_class(row.uid)
    if sop is not None:
        iod_name: str | None = None
        ps3_3_section: str | None = None
        if sop.iod_id is not None:
            iod_row = (
                reader.connection()
                .execute("SELECT name, section_id FROM iods WHERE iod_id = ?", (sop.iod_id,))
                .fetchone()
            )
            if iod_row is not None:
                iod_name = str(iod_row[0])
                ps3_3_section = str(iod_row[1])
        sop_class = UidSopClass(
            iod=iod_name, ps3_3_section=ps3_3_section, ps3_4_section=sop.section_id
        )
    url = part_link(row.part, row.anchor_id, html_base_url) or ""
    if not url:
        url = part_link(row.part, row.section_id, html_base_url) or ""
    return UidLookupResult(
        uid=row.uid,
        name=row.name,
        uid_type=row.uid_type,
        part=row.part,
        section_label=section.label if section is not None else "",
        title=section.title if section is not None else "",
        url=url,
        sop_class=sop_class,
    )


def lookup_uids(
    reader: IndexReader,
    uid: str | None = None,
    *,
    name: str | None = None,
    prefix: bool = False,
    limit: int = 20,
    html_base_url: str = "",
) -> UidLookupResults:
    """Look up UIDs by value, by name or by prefix (plan §5.11 ``lookup_uid``).

    ``uid`` is normalized with :func:`~dicom_docs_mcp.domain.uids.parse_uid` (a malformed UID
    raises ``UidParseError``); with ``prefix`` the UID string starts the match, otherwise the
    value must be exact. ``name`` searches the UID index full-text. The results are capped at
    ``limit`` (clamped to 1..100).
    """
    if uid is None and name is None:
        raise ValueError("lookup_uids needs a uid or a name")
    limit = max(1, min(limit, _UID_LIMIT_MAX))
    rows: list[UidRow] = []
    if uid is not None:
        if prefix:
            rows = reader.uids_by_prefix(uid.strip(), limit)
        else:
            row = reader.uid(parse_uid(uid))
            if row is not None:
                rows.append(row)
    elif name is not None:
        for uid_value, _score in reader.search_uids(name, limit):
            row = reader.uid(uid_value)
            if row is not None:
                rows.append(row)
    return UidLookupResults(
        results=[_uid_result(reader, row, html_base_url) for row in rows[:limit]]
    )


def _resolve_section(reader: IndexReader, part: str, section: str) -> SectionRecord | None:
    """Return the section one ``read_section`` target names, ``None`` when nothing matches.

    The target is a ``section_id`` (the ``xml:id`` of a section), a section label, or the
    ``xml:id`` of a table, figure or paragraph, whose enclosing section is read (§5.11).
    """
    record = reader.section(part, section)
    if record is not None:
        return record
    conn = reader.connection()
    row = conn.execute(
        "SELECT section_id FROM sections WHERE part = ? AND label = ? LIMIT 1",
        (part, section.strip()),
    ).fetchone()
    if row is not None:
        return reader.section(part, str(row[0]))
    for table in ("anchors", "tables"):
        column = "xml_id" if table == "anchors" else "table_id"
        row = conn.execute(
            f"SELECT section_id FROM {table} WHERE part = ? AND {column} = ? LIMIT 1",
            (part, section),
        ).fetchone()
        if row is not None:
            return reader.section(part, str(row[0]))
    return None


def _collect_subsections(
    reader: IndexReader, part: str, section_id: str, blocks: list[str], visited: set[str]
) -> None:
    """Append the prose of every descendant section of ``section_id`` in document order.

    ``visited`` holds the section ids already collected, so a corrupt ``parent_id`` cycle
    terminates the walk instead of recursing forever (the guard of ``scopes.scope_of``).
    """
    rows = (
        reader.connection()
        .execute(
            "SELECT section_id, label, title, text_md FROM sections "
            "WHERE part = ? AND parent_id = ? ORDER BY ord",
            (part, section_id),
        )
        .fetchall()
    )
    for child_id, label, title, text_md in rows:
        child = str(child_id)
        if child in visited:
            continue
        visited.add(child)
        if text_md:
            blocks.append(f"### {label} {title}\n\n{text_md}")
        _collect_subsections(reader, part, child, blocks, visited)


def _section_text(
    reader: IndexReader, part: str, record: SectionRecord, include_subsections: bool
) -> str:
    """Return the text of a section, its descendants included when ``include_subsections``."""
    blocks = [record.text_md] if record.text_md else []
    if include_subsections:
        _collect_subsections(reader, part, record.section_id, blocks, {record.section_id})
    return "\n\n".join(blocks)


def read_section(
    reader: IndexReader,
    part: str,
    section: str,
    *,
    include_subsections: bool = False,
    include_tables: bool = True,
    offset: int = 0,
    max_chars: int = 12000,
    html_base_url: str = "",
) -> SectionRead:
    """Read one section with its parent, children and tables (plan §5.11 ``read_section``).

    ``part`` accepts the notations of §5.1; ``section`` a ``section_id``, a label or the
    ``xml:id`` of a table, figure or paragraph (its enclosing section is read). ``text_md`` is
    the page ``[offset, offset + max_chars)`` of the section text — its descendants included
    when ``include_subsections`` — and ``next_offset`` points at the next page; ``char_count``
    is the total length. ``max_chars`` is capped at 40000 (§5.11).
    """
    canonical = parse_part(part)
    if offset < 0:
        raise ValueError(f"offset must be >= 0, got {offset}")
    if not 1 <= max_chars <= _READ_MAX_CHARS:
        raise ValueError(f"max_chars must be in 1..{_READ_MAX_CHARS}, got {max_chars}")
    record = _resolve_section(reader, canonical, section)
    if record is None:
        raise ValueError(
            f"section {section!r} is not in part {canonical}: no section id, label, anchor or "
            "table id matches it"
        )
    full_text = _section_text(reader, canonical, record, include_subsections)
    char_count = len(full_text)
    page = full_text[offset : offset + max_chars]
    end = offset + len(page)
    parent = reader.section(canonical, record.parent_id) if record.parent_id else None
    children = [
        SectionRef(label=str(label), title=str(title), section_id=str(section_id))
        for section_id, label, title in reader.connection().execute(
            "SELECT section_id, label, title FROM sections "
            "WHERE part = ? AND parent_id = ? ORDER BY ord",
            (canonical, record.section_id),
        )
    ]
    tables: list[SectionTable] = []
    if include_tables:
        tables = [
            SectionTable(label=str(label), caption=str(caption), markdown=str(markdown))
            for label, caption, markdown in reader.connection().execute(
                "SELECT label, caption, markdown FROM tables "
                "WHERE part = ? AND section_id = ? ORDER BY rowid",
                (canonical, record.section_id),
            )
        ]
    return SectionRead(
        part=canonical,
        section_id=record.section_id,
        label=record.label,
        title=record.title,
        breadcrumb=record.breadcrumb,
        parent=(
            SectionRef(label=parent.label, title=parent.title, section_id=parent.section_id)
            if parent is not None
            else None
        ),
        children=children,
        text_md=page,
        tables=tables,
        char_count=char_count,
        next_offset=end if end < char_count else None,
        url=part_link(canonical, record.section_id, html_base_url) or "",
    )


def _matches_item(item: CatalogItem, needle: str) -> bool:
    """Return whether one catalog entry matches the lower-cased query substring."""
    fields = (item.id, item.name, item.title or "", item.label or "")
    return any(needle in field.lower() for field in fields)


def _catalog_items(reader: IndexReader, kind: CatalogKind) -> list[CatalogItem]:
    """Return every entry of one catalog kind in a deterministic order (plan §5.11)."""
    conn = reader.connection()
    if kind == "parts":
        rows = conn.execute("SELECT part, title FROM parts ORDER BY part").fetchall()
        return [
            CatalogItem(id=str(row[0]), name=str(row[0]), title=str(row[1]) if row[1] else None)
            for row in rows
        ]
    if kind == "modalities":
        counts = {
            str(row[0]): int(row[1])
            for row in conn.execute(
                "SELECT modality, COUNT(*) FROM chunk_modalities GROUP BY modality"
            )
        }
        return [
            CatalogItem(id=code, name=code, chunk_count=counts.get(code, 0))
            for code in MODALITY_CODES
        ]
    if kind == "iods":
        counts = {
            int(row[0]): int(row[1])
            for row in conn.execute("SELECT iod_id, COUNT(*) FROM chunk_iods GROUP BY iod_id")
        }
        rows = conn.execute("SELECT iod_id, name, title FROM iods ORDER BY name").fetchall()
        return [
            CatalogItem(
                id=str(row[1]),
                name=str(row[1]),
                title=str(row[2]) if row[2] else None,
                chunk_count=counts.get(int(row[0]), 0),
            )
            for row in rows
        ]
    if kind in ("modules", "macros"):
        table = "modules" if kind == "modules" else "macros"
        id_column = "module_id" if kind == "modules" else "macro_id"
        if kind == "modules":
            counts = {
                int(row[0]): int(row[1])
                for row in conn.execute(
                    "SELECT module_id, COUNT(*) FROM iod_modules GROUP BY module_id"
                )
            }
        else:
            counts = {
                int(row[0]): int(row[1])
                for row in conn.execute(
                    "SELECT i.macro_id, COUNT(DISTINCT im.iod_id) FROM includes AS i "
                    "JOIN iod_modules AS im ON im.module_id = i.parent_id "
                    "WHERE i.parent_kind = 'module' GROUP BY i.macro_id"
                )
            }
        rows = conn.execute(
            f"SELECT m.{id_column}, m.name, s.label FROM {table} AS m "
            "LEFT JOIN sections AS s ON s.part = m.part AND s.section_id = m.section_id "
            "ORDER BY m.name"
        ).fetchall()
        return [
            CatalogItem(
                id=str(row[1]),
                name=str(row[1]),
                label=str(row[2]) if row[2] else None,
                iod_count=counts.get(int(row[0]), 0),
            )
            for row in rows
        ]
    if kind == "context_groups":
        rows = conn.execute(
            "SELECT cid, title, keyword, code_count FROM context_groups ORDER BY cid"
        ).fetchall()
        return [
            CatalogItem(
                id=str(row[0]),
                name=str(row[2]) if row[2] else str(row[0]),
                title=str(row[1]) if row[1] else None,
                code_count=int(row[3]) if row[3] is not None else None,
            )
            for row in rows
        ]
    rows = conn.execute(
        "SELECT uid_type FROM uids WHERE uid_type != '' GROUP BY uid_type ORDER BY uid_type"
    ).fetchall()
    return [CatalogItem(id=str(row[0]), name=str(row[0])) for row in rows]


def list_catalog(
    reader: IndexReader,
    kind: CatalogKind,
    *,
    query: str | None = None,
    modality: str | None = None,
    limit: int = 200,
    offset: int = 0,
) -> CatalogListing:
    """List one catalog of the index (plan §5.11 ``list_catalog``).

    ``kind`` is one of parts, modalities, iods, modules, macros, context_groups, uid_types;
    ``query`` is a case-insensitive substring of the id, name, title or label; ``modality``
    (validated against the Modality code set) filters ``kind="iods"`` to the IODs carrying the
    code. ``total`` counts the entries before ``offset`` and ``limit`` (clamped to 1..1000).
    """
    if kind not in _CATALOG_KINDS:
        raise ValueError(
            f"unknown catalog kind {kind!r}; expected one of {', '.join(sorted(_CATALOG_KINDS))}"
        )
    if offset < 0:
        raise ValueError(f"offset must be >= 0, got {offset}")
    if modality is not None and kind != "iods":
        raise ValueError("the modality filter applies to kind='iods' only")
    limit = max(1, min(limit, _CATALOG_LIMIT_MAX))
    items = _catalog_items(reader, kind)
    if modality is not None:
        code = validate_modality(modality)
        allowed = {
            str(row[0])
            for row in reader.connection().execute(
                "SELECT name FROM iods WHERE iod_id IN "
                "(SELECT iod_id FROM iod_modalities WHERE modality = ?)",
                (code,),
            )
        }
        items = [item for item in items if item.id in allowed]
    if query is not None and query.strip():
        needle = query.strip().lower()
        items = [item for item in items if _matches_item(item, needle)]
    return CatalogListing(
        kind=kind, total=len(items), offset=offset, items=items[offset : offset + limit]
    )
