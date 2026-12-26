"""Hybrid retrieval of the index: filter resolution and fused search (plan §5.9, §5.11; It12).

:func:`resolve_filters` turns the ``part`` / ``modality`` / ``iod`` filters into a
:class:`CandidateSet` — a trusted SQL expression of candidate chunk ids over which the search
runs (generic chunks join the candidates when ``include_generic``). :func:`hybrid_search` fuses
the vector top-N and the FTS top-N with reciprocal rank fusion, caps the chunks of one section
and returns the :class:`~dicom_docs_mcp.models.SearchResult` of §5.11, including the PS3.16
code matches, the tag/keyword match of the query and the degraded modes.
"""

from __future__ import annotations

import difflib
import logging
from dataclasses import dataclass, field
from typing import Final, Literal

import numpy as np

from dicom_docs_mcp.docbook.anchors import part_link
from dicom_docs_mcp.docbook.roles import cid_of
from dicom_docs_mcp.domain.modalities import FilterError, validate_modality
from dicom_docs_mcp.domain.parts import PartParseError, parse_part
from dicom_docs_mcp.domain.tags import Tag, find_tags, looks_like_keyword
from dicom_docs_mcp.embedding.base import EmbeddingError, EmbeddingProvider
from dicom_docs_mcp.index.reader import ChunkRow, IndexReader
from dicom_docs_mcp.index.vectors import VectorMatrix
from dicom_docs_mcp.models import (
    SearchCodeMatch,
    SearchExtra,
    SearchFilters,
    SearchHit,
    SearchResult,
    SearchSource,
    SearchTagMatch,
)

__all__ = ["CandidateSet", "FilterError", "hybrid_search", "resolve_filters"]

logger: Final = logging.getLogger("dicom_docs_mcp.index.search")

_LIMIT_MAX: Final = 25
"""Largest ``limit`` a search honours, mirroring ``search.limit_max`` of §5.10 (defensive)."""

_TOP_N_FLOOR: Final = 50
"""Floor of the fusion depth ``N`` (§5.11: ``N = max(50, 5 × limit)``)."""

_TOP_N_FACTOR: Final = 5
"""Multiplier of the limit in the fusion depth ``N`` (§5.11)."""

_RRF_K_DEFAULT: Final = 60
"""Default smoothing constant of the reciprocal rank fusion, mirroring ``search.rrf_k``."""

_MAX_PER_SECTION_DEFAULT: Final = 2
"""Default cap of the chunks of one section in one result, mirroring ``search.max_per_section``."""

_SNIPPET_CHARS: Final = 500
"""Characters per hit snippet (§5.11)."""

_CODE_LIMIT: Final = 5
"""Largest number of PS3.16 code matches of a query (§5.11)."""

_IOD_CANDIDATES: Final = 10
"""Largest number of IOD candidates an ambiguous or unknown ``iod`` filter lists (§5.9)."""

_IOD_CLOSE_RATIO: Final = 0.4
"""Similarity cutoff of the closest-name search of an unknown ``iod`` filter."""


@dataclass(frozen=True, slots=True)
class CandidateSet:
    """The chunk ids a search runs over and the filters that produced them (§5.9).

    ``candidate_sql`` is a self-contained SQL expression of chunk ids embedded verbatim into
    the FTS query, so it holds validated literals only — never user-derived text; ``None``
    means every chunk of the index is a candidate. ``count`` is the number of candidates.
    """

    filters: SearchFilters
    """Echo of the resolved filters of the search."""

    candidate_sql: str | None
    """SQL expression of the candidate chunk ids, ``None`` for the whole index."""

    count: int
    """Number of candidate chunks."""


_Degraded = Literal["vector_unavailable", "no_vectors"]
"""Why the vector leg of a search is missing (§5.11 ``degraded``)."""


@dataclass(slots=True)
class _Fused:
    """Fusion state of one chunk id: the RRF score, the sources and the best similarity."""

    score: float = 0.0
    """Sum of the reciprocal rank contributions of both legs."""

    sources: set[str] = field(default_factory=set)
    """Legs that produced the chunk: ``"vector"``, ``"keyword"`` or both."""

    similarity: float | None = None
    """Cosine similarity of the vector leg, ``None`` for keyword-only chunks."""


def _resolve_iod(reader: IndexReader, iod: str) -> tuple[int, str]:
    """Return ``(iod_id, name)`` of an IOD filter: exact, else unique substring (§5.9).

    Raises :class:`~dicom_docs_mcp.domain.modalities.FilterError` listing up to ten candidate
    names when the filter is ambiguous or unknown.
    """
    needle = iod.strip().lower()
    if not needle:
        raise FilterError("the iod filter must not be empty")
    names = [
        str(row[0]) for row in reader.connection().execute("SELECT name FROM iods ORDER BY name")
    ]
    exact = [name for name in names if name.lower() == needle]
    if exact:
        iod_id = reader.iod_id(exact[0])
        if iod_id is not None:
            return iod_id, exact[0]
    matches = [name for name in names if needle in name.lower()]
    if len(matches) == 1:
        iod_id = reader.iod_id(matches[0])
        if iod_id is not None:
            return iod_id, matches[0]
    if len(matches) > 1:
        raise FilterError(
            f"the iod filter {iod.strip()!r} matches several IODs; name one exactly",
            candidates=tuple(matches[:_IOD_CANDIDATES]),
        )
    closest = difflib.get_close_matches(
        iod.strip(), names, n=_IOD_CANDIDATES, cutoff=_IOD_CLOSE_RATIO
    )
    raise FilterError(
        f"unknown iod filter {iod.strip()!r}; no IOD name contains it",
        candidates=tuple(closest),
    )


def resolve_filters(
    reader: IndexReader,
    part: str | None = None,
    modality: str | None = None,
    iod: str | None = None,
    include_generic: bool = True,
) -> CandidateSet:
    """Resolve the search filters into a candidate set (plan §5.9).

    A chunk stays a candidate when it is generic (``chunks.is_generic``) or satisfies every
    given filter; ``include_generic=False`` keeps only the chunks that satisfy the filters.
    With no filter the whole index is the candidate set. An invalid modality or an ambiguous
    or unknown IOD raises :class:`~dicom_docs_mcp.domain.modalities.FilterError` listing the
    close or competing known values.
    """
    conn = reader.connection()
    conditions: list[str] = []
    canonical_part: str | None = None
    code: str | None = None
    iod_name: str | None = None
    if part:
        try:
            canonical_part = parse_part(part)
        except PartParseError as exc:
            indexed = sorted(str(row[0]) for row in conn.execute("SELECT part FROM parts"))
            raise FilterError(
                f"the part filter {part!r} is no part of the DICOM Standard: {exc}",
                candidates=tuple(indexed),
            ) from exc
        indexed = {str(row[0]) for row in conn.execute("SELECT part FROM parts")}
        if canonical_part not in indexed:
            raise FilterError(
                f"the part {canonical_part} is not in the index",
                candidates=tuple(sorted(indexed)),
            )
        conditions.append(f"part = '{canonical_part}'")
    if modality:
        if not modality.strip():
            raise FilterError("the modality filter must not be empty")
        code = validate_modality(modality)
        conditions.append(
            f"chunk_id IN (SELECT chunk_id FROM chunk_modalities WHERE modality = '{code}')"
        )
    if iod:
        iod_id, iod_name = _resolve_iod(reader, iod)
        conditions.append(f"chunk_id IN (SELECT chunk_id FROM chunk_iods WHERE iod_id = {iod_id})")
    filters = SearchFilters(
        part=canonical_part, modality=code, iod=iod_name, include_generic=include_generic
    )
    if not conditions:
        return CandidateSet(filters=filters, candidate_sql=None, count=reader.chunk_count)
    satisfies = "SELECT chunk_id FROM chunks WHERE " + " AND ".join(conditions)
    if include_generic:
        # SQLite rejects a parenthesised compound select inside IN (...), so the UNION stays
        # unparenthesised; every use embeds it as IN ({candidate_sql}).
        candidate_sql = f"{satisfies} UNION SELECT chunk_id FROM chunks WHERE is_generic = 1"
    else:
        candidate_sql = satisfies
    row = conn.execute(
        f"SELECT COUNT(*) FROM chunks WHERE chunk_id IN ({candidate_sql})"
    ).fetchone()
    return CandidateSet(
        filters=filters, candidate_sql=candidate_sql, count=int(row[0]) if row else 0
    )


def _candidate_mask(
    reader: IndexReader, matrix: VectorMatrix, candidates: CandidateSet
) -> np.typing.NDArray[np.bool_] | None:
    """Return the boolean row mask of the candidate set, ``None`` for the whole matrix."""
    if candidates.candidate_sql is None:
        return None
    rows = (
        reader.connection()
        .execute(f"SELECT chunk_id FROM chunks WHERE chunk_id IN ({candidates.candidate_sql})")
        .fetchall()
    )
    mask = np.zeros(matrix.row_count, dtype=np.bool_)
    for row in rows:
        chunk_id = int(row[0])
        if 0 <= chunk_id < matrix.row_count:
            mask[chunk_id] = True
    return mask


def _vector_leg(
    reader: IndexReader,
    matrix: VectorMatrix,
    provider: EmbeddingProvider,
    query: str,
    candidates: CandidateSet,
    n_top: int,
    index_fingerprint: str | None = None,
) -> tuple[list[tuple[int, float]], _Degraded | None]:
    """Return the ``(chunk_id, similarity)`` vector leg, best first, and the degraded mode.

    ``"no_vectors"`` when the matrix holds no rows and ``"vector_unavailable"`` when the
    provider fails on the query, the stored ``index_fingerprint`` differs from the provider's
    (the model changed while a rebuild is pending), or the query dimension differs from the
    matrix; the leg is then empty and the search stays keyword-only.
    """
    if matrix.row_count == 0:
        return [], "no_vectors"
    if index_fingerprint is not None:
        try:
            current = provider.fingerprint()
        except OSError as exc:
            logger.warning(
                "cannot compute the provider fingerprint (%s); keeping the stored vectors", exc
            )
            current = index_fingerprint
        if current != index_fingerprint:
            logger.warning(
                "the index was built with embedding fingerprint %s but the provider reports %s; "
                "the search stays keyword-only until the rebuild finishes",
                index_fingerprint,
                current,
            )
            return [], "vector_unavailable"
    try:
        query_vector = provider.embed([query])[0]
    except EmbeddingError as exc:
        logger.warning("the embedding provider failed on the query: %s", exc)
        return [], "vector_unavailable"
    if query_vector.shape[0] != matrix.dim:
        logger.warning(
            "the query vector has dim %d but the index matrix has dim %d; the search stays "
            "keyword-only until the rebuild finishes",
            query_vector.shape[0],
            matrix.dim,
        )
        return [], "vector_unavailable"
    mask = _candidate_mask(reader, matrix, candidates)
    ids, similarities = matrix.top_k(query_vector, n_top, mask)
    keep = np.isfinite(similarities)
    pairs = zip(ids[keep].tolist(), similarities[keep].tolist(), strict=True)
    return [(int(chunk_id), float(sim)) for chunk_id, sim in pairs], None


def _fts_leg(
    reader: IndexReader, query: str, tags: list[Tag], candidates: CandidateSet, n_top: int
) -> list[tuple[int, float]]:
    """Return the ``(chunk_id, bm25)`` keyword leg, best first; empty when the query has no token.

    The FTS token of every tag of the query (``t00100010``) is appended so the chunks carrying
    that tag in ``chunks.tags`` match exactly (§5.11: tag tokens match exactly).
    """
    match_text = query
    if tags:
        match_text = query + " " + " ".join(f"t{tag.as_int:08x}" for tag in tags)
    try:
        return reader.search_chunks(match_text, n_top, candidates.candidate_sql)
    except ValueError:
        return []


def _snippet(text: str, query: str, chars: int) -> str:
    """Return at most ``chars`` characters of ``text`` around the first query token."""
    if len(text) <= chars:
        return text
    lowered = text.lower()
    start = 0
    for token in query.lower().split():
        found = lowered.find(token)
        if found >= 0:
            start = max(0, found - chars // 2)
            break
    return text[start : start + chars]


def _tag_tokens_to_strings(tokens: tuple[str, ...]) -> list[str]:
    """Return the FTS tag tokens ``t00100010`` as ``"(0010,0010)"`` strings."""
    strings = []
    for token in tokens:
        if len(token) == 9 and token.startswith("t"):
            strings.append(f"({int(token[1:5], 16):04x},{int(token[5:9], 16):04x})")
    return strings


def _extra(reader: IndexReader, row: ChunkRow, extra_iod_names: list[str]) -> SearchExtra | None:
    """Return the structured context of a hit, ``None`` when the chunk has no known object."""
    conn = reader.connection()
    module: str | None = None
    macro: str | None = None
    section = reader.section(row.part, row.section_id)
    if section is not None and section.role in ("module", "macro"):
        table = "modules" if section.role == "module" else "macros"
        owner = conn.execute(
            f"SELECT name FROM {table} WHERE part = ? AND section_id = ?",
            (row.part, row.section_id),
        ).fetchone()
        if owner is not None:
            if section.role == "module":
                module = str(owner[0])
            else:
                macro = str(owner[0])
    cid = cid_of(row.section_id) or None
    if module is None and macro is None and not extra_iod_names and cid is None:
        return None
    return SearchExtra(
        module=module,
        macro=macro,
        iods=extra_iod_names[:8],
        cid=cid,
        code_value=None,
        meaning=None,
    )


def _build_hit(
    reader: IndexReader,
    row: ChunkRow,
    score: float,
    sources: list[SearchSource],
    similarity: float | None,
    rank: int,
    query: str,
    html_base_url: str,
) -> SearchHit:
    """Assemble one :class:`~dicom_docs_mcp.models.SearchHit` of the result."""
    section = reader.section(row.part, row.section_id)
    url = part_link(row.part, row.anchor_id, html_base_url) or ""
    if not url:
        url = part_link(row.part, row.section_id, html_base_url) or ""
    iod_ids = reader.chunk_iods(row.chunk_id)
    iod_names: list[str] = []
    if iod_ids:
        placeholders = ",".join(str(iod_id) for iod_id in iod_ids)
        iod_names = [
            str(name)
            for (name,) in reader.connection().execute(
                f"SELECT name FROM iods WHERE iod_id IN ({placeholders})"
            )
        ]
    return SearchHit(
        rank=rank,
        score=score,
        sources=sources,
        similarity=similarity,
        part=row.part,
        section_label=section.label if section is not None else "",
        section_title=section.title if section is not None else "",
        breadcrumb=section.breadcrumb if section is not None else "",
        kind=row.kind,
        snippet=_snippet(row.text, query, _SNIPPET_CHARS),
        tags=_tag_tokens_to_strings(row.tags),
        anchor_id=row.anchor_id,
        section_id=row.section_id,
        url=url,
        extra=_extra(reader, row, iod_names),
    )


def _code_matches(reader: IndexReader, query: str, html_base_url: str) -> list[SearchCodeMatch]:
    """Return up to five PS3.16 code matches of the query (§5.11 ``codes[]``)."""
    try:
        hits = reader.search_codes(query, _CODE_LIMIT)
    except ValueError:
        return []
    matches: list[SearchCodeMatch] = []
    for cid, code_value, scheme, _score in hits:
        group = reader.context_group(cid)
        rows = reader.code(cid, code_value)
        url = ""
        if group is not None:
            url = part_link(group.part, group.section_id, html_base_url) or ""
        matches.append(
            SearchCodeMatch(
                cid=cid,
                title=group.title if group is not None else "",
                code_value=code_value,
                scheme=scheme,
                meaning=rows[0].meaning if rows else "",
                url=url,
            )
        )
    return matches


def _tag_match(reader: IndexReader, query: str, tags: list[Tag]) -> SearchTagMatch | None:
    """Return the registry entry of a tag or keyword inside the query, else ``None`` (§5.11)."""
    if tags:
        element = reader.data_element(tags[0].as_int)
    elif looks_like_keyword(query):
        needle = query.strip().lower()
        element = None
        for tag_int, _score in reader.search_data_elements(needle, 1):
            candidate = reader.data_element(tag_int)
            if candidate is not None and candidate.keyword.lower() == needle:
                element = candidate
                break
    else:
        return None
    if element is None:
        return None
    return SearchTagMatch(
        tag_str=element.tag_str, name=element.name, keyword=element.keyword, vr=element.vr
    )


def hybrid_search(
    reader: IndexReader,
    matrix: VectorMatrix,
    provider: EmbeddingProvider,
    query: str,
    candidates: CandidateSet,
    limit: int,
    *,
    html_base_url: str = "",
    rrf_k: int = _RRF_K_DEFAULT,
    max_per_section: int = _MAX_PER_SECTION_DEFAULT,
    index_fingerprint: str | None = None,
) -> SearchResult:
    """Fuse the vector and keyword retrievals into the §5.11 ``search_docs`` result.

    Over the candidate set, the vector top-N and the FTS top-N run with ``N = max(50, 5 ×
    limit)``, fuse with reciprocal rank fusion (``k = rrf_k``, mirroring ``search.rrf_k``),
    the chunks of one section are capped at ``max_per_section`` (mirroring
    ``search.max_per_section``) and the best ``limit`` hits (clamped to 1..25) are returned.
    ``degraded`` says why the vector leg is missing: ``"no_vectors"`` when the matrix is empty
    and ``"vector_unavailable"`` when the provider fails on the query or ``index_fingerprint``
    (the ``embedding_fingerprint`` stored in the index ``meta``) differs from the provider's
    fingerprint. ``html_base_url`` builds the deep links of the hits and the code matches; an
    empty base leaves them empty.
    """
    if not query.strip():
        raise ValueError("the search query must not be empty")
    limit = max(1, min(limit, _LIMIT_MAX))
    n_top = max(_TOP_N_FLOOR, _TOP_N_FACTOR * limit)
    tags = find_tags(query)
    vector_leg, degraded = _vector_leg(
        reader, matrix, provider, query, candidates, n_top, index_fingerprint
    )
    keyword_leg = _fts_leg(reader, query, tags, candidates, n_top)

    fused: dict[int, _Fused] = {}
    for rank, (chunk_id, _bm25) in enumerate(keyword_leg):
        entry = fused.setdefault(chunk_id, _Fused())
        entry.score += 1.0 / (rrf_k + rank + 1)
        entry.sources.add("keyword")
    for rank, (chunk_id, similarity) in enumerate(vector_leg):
        entry = fused.setdefault(chunk_id, _Fused())
        entry.score += 1.0 / (rrf_k + rank + 1)
        entry.sources.add("vector")
        entry.similarity = similarity

    ordered = sorted(fused.items(), key=lambda item: (-item[1].score, item[0]))
    best = ordered[0][1].score if ordered else 0.0
    rows = {row.chunk_id: row for row in reader.chunks_by_ids(fused.keys())}
    hits: list[SearchHit] = []
    per_section: dict[tuple[str, str], int] = {}
    for chunk_id, entry in ordered:
        row = rows.get(chunk_id)
        if row is None:
            continue
        key = (row.part, row.section_id)
        if per_section.get(key, 0) >= max_per_section:
            continue
        per_section[key] = per_section.get(key, 0) + 1
        sources: list[SearchSource] = []
        if "vector" in entry.sources:
            sources.append("vector")
        if "keyword" in entry.sources:
            sources.append("keyword")
        hits.append(
            _build_hit(
                reader,
                row,
                entry.score / best if best > 0 else 0.0,
                sources,
                entry.similarity,
                len(hits) + 1,
                query,
                html_base_url,
            )
        )
        if len(hits) >= limit:
            break
    return SearchResult(
        hits=hits,
        codes=_code_matches(reader, query, html_base_url),
        tag_match=_tag_match(reader, query, tags),
        filters=candidates.filters,
        candidate_count=candidates.count,
        degraded=degraded,
    )
