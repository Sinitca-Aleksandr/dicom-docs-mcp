"""Real-data acceptance run of the DICOM documentation index (plan §1 S1/S2, §6 It17).

Run from the project root::

    uv run python tools/acceptance.py [--links] [--config PATH]

The script loads the configuration (:func:`dicom_docs_mcp.config.load_config`), leases the
active index (:class:`dicom_docs_mcp.index.manager.IndexManager`), evaluates
``tests/acceptance/queries.yaml`` with the hybrid search and the tag lookup, records the
index counts, the build timing it can recover from the job state and — with ``--links`` —
checks 20 deep links over HTTP. It writes ``docs/acceptance.md`` and exits 0 when S1 and
the S2 recall thresholds hold, 1 when they do not and 2 when no index is ready.

The metric math (:func:`recall_at_k`, :func:`mean_reciprocal_rank`, :func:`percentile`,
:func:`tag_rank`, :func:`descriptive_rank`, :func:`summarize_group`, :func:`render_report`)
is pure and lives apart from every I/O function; the network checks are behind ``--links``
so the offline metrics never need internet access. The DICOM Standard is (c) NEMA: the
query file holds tags, keywords and short phrases only.
"""

from __future__ import annotations

import argparse
import logging
import math
import re
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Final

import httpx
import yaml

from dicom_docs_mcp.config import LoadedConfig, load_config
from dicom_docs_mcp.docbook.anchors import part_link
from dicom_docs_mcp.domain.parts import PartParseError, parse_part
from dicom_docs_mcp.embedding.base import EmbeddingProvider
from dicom_docs_mcp.embedding.factory import create_provider
from dicom_docs_mcp.index.errors import IndexNotReadyError
from dicom_docs_mcp.index.jobs import load_job_state
from dicom_docs_mcp.index.lookups import lookup_tags
from dicom_docs_mcp.index.manager import IndexManager
from dicom_docs_mcp.index.reader import IndexReader
from dicom_docs_mcp.index.search import hybrid_search, resolve_filters
from dicom_docs_mcp.index.vectors import VectorMatrix
from dicom_docs_mcp.models import SearchHit

__all__ = [
    "AcceptanceRun",
    "BuildTiming",
    "Expectations",
    "FailureRow",
    "GroupMetrics",
    "HitView",
    "IndexCounts",
    "LinkRow",
    "QueryCase",
    "QueryOutcome",
    "S1Row",
    "build_hit_view",
    "build_timing",
    "check_links",
    "check_s1",
    "descriptive_rank",
    "evaluate_queries",
    "index_counts",
    "load_queries",
    "main",
    "mean_reciprocal_rank",
    "percentile",
    "query_rank",
    "recall_at_k",
    "reciprocal_rank",
    "render_report",
    "sample_deep_links",
    "summarize_group",
    "tag_rank",
]

logger: Final = logging.getLogger("tools.acceptance")

PROJECT_ROOT: Final = Path(__file__).resolve().parents[1]
"""Repository root; the default query file and report live below it."""

DEFAULT_QUERIES: Final = PROJECT_ROOT / "tests" / "acceptance" / "queries.yaml"
"""The acceptance query set of It17."""

DEFAULT_OUTPUT: Final = PROJECT_ROOT / "docs" / "acceptance.md"
"""The acceptance report this script writes."""

RECALL_K: Final = 5
"""The ``k`` of Recall@5 and of the search limit the evaluation runs with (§1 S2)."""

S2_THRESHOLDS: Final[Mapping[str, float]] = {
    "tag-en": 0.8,
    "desc-en": 0.7,
    "ru": 0.7,
}
"""Recall@5 thresholds of §1 S2 per group; ``overall`` has no threshold of its own."""

S1_TAG_INT: Final = 0x00100010
"""The packed tag of ``(0010,0010)`` PatientName, the S1 reference element."""

S1_NOTATIONS: Final[tuple[str | int, ...]] = (
    "(0010,0010)",
    "0010.0010",
    1048592,
    "PatientName",
)
"""The four notations §1 S1 requires to resolve to the same registry record."""

LINK_COUNT: Final = 20
"""Number of deep links the ``--links`` run checks (§6 It17)."""

ANCHOR_SAMPLES: Final = 3
"""Number of checked links whose streamed body must hold their anchor."""

ANCHOR_SCAN_BYTES: Final = 8 * 1024 * 1024
"""Bytes scanned per streamed sample before giving up on its anchor."""

LINK_TIMEOUT: Final = 30.0
"""Per-request timeout of the deep-link checks, in seconds."""

TERM_MAX_CHARS: Final = 60
"""Longest term a query may expect (the data rule of AGENTS.md: short phrases only)."""

_TAG_PATTERN: Final = re.compile(r"^\([0-9a-fA-F]{4},[0-9a-fA-F]{4}\)$")
"""Canonical tag notation ``"(gggg,eeee)"``."""

_SECTION_PATTERN: Final = re.compile(r"^sect_")
"""Section xml:ids of the DocBook source start with ``sect_``."""

_CYRILLIC_PATTERN: Final = re.compile(r"[А-Яа-яЁё]")
"""One Cyrillic letter; a ``lang: ru`` query must hold at least one."""

_QUERY_KEYS: Final[frozenset[str]] = frozenset({"id", "query", "kind", "lang", "expect"})
"""The keys one query entry may hold."""

_EXPECT_KEYS: Final[frozenset[str]] = frozenset({"tags", "keywords", "parts", "sections", "terms"})
"""The keys one ``expect`` block may hold."""

_PER_STAGE_PLACEHOLDER: Final = (
    "n/a — the build pipeline does not persist per-stage timings (plan §5.5)"
)
"""Placeholder of the per-stage build time, which the index state does not hold."""


# --- query set ----------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Expectations:
    """What a query expects its results to hold; every field is a tuple, possibly empty."""

    tags: tuple[str, ...] = ()
    """Canonical ``(gggg,eeee)`` tags a tag query may resolve to."""

    keywords: tuple[str, ...] = ()
    """DICOM keywords a tag query may resolve to."""

    parts: tuple[str, ...] = ()
    """Canonical part ids a descriptive query may hit."""

    sections: tuple[str, ...] = ()
    """Section xml:ids a descriptive query may hit."""

    terms: tuple[str, ...] = ()
    """Key terms that must all appear in the text of one descriptive hit."""


@dataclass(frozen=True, slots=True)
class QueryCase:
    """One acceptance query of ``tests/acceptance/queries.yaml``."""

    id: str
    """Stable identifier used in the report."""

    query: str
    """The exact text the server searches with."""

    kind: str
    """``tag`` or ``descriptive``."""

    lang: str
    """``en`` or ``ru``."""

    expect: Expectations
    """The expectations of :func:`tag_rank` or :func:`descriptive_rank`."""


def _expect_list(
    expect: Mapping[str, object], key: str, where: str, problem: list[str]
) -> list[str]:
    """Return one validated string list of an ``expect`` block, appending problems instead."""
    raw = expect.get(key)
    if raw is None:
        return []
    if not isinstance(raw, list) or not raw:
        problem.append(f"{where}: {key} must be a non-empty list")
        return []
    values: list[str] = []
    for item in raw:
        if not isinstance(item, str) or not item.strip():
            problem.append(f"{where}: {key} entries must be non-empty strings")
            return []
        values.append(item.strip())
    return values


def _validate_expect(raw: object, kind: str, where: str, problem: list[str]) -> Expectations:
    """Validate one ``expect`` block against its query kind; problems go into ``problem``."""
    if not isinstance(raw, dict):
        problem.append(f"{where}: expect must be a mapping")
        return Expectations()
    unknown = sorted(set(raw) - _EXPECT_KEYS)
    if unknown:
        problem.append(f"{where}: unknown expect keys {', '.join(unknown)}")
    tags = _expect_list(raw, "tags", where, problem)
    keywords = _expect_list(raw, "keywords", where, problem)
    parts = _expect_list(raw, "parts", where, problem)
    sections = _expect_list(raw, "sections", where, problem)
    terms = _expect_list(raw, "terms", where, problem)
    for tag in tags:
        if not _TAG_PATTERN.match(tag):
            problem.append(f"{where}: tag {tag!r} is not a canonical (gggg,eeee) tag")
    for part in parts:
        try:
            parts[parts.index(part)] = parse_part(part)
        except PartParseError as exc:
            problem.append(f"{where}: part {part!r}: {exc}")
    for section in sections:
        if not _SECTION_PATTERN.match(section):
            problem.append(f"{where}: section {section!r} is not a sect_ xml:id")
    for term in terms:
        if len(term) > TERM_MAX_CHARS:
            problem.append(f"{where}: term {term!r} is longer than {TERM_MAX_CHARS} chars")
    if kind == "tag":
        if not tags and not keywords:
            problem.append(f"{where}: a tag query needs tags or keywords")
        if parts or sections or terms:
            problem.append(f"{where}: parts, sections and terms belong to descriptive queries")
    else:
        if not (parts or sections or terms):
            problem.append(f"{where}: a descriptive query needs parts, sections or terms")
        if tags or keywords:
            problem.append(f"{where}: tags and keywords belong to tag queries")
    return Expectations(
        tags=tuple(tags),
        keywords=tuple(keywords),
        parts=tuple(parts),
        sections=tuple(sections),
        terms=tuple(terms),
    )


def load_queries(path: Path) -> list[QueryCase]:
    """Load and validate the acceptance query set at ``path`` (the schema of its header).

    Raises:
        ValueError: on a wrong schema version, an unknown or missing key, a malformed tag,
        part, section or term, an empty expect block, a duplicate id or a ``lang: ru`` query
        without Cyrillic characters.
    """
    text = path.read_text(encoding="utf-8")
    data: object = yaml.safe_load(text)
    if not isinstance(data, dict):
        raise ValueError(f"{path} must hold a YAML mapping with 'version' and 'queries'")
    if data.get("version") != 1:
        raise ValueError(f"unsupported queries version {data.get('version')!r}; expected 1")
    raw_queries = data.get("queries")
    if not isinstance(raw_queries, list) or not raw_queries:
        raise ValueError(f"{path} must hold a non-empty 'queries' list")
    cases: list[QueryCase] = []
    seen: set[str] = set()
    problems: list[str] = []
    for position, raw in enumerate(raw_queries, start=1):
        where = f"queries[{position}]"
        if not isinstance(raw, dict):
            problems.append(f"{where}: must be a mapping")
            continue
        unknown = sorted(set(raw) - _QUERY_KEYS)
        if unknown:
            problems.append(f"{where}: unknown keys {', '.join(unknown)}")
        query_id = raw.get("id")
        if not isinstance(query_id, str) or not query_id.strip():
            problems.append(f"{where}: id must be a non-empty string")
            continue
        query_id = query_id.strip()
        if query_id in seen:
            problems.append(f"{where}: duplicate id {query_id!r}")
            continue
        seen.add(query_id)
        query = raw.get("query")
        if not isinstance(query, str) or not query.strip():
            problems.append(f"{where}: query must be a non-empty string")
            continue
        kind = raw.get("kind")
        if kind not in ("tag", "descriptive"):
            problems.append(f"{where}: kind must be 'tag' or 'descriptive', got {kind!r}")
            continue
        lang = raw.get("lang")
        if lang not in ("en", "ru"):
            problems.append(f"{where}: lang must be 'en' or 'ru', got {lang!r}")
            continue
        if lang == "ru" and not _CYRILLIC_PATTERN.search(query):
            problems.append(f"{where}: a lang 'ru' query must contain Cyrillic characters")
        expect = _validate_expect(raw.get("expect"), kind, where, problems)
        if problems and problems[-1].startswith(where):
            continue
        cases.append(
            QueryCase(id=query_id, query=query.strip(), kind=kind, lang=lang, expect=expect)
        )
    if problems:
        raise ValueError(
            f"{path} has {len(problems)} schema problem(s):\n"
            + "\n".join(f"- {p}" for p in problems)
        )
    return cases


# --- pure metric math -------------------------------------------------------------------------


def reciprocal_rank(rank: int | None) -> float:
    """Return ``1/rank`` of one query, ``0.0`` when the query did not pass."""
    return 0.0 if rank is None else 1.0 / rank


def mean_reciprocal_rank(ranks: Sequence[int | None]) -> float:
    """Return the mean of :func:`reciprocal_rank` over the ranks; ``0.0`` for no query."""
    if not ranks:
        return 0.0
    return sum(reciprocal_rank(rank) for rank in ranks) / len(ranks)


def recall_at_k(passed: Sequence[bool]) -> float:
    """Return the share of ``True`` entries; ``0.0`` for an empty sequence."""
    if not passed:
        return 0.0
    return sum(passed) / len(passed)


def percentile(values: Sequence[float], q: float) -> float:
    """Return the ``q``-th percentile (0..100) with linear interpolation between values.

    Raises:
        ValueError: on an empty sequence or a ``q`` outside 0..100.
    """
    if not values:
        raise ValueError("percentile needs at least one value")
    if not 0.0 <= q <= 100.0:
        raise ValueError(f"percentile q must be in 0..100, got {q}")
    ordered = sorted(values)
    position = (q / 100.0) * (len(ordered) - 1)
    low = math.floor(position)
    high = math.ceil(position)
    if low == high:
        return float(ordered[low])
    fraction = position - low
    return float(ordered[low]) * (1.0 - fraction) + float(ordered[high]) * fraction


@dataclass(frozen=True, slots=True)
class HitView:
    """The part of one :class:`~dicom_docs_mcp.models.SearchHit` the ranking reads."""

    tags: tuple[str, ...]
    """Tags of the hit as ``(gggg,eeee)`` strings, in the index's lowercase form."""

    part: str
    """Canonical part id of the hit."""

    section_id: str
    """``section_id`` of the hit's section."""

    text: str
    """Snippet, section title and breadcrumb joined, for the term checks."""


def tag_rank(
    hits: Sequence[HitView],
    tag_match_tag: str | None,
    tag_match_keyword: str | None,
    expect: Expectations,
) -> int | None:
    """Return the 1-based rank of the first passing hit of a tag query, ``None`` when none passes.

    A hit passes when an expected tag (case-insensitive) is among its tags, or an expected
    keyword appears in its text. The ``tag_match`` of the search counts as rank 1 when its
    tag or keyword matches an expectation.
    """
    tags = {tag.lower() for tag in expect.tags}
    keywords = {keyword.lower() for keyword in expect.keywords}
    if tags and tag_match_tag is not None and tag_match_tag.lower() in tags:
        return 1
    if keywords and tag_match_keyword is not None and tag_match_keyword.lower() in keywords:
        return 1
    for index, hit in enumerate(hits, start=1):
        if tags and {tag.lower() for tag in hit.tags} & tags:
            return index
        if keywords:
            text = hit.text.lower()
            if any(keyword in text for keyword in keywords):
                return index
    return None


def descriptive_rank(hits: Sequence[HitView], expect: Expectations) -> int | None:
    """Return the 1-based rank of the first passing hit of a descriptive query, ``None``.

    A hit passes when an expected part equals its part, an expected section xml:id equals its
    ``section_id``, or every expected term appears in its text (all case-insensitive).
    """
    parts = {part.lower() for part in expect.parts}
    sections = frozenset(expect.sections)
    terms = tuple(term.lower() for term in expect.terms)
    for index, hit in enumerate(hits, start=1):
        if parts and hit.part.lower() in parts:
            return index
        if sections and hit.section_id in sections:
            return index
        if terms:
            text = hit.text.lower()
            if all(term in text for term in terms):
                return index
    return None


def query_rank(
    case: QueryCase,
    hits: Sequence[HitView],
    tag_match_tag: str | None = None,
    tag_match_keyword: str | None = None,
) -> int | None:
    """Return the rank of :func:`tag_rank` or :func:`descriptive_rank` for one query case."""
    if case.kind == "tag":
        return tag_rank(hits, tag_match_tag, tag_match_keyword, case.expect)
    return descriptive_rank(hits, case.expect)


@dataclass(frozen=True, slots=True)
class GroupMetrics:
    """The Recall@5, MRR and latency percentiles of one query group."""

    name: str
    """Group name: ``tag-en``, ``desc-en``, ``ru`` or ``overall``."""

    total: int
    """Number of queries in the group."""

    passed: int
    """Number of queries with a passing hit in the top :data:`RECALL_K`."""

    recall_at_5: float
    """``passed / total`` (0.0 for an empty group)."""

    mrr: float
    """Mean of :func:`reciprocal_rank` over the query ranks."""

    p50_s: float
    """Median search latency in seconds (0.0 for an empty group)."""

    p95_s: float
    """95th-percentile search latency in seconds (0.0 for an empty group)."""


def summarize_group(
    name: str, ranks: Sequence[int | None], latencies: Sequence[float]
) -> GroupMetrics:
    """Summarize one group from its query ranks and latencies; a pure function."""
    passed_flags = [rank is not None and rank <= RECALL_K for rank in ranks]
    return GroupMetrics(
        name=name,
        total=len(ranks),
        passed=sum(passed_flags),
        recall_at_5=recall_at_k(passed_flags),
        mrr=mean_reciprocal_rank(ranks),
        p50_s=percentile(latencies, 50.0) if latencies else 0.0,
        p95_s=percentile(latencies, 95.0) if latencies else 0.0,
    )


# --- report models ----------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class IndexCounts:
    """The index inventory the report records."""

    chunks: int
    """Number of chunks of the index."""

    data_elements: int
    """Number of registry rows."""

    iods: int
    """Number of IODs."""

    parts: int
    """Number of parts."""

    edition: str
    """Edition string of the index ``meta``."""

    dim: int | None
    """Vector dimension, ``None`` when the meta holds none."""


@dataclass(frozen=True, slots=True)
class BuildTiming:
    """What the job state reveals about the last build; the rest stays a placeholder."""

    started_at: str | None
    """ISO start time of the last build job, ``None`` without a job state."""

    finished_at: str | None
    """ISO finish time of the last build job, ``None`` while it runs or without a state."""

    duration_seconds: float | None
    """``finished_at - started_at`` in seconds, ``None`` when either end is missing."""

    per_stage_note: str
    """Why the per-stage build time is not available (or its values, once they are)."""

    throughput_note: str
    """Embedding throughput note; the approximate whole-build rate is added by the caller."""


@dataclass(frozen=True, slots=True)
class S1Row:
    """One §1 S1 notation check."""

    notation: str
    """The notation that was looked up."""

    ok: bool
    """Whether it resolved to the S1 registry record."""

    detail: str
    """What the lookup returned, for the report."""


@dataclass(frozen=True, slots=True)
class FailureRow:
    """One query that did not pass, for the report."""

    case_id: str
    """Id of the failing query."""

    kind: str
    """Kind of the failing query."""

    lang: str
    """Language of the failing query."""

    query: str
    """Text of the failing query."""

    rank: int | None
    """Rank of the first passing hit; ``None`` when no hit passed, or a value greater than
    :data:`RECALL_K` when the passing hit was outside the top-K window (failure)."""


@dataclass(frozen=True, slots=True)
class LinkRow:
    """One deep-link check result."""

    url: str
    """The checked URL."""

    status: int | None
    """HTTP status, ``None`` when the request failed."""

    anchor_checked: bool
    """Whether the streamed body was scanned for the anchor."""

    anchor_ok: bool | None
    """Whether the anchor was found, ``None`` when not checked or the request failed."""

    error: str | None
    """The transport error, ``None`` on success."""


@dataclass(frozen=True, slots=True)
class AcceptanceRun:
    """Everything one acceptance run measured; :func:`render_report` turns it into Markdown."""

    generated_at: str
    """UTC timestamp of the run."""

    edition: str
    """Edition of the leased index."""

    index_key: str
    """Index key of the lease."""

    config_path: str | None
    """TOML file the run loaded, ``None`` for the defaults."""

    counts: IndexCounts
    """Index inventory."""

    timing: BuildTiming
    """Build timing recovered from the job state."""

    s1: tuple[S1Row, ...]
    """The four §1 S1 notation checks."""

    groups: tuple[GroupMetrics, ...]
    """Per-group and overall metrics, in report order."""

    failures: tuple[FailureRow, ...]
    """The queries that did not pass."""

    link_rows: tuple[LinkRow, ...] | None
    """Deep-link results, ``None`` when ``--links`` was not passed."""

    throughput: str | None
    """Approximate embedding throughput line, ``None`` when it cannot be computed."""


def _s2_status(groups: Sequence[GroupMetrics]) -> bool:
    """Return whether every thresholded group of :data:`S2_THRESHOLDS` meets its Recall@5."""
    by_name = {group.name: group for group in groups}
    return all(
        by_name[name].recall_at_5 >= threshold
        for name, threshold in S2_THRESHOLDS.items()
        if name in by_name
    )


def render_report(run: AcceptanceRun) -> str:
    """Render the ``docs/acceptance.md`` Markdown of one run; a pure function."""
    lines: list[str] = []
    add = lines.append
    add(f"# Acceptance run — {run.edition or 'unknown edition'}")
    add("")
    add(
        f"Generated {run.generated_at} · index key `{run.index_key}` · "
        f"config: {run.config_path or 'built-in defaults'}"
    )
    add("")
    add("## Index counts")
    add("")
    add("| metric | value |")
    add("|---|---|")
    add(f"| chunks | {run.counts.chunks} |")
    add(f"| data elements | {run.counts.data_elements} |")
    add(f"| IODs | {run.counts.iods} |")
    add(f"| parts | {run.counts.parts} |")
    add(f"| edition | {run.counts.edition or '?'} |")
    add(f"| vector dim | {run.counts.dim if run.counts.dim is not None else '?'} |")
    add("")
    add("## Build timing")
    add("")
    add(f"- started: {run.timing.started_at or 'n/a'}")
    add(f"- finished: {run.timing.finished_at or 'n/a'}")
    duration = run.timing.duration_seconds
    add(f"- total duration: {f'{duration:.1f} s' if duration is not None else 'n/a'}")
    add(f"- per-stage time: {run.timing.per_stage_note}")
    add(f"- embedding throughput: {run.throughput or run.timing.throughput_note}")
    add("")
    add("## S1 — one registry record from four notations")
    add("")
    add("| notation | ok | detail |")
    add("|---|---|---|")
    for row in run.s1:
        add(f"| `{row.notation}` | {'yes' if row.ok else 'NO'} | {row.detail} |")
    s1_ok = all(row.ok for row in run.s1) if run.s1 else False
    add("")
    add("## S2 — retrieval quality (Recall@5, MRR, latency)")
    add("")
    add("| group | queries | passed | Recall@5 | MRR | p50 | p95 |")
    add("|---|---|---|---|---|---|---|")
    for group in run.groups:
        add(
            f"| {group.name} | {group.total} | {group.passed} | {group.recall_at_5:.3f} | "
            f"{group.mrr:.3f} | {group.p50_s * 1000:.0f} ms | {group.p95_s * 1000:.0f} ms |"
        )
    add("")
    threshold_text = ", ".join(
        f"{name} ≥ {threshold:.2f}" for name, threshold in sorted(S2_THRESHOLDS.items())
    )
    add(f"S2 thresholds: {threshold_text} → {'MET' if _s2_status(run.groups) else 'NOT MET'}")
    add("")
    add("## Failing queries")
    add("")
    if run.failures:
        add("| id | kind | lang | rank | query |")
        add("|---|---|---|---|---|")
        for failure in run.failures:
            rank = "—" if failure.rank is None else str(failure.rank)
            add(
                f"| {failure.case_id} | {failure.kind} | {failure.lang} | {rank} "
                f"| {failure.query} |"
            )
    else:
        add("None — every query passed.")
    add("")
    add("## Deep links")
    add("")
    if run.link_rows is None:
        add("Not run — pass `--links` to check 20 deep links over HTTP.")
    else:
        ok = sum(1 for row in run.link_rows if row.status == 200 and row.error is None)
        anchors = [row for row in run.link_rows if row.anchor_checked]
        anchor_ok = sum(1 for row in anchors if row.anchor_ok)
        add(
            f"{ok}/{len(run.link_rows)} links answered 200; "
            f"{anchor_ok}/{len(anchors)} streamed samples held their anchor."
        )
        add("")
        add("| url | status | anchor | error |")
        add("|---|---|---|---|")
        for row in run.link_rows:
            status = str(row.status) if row.status is not None else "—"
            anchor = "—" if not row.anchor_checked else ("yes" if row.anchor_ok else "NO")
            add(f"| {row.url} | {status} | {anchor} | {row.error or ''} |")
    add("")
    add("## Success criteria status")
    add("")
    add("| # | criterion | status |")
    add("|---|---|---|")
    add(f"| S1 | four notations resolve to one registry record | {'MET' if s1_ok else 'NOT MET'} |")
    s2_met = _s2_status(run.groups)
    add(f"| S2 | Recall@5 thresholds per group | {'MET' if s2_met else 'NOT MET'} |")
    add(
        "| S3 | first launch ≤ 15 min, initialize < 2 s | "
        "build timing above; lifecycle covered by unit tests |"
    )
    add(
        "| S4 | part/modality/IOD filters per §5.9 | "
        "covered by the It14 unit tests; this run searches unfiltered |"
    )
    add("| S5 | a failed update keeps the previous index | covered by the It15 lifecycle tests |")
    add("")
    add("## Known gaps")
    add("")
    gaps: list[str] = []
    if not s1_ok:
        gaps.append("S1: at least one notation did not resolve to the registry record.")
    if not s2_met:
        gaps.append("S2: at least one group is below its Recall@5 threshold.")
    gaps.extend(
        f"query {failure.case_id} ({failure.kind}/{failure.lang}) did not pass: {failure.query}"
        for failure in run.failures
    )
    if run.link_rows is not None:
        bad = [row for row in run.link_rows if row.status != 200 or row.error is not None]
        bad_anchors = [row for row in run.link_rows if row.anchor_checked and not row.anchor_ok]
        if bad:
            gaps.append(f"{len(bad)} deep link(s) did not answer 200.")
        if bad_anchors:
            gaps.append(f"{len(bad_anchors)} streamed sample(s) did not hold their anchor.")
    else:
        gaps.append("deep links were not checked in this run (pass `--links`).")
    if run.timing.duration_seconds is None:
        gaps.append("the last build job state holds no start/finish pair; total build time is n/a.")
    if not gaps:
        gaps.append("none recorded.")
    for gap in gaps:
        add(f"- {gap}")
    add("")
    return "\n".join(lines)


# --- I/O: index evaluation ---------------------------------------------------------------------


def build_hit_view(hit: SearchHit) -> HitView:
    """Return the :class:`HitView` of one search hit for the ranking functions."""
    return HitView(
        tags=tuple(hit.tags),
        part=hit.part,
        section_id=hit.section_id,
        text=f"{hit.snippet} {hit.section_title} {hit.breadcrumb}",
    )


@dataclass(frozen=True, slots=True)
class QueryOutcome:
    """The result of evaluating one query: its rank and its search latency."""

    case: QueryCase
    """The query that ran."""

    rank: int | None
    """Rank of the first passing hit; ``None`` when no hit passed, or a value greater than
    :data:`RECALL_K` when the passing hit was outside the top-K window (failure)."""

    latency_s: float
    """Wall time of the ``hybrid_search`` call in seconds."""


def evaluate_queries(
    reader: IndexReader,
    matrix: VectorMatrix,
    provider: EmbeddingProvider,
    queries: Sequence[QueryCase],
    *,
    html_base_url: str,
    index_fingerprint: str | None,
    limit: int = RECALL_K,
) -> list[QueryOutcome]:
    """Run every query through the hybrid search and rank the hits; measures each latency."""
    candidates = resolve_filters(reader)
    outcomes: list[QueryOutcome] = []
    for case in queries:
        started = time.perf_counter()
        result = hybrid_search(
            reader,
            matrix,
            provider,
            case.query,
            candidates,
            limit,
            html_base_url=html_base_url,
            index_fingerprint=index_fingerprint,
        )
        latency = time.perf_counter() - started
        views = [build_hit_view(hit) for hit in result.hits]
        rank = query_rank(
            case,
            views,
            result.tag_match.tag_str if result.tag_match is not None else None,
            result.tag_match.keyword if result.tag_match is not None else None,
        )
        outcomes.append(QueryOutcome(case=case, rank=rank, latency_s=latency))
        logger.info(
            "query %s (%s/%s): rank %s in %.0f ms",
            case.id,
            case.kind,
            case.lang,
            rank,
            latency * 1000,
        )
    return outcomes


def _group_outcomes(outcomes: Sequence[QueryOutcome]) -> Mapping[str, list[QueryOutcome]]:
    """Split the outcomes into the report groups ``tag-en``, ``desc-en``, ``ru`` and ``overall``."""
    return {
        "tag-en": [
            outcome
            for outcome in outcomes
            if outcome.case.kind == "tag" and outcome.case.lang == "en"
        ],
        "desc-en": [
            outcome
            for outcome in outcomes
            if outcome.case.kind == "descriptive" and outcome.case.lang == "en"
        ],
        "ru": [outcome for outcome in outcomes if outcome.case.lang == "ru"],
        "overall": list(outcomes),
    }


def summarize_outcomes(outcomes: Sequence[QueryOutcome]) -> tuple[GroupMetrics, ...]:
    """Summarize every group of :func:`_group_outcomes`; a pure function over the outcomes."""
    grouped = _group_outcomes(outcomes)
    return tuple(
        summarize_group(
            name,
            [outcome.rank for outcome in members],
            [outcome.latency_s for outcome in members],
        )
        for name, members in grouped.items()
    )


def failure_rows(outcomes: Sequence[QueryOutcome]) -> tuple[FailureRow, ...]:
    """Return the failing queries as report rows; a pure function over the outcomes."""
    return tuple(
        FailureRow(
            case_id=outcome.case.id,
            kind=outcome.case.kind,
            lang=outcome.case.lang,
            query=outcome.case.query,
            rank=outcome.rank,
        )
        for outcome in outcomes
        if outcome.rank is None or outcome.rank > RECALL_K
    )


def index_counts(reader: IndexReader, meta: Mapping[str, str]) -> IndexCounts:
    """Return the index inventory: chunk, registry, IOD and part counts plus edition and dim."""
    connection = reader.connection()

    def count(table: str) -> int:
        row = connection.execute(f"SELECT COUNT(*) FROM {table}").fetchone()
        return int(row[0]) if row is not None else 0

    dim_raw = meta.get("embedding_dim")
    dim = int(dim_raw) if dim_raw is not None and str(dim_raw).isdigit() else None
    return IndexCounts(
        chunks=reader.chunk_count,
        data_elements=count("data_elements"),
        iods=count("iods"),
        parts=count("parts"),
        edition=str(meta.get("edition", "")),
        dim=dim,
    )


def build_timing(state_path: Path) -> BuildTiming:
    """Recover the build timing of the last job from ``state_path``; absent data stays ``None``."""
    state = load_job_state(state_path)
    if state is None:
        return BuildTiming(None, None, None, _PER_STAGE_PLACEHOLDER, "n/a — no job state on disk")
    duration: float | None = None
    if state.started_at and state.finished_at:
        try:
            start = datetime.fromisoformat(state.started_at)
            end = datetime.fromisoformat(state.finished_at)
            duration = (end - start).total_seconds()
        except ValueError:
            logger.warning("the job state holds unparseable timestamps; duration stays n/a")
    return BuildTiming(
        started_at=state.started_at or None,
        finished_at=state.finished_at or None,
        duration_seconds=duration,
        per_stage_note=_PER_STAGE_PLACEHOLDER,
        throughput_note=(
            "n/a — chunks_embedded is not persisted; the approximate whole-build rate is shown"
            if duration is not None
            else "n/a — the last job has no finished timestamp"
        ),
    )


def check_s1(reader: IndexReader) -> tuple[S1Row, ...]:
    """Check §1 S1: the four notations of PatientName resolve to the same registry record."""
    results = lookup_tags(reader, list(S1_NOTATIONS)).results
    rows: list[S1Row] = []
    for notation, result in zip(S1_NOTATIONS, results, strict=True):
        registry = result.registry
        ok = (
            result.parsed.tag_int == S1_TAG_INT
            and registry is not None
            and registry.keyword == "PatientName"
        )
        detail = f"tag {result.parsed.tag_str}, match_kind={result.parsed.match_kind}"
        if registry is not None:
            detail += f", registry {registry.name} ({registry.vr})"
        else:
            detail += ", no registry entry"
        rows.append(S1Row(notation=str(notation), ok=ok, detail=detail))
    return tuple(rows)


# --- I/O: deep links (network; only behind --links) --------------------------------------------


def sample_deep_links(
    reader: IndexReader, html_base_url: str, count: int = LINK_COUNT
) -> list[tuple[str, str, str]]:
    """Return ``(part, xml_id, url)`` for one chapter per part, at most ``count`` of them.

    The chapters spread the checks over every part; ``part_link`` builds the published-HTML
    deep link, so a missing part id drops out instead of failing.
    """
    rows = (
        reader.connection()
        .execute(
            "SELECT part, section_id FROM sections "
            "WHERE section_id LIKE 'chapter_%' ORDER BY part, ord"
        )
        .fetchall()
    )
    links: list[tuple[str, str, str]] = []
    seen: set[str] = set()
    for part, section_id in rows:
        part_text = str(part)
        if part_text in seen:
            continue
        url = part_link(part_text, str(section_id), html_base_url)
        if url is None:
            continue
        seen.add(part_text)
        links.append((part_text, str(section_id), url))
        if len(links) >= count:
            break
    return links


def _scan_anchor(response: httpx.Response, xml_id: str) -> bool:
    """Return whether the streamed body holds ``id="<xml_id>"`` within the scan budget.

    The last characters of the previous chunk carry over, so an anchor split across two
    chunks is still found; the scan stops at :data:`ANCHOR_SCAN_BYTES`.
    """
    needles = (f'id="{xml_id}"', f"id='{xml_id}'")
    carry_len = max(len(needle) for needle in needles) - 1
    carry = ""
    scanned = 0
    for piece in response.iter_text():
        if not piece:
            continue
        window = carry + piece
        if any(needle in window for needle in needles):
            return True
        carry = window[-carry_len:]
        scanned += len(piece)
        if scanned >= ANCHOR_SCAN_BYTES:
            return False
    return False


def check_links(
    links: Sequence[tuple[str, str, str]],
    *,
    anchor_samples: int = ANCHOR_SAMPLES,
    timeout: float = LINK_TIMEOUT,
) -> tuple[LinkRow, ...]:
    """Check every link over HTTP: status 200, and the anchor for the first ``anchor_samples``.

    Transport errors are recorded per row, never raised, so one dead page does not end the
    run. Only the sample links stream their body; the rest close after the status line.
    """
    rows: list[LinkRow] = []
    with httpx.Client(timeout=timeout, follow_redirects=True) as client:
        for index, (_part, xml_id, url) in enumerate(links):
            check_anchor = index < anchor_samples
            status: int | None = None
            anchor_ok: bool | None = None
            error: str | None = None
            try:
                with client.stream("GET", url) as response:
                    status = response.status_code
                    if check_anchor and status == 200:
                        anchor_ok = _scan_anchor(response, xml_id)
            except httpx.HTTPError as exc:
                error = f"{type(exc).__name__}: {exc}"
            rows.append(
                LinkRow(
                    url=url,
                    status=status,
                    anchor_checked=check_anchor,
                    anchor_ok=anchor_ok,
                    error=error,
                )
            )
    return tuple(rows)


# --- orchestration ------------------------------------------------------------------------------


def _throughput_line(counts: IndexCounts, timing: BuildTiming) -> str | None:
    """Return the approximate embedding throughput line, ``None`` when it cannot be computed."""
    if timing.duration_seconds is None or timing.duration_seconds <= 0 or counts.chunks <= 0:
        return None
    rate = counts.chunks / timing.duration_seconds
    return (
        f"≈ {rate:.1f} chunks/s (approximate: all chunks over the whole build duration; "
        "per-stage timings are not persisted)"
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Run the acceptance: load the config and the index, evaluate, write the report.

    Returns 0 when S1 and the S2 thresholds hold, 1 when they do not and 2 when no index is
    ready or the run fails on I/O.
    """
    parser = argparse.ArgumentParser(
        prog="acceptance", description=__doc__ or "acceptance run", add_help=True
    )
    parser.add_argument("--config", default=None, help="path to the TOML config file")
    parser.add_argument("--queries", default=str(DEFAULT_QUERIES), help="query set YAML path")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT), help="report path to write")
    parser.add_argument(
        "--links",
        action="store_true",
        help="also check 20 deep links over HTTP (needs internet access)",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    try:
        config: LoadedConfig = load_config(args.config)
        queries = load_queries(Path(args.queries))
    except (OSError, ValueError) as exc:
        logger.error("acceptance: failed to load config or queries — %s", exc)
        return 2
    logger.info("loaded %d acceptance queries from %s", len(queries), args.queries)

    manager = IndexManager(config, lambda: create_provider(config.settings.embedding))
    try:
        try:
            handle = manager.acquire()
        except IndexNotReadyError as exc:
            print(f"acceptance: no usable index — {exc}", flush=True)
            return 2
        with handle:
            reader = handle.reader
            meta = handle.meta
            counts = index_counts(reader, meta)
            timing = build_timing(config.state_path)
            s1 = check_s1(reader)
            outcomes = evaluate_queries(
                reader,
                handle.matrix,
                manager.provider,
                queries,
                html_base_url=config.settings.source.html_base_url,
                index_fingerprint=meta.get("embedding_fingerprint"),
            )
            groups = summarize_outcomes(outcomes)
            failures = failure_rows(outcomes)
            link_rows = (
                check_links(sample_deep_links(reader, config.settings.source.html_base_url))
                if args.links
                else None
            )
            run = AcceptanceRun(
                generated_at=datetime.now(tz=UTC).isoformat(timespec="seconds"),
                edition=counts.edition,
                index_key=handle.key,
                config_path=str(config.config_path) if config.config_path is not None else None,
                counts=counts,
                timing=timing,
                s1=s1,
                groups=groups,
                failures=failures,
                link_rows=link_rows,
                throughput=_throughput_line(counts, timing),
            )
            output = Path(args.output)
            try:
                output.write_text(render_report(run), encoding="utf-8")
            except OSError as exc:
                logger.error("acceptance: failed to write report — %s", exc)
                return 2
            s1_ok = all(row.ok for row in s1) if s1 else False
            s2_ok = _s2_status(groups)
            for group in groups:
                print(
                    f"{group.name}: n={group.total} passed={group.passed} "
                    f"recall@5={group.recall_at_5:.3f} mrr={group.mrr:.3f} "
                    f"p50={group.p50_s * 1000:.0f}ms p95={group.p95_s * 1000:.0f}ms",
                    flush=True,
                )
            print(
                f"S1={'MET' if s1_ok else 'NOT MET'} S2={'MET' if s2_ok else 'NOT MET'}; "
                f"report: {output}",
                flush=True,
            )
            return 0 if (s1_ok and s2_ok) else 1
    finally:
        manager.close()


if __name__ == "__main__":
    raise SystemExit(main())
