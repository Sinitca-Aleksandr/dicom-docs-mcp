"""Unit tests of the pure logic of ``tools/acceptance.py``: no network, no real index.

The module is loaded with ``importlib`` like ``tests/test_census_helpers.py`` does for the
census script. Every expectation is invented test data; no DICOM Standard text appears here.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ACCEPTANCE_PATH = PROJECT_ROOT / "tools" / "acceptance.py"
QUERIES_PATH = PROJECT_ROOT / "tests" / "acceptance" / "queries.yaml"


@pytest.fixture(scope="module")
def acceptance() -> ModuleType:
    """Load ``tools/acceptance.py`` as a module (it is a script, not part of the package)."""
    spec = importlib.util.spec_from_file_location("dicom_docs_mcp_acceptance", ACCEPTANCE_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _expect(acceptance: ModuleType, **kwargs: Any) -> Any:
    """Return an ``Expectations`` instance from keyword lists."""
    return acceptance.Expectations(**kwargs)


def _hit(
    acceptance: ModuleType,
    tags: tuple[str, ...] = (),
    part: str = "PS3.03",
    section_id: str = "sect_x",
    text: str = "",
) -> Any:
    """Return a ``HitView`` with invented data."""
    return acceptance.HitView(tags=tags, part=part, section_id=section_id, text=text)


# --- percentile -------------------------------------------------------------------------------


def test_percentile_interpolates(acceptance: ModuleType) -> None:
    assert acceptance.percentile([1.0, 2.0, 3.0, 4.0], 50.0) == 2.5
    assert acceptance.percentile([1.0, 2.0, 3.0, 4.0], 0.0) == 1.0
    assert acceptance.percentile([1.0, 2.0, 3.0, 4.0], 100.0) == 4.0
    assert acceptance.percentile([5.0], 95.0) == 5.0


def test_percentile_rejects_empty_and_bad_q(acceptance: ModuleType) -> None:
    with pytest.raises(ValueError, match="at least one value"):
        acceptance.percentile([], 50.0)
    with pytest.raises(ValueError, match="0..100"):
        acceptance.percentile([1.0], 101.0)


# --- reciprocal rank and recall ---------------------------------------------------------------


def test_reciprocal_rank(acceptance: ModuleType) -> None:
    assert acceptance.reciprocal_rank(None) == 0.0
    assert acceptance.reciprocal_rank(1) == 1.0
    assert acceptance.reciprocal_rank(4) == 0.25


def test_mean_reciprocal_rank(acceptance: ModuleType) -> None:
    assert acceptance.mean_reciprocal_rank([]) == 0.0
    assert acceptance.mean_reciprocal_rank([1, None, 3]) == pytest.approx((1.0 + 1 / 3) / 3)


def test_recall_at_k(acceptance: ModuleType) -> None:
    assert acceptance.recall_at_k([]) == 0.0
    assert acceptance.recall_at_k([True, False, True]) == pytest.approx(2 / 3)


# --- summarize_group ---------------------------------------------------------------------------


def test_summarize_group(acceptance: ModuleType) -> None:
    metrics = acceptance.summarize_group("tag-en", [1, None, 2], [0.10, 0.20, 0.30])
    assert metrics.total == 3
    assert metrics.passed == 2
    assert metrics.recall_at_5 == pytest.approx(2 / 3)
    assert metrics.mrr == pytest.approx((1.0 + 0.5) / 3)
    assert metrics.p50_s == pytest.approx(0.20)
    assert metrics.p95_s > 0.0


def test_summarize_group_counts_ranks_above_k_as_failures(acceptance: ModuleType) -> None:
    metrics = acceptance.summarize_group("ru", [7], [0.5])
    assert metrics.passed == 0
    assert metrics.recall_at_5 == 0.0


# --- tag_rank ----------------------------------------------------------------------------------


def test_tag_rank_by_hit_tag(acceptance: ModuleType) -> None:
    expect = _expect(acceptance, tags=("(0010,0010)",))
    hits = [
        _hit(acceptance, tags=("(0028,0002)",)),
        _hit(acceptance, tags=("(0010,0010)",)),
    ]
    assert acceptance.tag_rank(hits, None, None, expect) == 2


def test_tag_rank_is_case_insensitive(acceptance: ModuleType) -> None:
    expect = _expect(acceptance, tags=("(0020,000D)",))
    hits = [_hit(acceptance, tags=("(0020,000d)",))]
    assert acceptance.tag_rank(hits, None, None, expect) == 1


def test_tag_rank_tag_match_counts_as_first(acceptance: ModuleType) -> None:
    expect = _expect(acceptance, tags=("(0010,0010)",))
    assert acceptance.tag_rank([], "(0010,0010)", None, expect) == 1
    assert acceptance.tag_rank([], "(0010,0020)", None, expect) is None


def test_tag_rank_by_keyword_in_text(acceptance: ModuleType) -> None:
    expect = _expect(acceptance, keywords=("PatientName",))
    hits = [
        _hit(acceptance, text="nothing here"),
        _hit(acceptance, text="the PatientName attribute row"),
    ]
    assert acceptance.tag_rank(hits, None, None, expect) == 2
    assert acceptance.tag_rank(hits, None, "PatientName", expect) == 1


def test_tag_rank_without_match(acceptance: ModuleType) -> None:
    expect = _expect(acceptance, tags=("(0010,0010)",))
    assert (
        acceptance.tag_rank([_hit(acceptance, tags=("(9999,9999)",))], None, None, expect) is None
    )


# --- descriptive_rank --------------------------------------------------------------------------


def test_descriptive_rank_by_part(acceptance: ModuleType) -> None:
    expect = _expect(acceptance, parts=("PS3.16",))
    hits = [
        _hit(acceptance, part="PS3.03"),
        _hit(acceptance, part="PS3.16"),
    ]
    assert acceptance.descriptive_rank(hits, expect) == 2


def test_descriptive_rank_by_section(acceptance: ModuleType) -> None:
    expect = _expect(acceptance, sections=("sect_CID_29",))
    hits = [_hit(acceptance, section_id="sect_CID_29")]
    assert acceptance.descriptive_rank(hits, expect) == 1


def test_descriptive_rank_needs_all_terms(acceptance: ModuleType) -> None:
    expect = _expect(acceptance, terms=("Image Plane", "Module"))
    hits = [
        _hit(acceptance, text="only the Image Plane part"),
        _hit(acceptance, text="the Image Plane Module attributes"),
    ]
    assert acceptance.descriptive_rank(hits, expect) == 2
    assert acceptance.descriptive_rank(hits[:1], expect) is None


def test_descriptive_rank_groups_are_alternatives(acceptance: ModuleType) -> None:
    expect = _expect(acceptance, parts=("PS3.04",), terms=("CT Image Storage",))
    hits = [_hit(acceptance, part="PS3.04", text="unrelated")]
    assert acceptance.descriptive_rank(hits, expect) == 1


# --- query_rank dispatch -----------------------------------------------------------------------


def test_query_rank_dispatch(acceptance: ModuleType) -> None:
    tag_case = acceptance.QueryCase(
        id="t",
        query="q",
        kind="tag",
        lang="en",
        expect=_expect(acceptance, tags=("(0010,0010)",)),
    )
    desc_case = acceptance.QueryCase(
        id="d",
        query="q",
        kind="descriptive",
        lang="en",
        expect=_expect(acceptance, parts=("PS3.03",)),
    )
    hits = [_hit(acceptance, tags=("(0010,0010)",), part="PS3.03")]
    assert acceptance.query_rank(tag_case, hits) == 1
    assert acceptance.query_rank(desc_case, hits) == 1


# --- build_hit_view ----------------------------------------------------------------------------


def test_build_hit_view(acceptance: ModuleType) -> None:
    from dicom_docs_mcp.models import SearchHit

    hit = SearchHit(
        rank=1,
        score=1.0,
        sources=["keyword"],
        part="PS3.03",
        section_label="C.7.1.1",
        section_title="Image Plane Module",
        breadcrumb="PS3.3 > C.7.1.1",
        kind="attribute_row",
        snippet="sample text",
        tags=["(0028,0002)"],
        anchor_id="para_x",
        section_id="sect_C.7.1.1",
        url="https://example.invalid/part03.html#para_x",
    )
    view = acceptance.build_hit_view(hit)
    assert view.tags == ("(0028,0002)",)
    assert view.part == "PS3.03"
    assert view.section_id == "sect_C.7.1.1"
    assert "sample text" in view.text and "Image Plane Module" in view.text


# --- load_queries -------------------------------------------------------------------------------


def _write_queries(acceptance: ModuleType, tmp_path: Path, body: str) -> Path:
    path = tmp_path / "queries.yaml"
    path.write_text(body, encoding="utf-8")
    return path


def test_load_queries_valid(acceptance: ModuleType, tmp_path: Path) -> None:
    path = _write_queries(
        acceptance,
        tmp_path,
        "version: 1\n"
        "queries:\n"
        "  - id: a\n"
        "    query: 'tag (0010,0010) here'\n"
        "    kind: tag\n"
        "    lang: en\n"
        "    expect:\n"
        "      tags: ['(0010,0010)']\n"
        "  - id: b\n"
        "    query: 'модуль Image Plane'\n"
        "    kind: descriptive\n"
        "    lang: ru\n"
        "    expect:\n"
        "      parts: ['PS3.03']\n"
        "      terms: ['Image Plane']\n",
    )
    cases = acceptance.load_queries(path)
    assert [case.id for case in cases] == ["a", "b"]
    assert cases[0].expect.tags == ("(0010,0010)",)
    assert cases[1].expect.parts == ("PS3.03",)
    assert cases[1].expect.terms == ("Image Plane",)


@pytest.mark.parametrize(
    "body, fragment",
    [
        ("version: 2\nqueries: []\n", "version"),
        ("version: 1\n", "queries"),
        (
            "version: 1\nqueries:\n"
            "  - id: a\n    query: q\n    kind: tag\n    lang: en\n"
            "    expect:\n      tags: ['(0010,0010)']\n"
            "  - id: a\n    query: q2\n    kind: tag\n    lang: en\n"
            "    expect:\n      tags: ['(0010,0010)']\n",
            "duplicate id",
        ),
        (
            "version: 1\nqueries:\n"
            "  - id: a\n    query: q\n    kind: tag\n    lang: en\n"
            "    expect:\n      tags: ['0010.0010']\n",
            "canonical",
        ),
        (
            "version: 1\nqueries:\n"
            "  - id: a\n    query: q\n    kind: tag\n    lang: en\n"
            "    expect:\n      keywords: ['PatientName']\n"
            "      parts: ['PS3.03']\n",
            "belong to descriptive",
        ),
        (
            "version: 1\nqueries:\n"
            "  - id: a\n    query: q\n    kind: descriptive\n    lang: en\n"
            "    expect:\n      tags: ['(0010,0010)']\n",
            "needs parts, sections or terms",
        ),
        (
            "version: 1\nqueries:\n"
            "  - id: a\n    query: tag query\n    kind: tag\n    lang: ru\n"
            "    expect:\n      tags: ['(0010,0010)']\n",
            "Cyrillic",
        ),
        (
            "version: 1\nqueries:\n"
            "  - id: a\n    query: q\n    kind: tag\n    lang: en\n    extra: 1\n"
            "    expect:\n      tags: ['(0010,0010)']\n",
            "unknown keys",
        ),
        (
            "version: 1\nqueries:\n"
            "  - id: a\n    query: q\n    kind: descriptive\n    lang: en\n"
            "    expect:\n      terms: ['" + "x" * 61 + "']\n",
            "longer than",
        ),
        (
            "version: 1\nqueries:\n"
            "  - id: a\n    query: q\n    kind: descriptive\n    lang: en\n"
            "    expect:\n      sections: ['table_C.7-10']\n",
            "sect_",
        ),
    ],
)
def test_load_queries_rejects_bad_schema(
    acceptance: ModuleType, tmp_path: Path, body: str, fragment: str
) -> None:
    path = _write_queries(acceptance, tmp_path, body)
    with pytest.raises(ValueError, match=fragment):
        acceptance.load_queries(path)


def test_shipped_queries_load_and_meet_counts(acceptance: ModuleType) -> None:
    cases = acceptance.load_queries(QUERIES_PATH)
    tag_en = sum(1 for case in cases if case.kind == "tag" and case.lang == "en")
    desc_en = sum(1 for case in cases if case.kind == "descriptive" and case.lang == "en")
    ru = sum(1 for case in cases if case.lang == "ru")
    assert tag_en >= 25
    assert desc_en >= 15
    assert ru >= 10
    ids = [case.id for case in cases]
    assert len(ids) == len(set(ids))


# --- render_report -----------------------------------------------------------------------------


def _run(acceptance: ModuleType, **overrides: Any) -> Any:
    """Return a fake ``AcceptanceRun``; ``overrides`` replace single fields."""
    data: dict[str, Any] = {
        "generated_at": "2026-12-26T00:00:00+00:00",
        "edition": "2026z",
        "index_key": "2026z-12345678",
        "config_path": None,
        "counts": acceptance.IndexCounts(
            chunks=100, data_elements=50, iods=10, parts=21, edition="2026z", dim=384
        ),
        "timing": acceptance.BuildTiming(
            started_at=None,
            finished_at=None,
            duration_seconds=None,
            per_stage_note="n/a",
            throughput_note="n/a",
        ),
        "s1": (acceptance.S1Row(notation="(0010,0010)", ok=True, detail="tag (0010,0010)"),),
        "groups": (
            acceptance.GroupMetrics(
                name="tag-en", total=10, passed=9, recall_at_5=0.9, mrr=0.8, p50_s=0.1, p95_s=0.3
            ),
            acceptance.GroupMetrics(
                name="desc-en", total=5, passed=4, recall_at_5=0.8, mrr=0.7, p50_s=0.1, p95_s=0.3
            ),
            acceptance.GroupMetrics(
                name="ru", total=5, passed=4, recall_at_5=0.8, mrr=0.7, p50_s=0.1, p95_s=0.3
            ),
            acceptance.GroupMetrics(
                name="overall",
                total=20,
                passed=17,
                recall_at_5=0.85,
                mrr=0.75,
                p50_s=0.1,
                p95_s=0.3,
            ),
        ),
        "failures": (
            acceptance.FailureRow(case_id="tag-en-03", kind="tag", lang="en", query="q", rank=None),
        ),
        "link_rows": None,
        "throughput": None,
    }
    data.update(overrides)
    return acceptance.AcceptanceRun(**data)


def test_render_report_contains_numbers_and_status(acceptance: ModuleType) -> None:
    text = acceptance.render_report(_run(acceptance))
    assert "Recall@5" in text
    assert "0.900" in text
    assert "MET" in text
    assert "NOT MET" not in text  # the fake run meets S1 and every S2 threshold
    assert "tag-en-03" in text
    assert "Not run" in text
    assert "S1" in text and "S5" in text


def test_render_report_with_links(acceptance: ModuleType) -> None:
    run = _run(
        acceptance,
        s1=(acceptance.S1Row(notation="(0010,0010)", ok=True, detail="ok"),),
        groups=(
            acceptance.GroupMetrics(
                name="tag-en", total=10, passed=9, recall_at_5=0.9, mrr=0.8, p50_s=0.1, p95_s=0.3
            ),
            acceptance.GroupMetrics(
                name="desc-en", total=5, passed=4, recall_at_5=0.8, mrr=0.7, p50_s=0.1, p95_s=0.3
            ),
            acceptance.GroupMetrics(
                name="ru", total=5, passed=4, recall_at_5=0.8, mrr=0.7, p50_s=0.1, p95_s=0.3
            ),
        ),
        failures=(),
        link_rows=(
            acceptance.LinkRow(
                url="https://example.invalid/part03.html#chapter_3",
                status=200,
                anchor_checked=True,
                anchor_ok=True,
                error=None,
            ),
        ),
    )
    text = acceptance.render_report(run)
    assert "1/1 links answered 200" in text
    assert "MET" in text
    assert "NOT MET" not in text
