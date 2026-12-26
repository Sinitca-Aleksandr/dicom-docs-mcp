"""Tests of the six It14 read tools over the in-memory MCP client (plan §5.11, §5.12).

Every tool is called through ``fastmcp.Client`` against an app built over a fake-provider index in
``tmp_path``. The tests cover the It14 acceptance: ``tools/list`` with annotations, titles and
described parameters; ``result.structured_content`` equal to the §5.11 Pydantic model; ``part``
notation normalisation; the §5.11 caps; ``read_section`` paging; and the not-ready ``ToolError``
carrying the build stage and progress.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import pytest
from fastmcp import Client
from fastmcp.client.client import CallToolResult
from fastmcp.exceptions import ToolError
from mcp.types import TextContent

from dicom_docs_mcp.index import lookups
from dicom_docs_mcp.index.manager import IndexHandle
from dicom_docs_mcp.models import (
    CatalogListing,
    SearchResult,
    SectionRead,
    StatusResult,
    TagLookupResults,
    UidLookupResults,
)
from dicom_docs_mcp.server.app import create_app
from dicom_docs_mcp.server.context import ServerContext
from dicom_docs_mcp.server.status import build_status


@pytest.fixture
def handle(ctx: ServerContext) -> Iterator[IndexHandle]:
    """Yield a refcounted lease on the active index, closed afterwards."""
    lease = ctx.manager.acquire()
    try:
        yield lease
    finally:
        lease.close()


async def _call(client: Client, name: str, arguments: dict[str, Any]) -> CallToolResult:
    """Call ``name`` and return the parsed result, raising on a tool error."""
    return await client.call_tool(name, arguments)


# --- tools/list -----------------------------------------------------------------------------------


async def test_tools_list_has_seven_tools(client: Client) -> None:
    """``tools/list`` returns the six read tools and the update tool with annotations and titles."""
    tools = await client.list_tools()
    by_name = {tool.name: tool for tool in tools}
    assert set(by_name) == {
        "lookup_tag",
        "lookup_uid",
        "search_docs",
        "read_section",
        "list_catalog",
        "get_status",
        "update_documentation",
    }
    read_names = {
        "lookup_tag",
        "lookup_uid",
        "search_docs",
        "read_section",
        "list_catalog",
        "get_status",
    }
    for tool in tools:
        annotations = tool.annotations
        assert annotations is not None, tool.name
        assert annotations.destructive_hint is False, tool.name
        assert annotations.idempotent_hint is True, tool.name
        assert tool.title, tool.name
        assert tool.description, tool.name
        if tool.name in read_names:
            assert annotations.read_only_hint is True, tool.name
            assert annotations.open_world_hint is False, tool.name
        else:
            assert annotations.read_only_hint is False, tool.name
            assert annotations.open_world_hint is True, tool.name
        for prop in tool.input_schema.get("properties", {}).values():
            assert prop.get("description"), f"{tool.name} has an undescribed parameter"


async def test_instructions_carry_the_edition(client: Client) -> None:
    """The ``initialize`` instructions are the §5.12 string with the active edition."""
    instructions = client.instructions
    assert instructions is not None
    assert instructions.startswith("DICOM Standard documentation (edition 2026z).")
    assert "Cite the url field." in instructions


# --- lookup_tag ----------------------------------------------------------------------------------


async def test_lookup_tag_matches_the_model(
    client: Client, ctx: ServerContext, handle: IndexHandle
) -> None:
    """``lookup_tag`` returns the §5.11 ``TagLookupResults`` model exactly."""
    expected = lookups.lookup_tags(
        handle.reader,
        ["(0010,0010)"],
        html_base_url=ctx.config.settings.source.html_base_url,
    )
    expected = ctx.fill(expected, handle.key)
    result = await _call(client, "lookup_tag", {"tags": ["(0010,0010)"]})
    assert result.structured_content is not None
    assert TagLookupResults.model_validate(result.structured_content) == expected
    block = result.content[0]
    assert isinstance(block, TextContent)
    assert block.text.startswith("## (0010,0010)")


async def test_lookup_tag_by_keyword_and_registry(client: Client) -> None:
    """A keyword input resolves to the registry row with usages, definitions and mentions."""
    result = await _call(client, "lookup_tag", {"tags": ["PatientName"]})
    assert result.structured_content is not None
    entry = result.structured_content["results"][0]
    assert entry["parsed"]["match_kind"] == "registry"
    assert entry["registry"]["keyword"] == "PatientName"
    assert entry["usage_total"] >= 2
    assert result.structured_content["edition"] == "2026z"


async def test_lookup_tag_accepts_a_single_value(client: Client) -> None:
    """A single tag string is accepted as a one-item list (§5.11 common rule)."""
    result = await _call(client, "lookup_tag", {"tags": "(0010,0010)"})
    assert result.structured_content is not None
    assert len(result.structured_content["results"]) == 1


async def test_lookup_tag_part_notation_normalized(client: Client) -> None:
    """The ``part`` filter accepts every §5.1 notation and normalises to the canonical ``PS3.03``.

    The corpus holds one usage of ``(0010,0010)`` in ``PS3.05`` as well: a notation that did not
    normalise to the canonical ``PS3.03`` would filter every usage out, so ``usage_total`` and
    the usage parts prove the filter really applied.
    """
    expected: dict[str, Any] | None = None
    for notation in ("PS3-3", "3", "PS3.03", "ps3.3", "PS03", "part03"):
        result = await _call(client, "lookup_tag", {"tags": ["(0010,0010)"], "part": notation})
        assert result.structured_content is not None
        entry = result.structured_content["results"][0]
        assert entry["parsed"]["tag_str"] == "(0010,0010)"
        assert entry["usage_total"] == 2, f"the {notation!r} filter dropped the PS3.03 usages"
        assert {usage["part"] for usage in entry["usages"]} == {"PS3.03"}
        if expected is None:
            expected = result.structured_content
        else:
            assert result.structured_content == expected, f"{notation!r} differs from PS3-3"
    unfiltered = await _call(client, "lookup_tag", {"tags": ["(0010,0010)"]})
    assert unfiltered.structured_content is not None
    assert unfiltered.structured_content["results"][0]["usage_total"] == 3


async def test_lookup_tag_max_usages_cap(client: Client) -> None:
    """``max_usages`` above 100 is rejected by the §5.11 cap."""
    with pytest.raises(ToolError):
        await _call(client, "lookup_tag", {"tags": ["(0010,0010)"], "max_usages": 101})


async def test_lookup_tag_rejects_more_than_fifty_tags(client: Client) -> None:
    """More than 50 tag inputs are rejected by the §5.11 1..50 cap."""
    with pytest.raises(ToolError, match="1..50"):
        await _call(client, "lookup_tag", {"tags": ["(0010,0010)"] * 51})


# --- lookup_uid ----------------------------------------------------------------------------------


async def test_lookup_uid_matches_the_model(
    client: Client, ctx: ServerContext, handle: IndexHandle
) -> None:
    """``lookup_uid`` returns the §5.11 ``UidLookupResults`` model exactly."""
    expected = lookups.lookup_uids(
        handle.reader,
        uid="1.2.840.10008.1.1",
        html_base_url=ctx.config.settings.source.html_base_url,
    )
    expected = ctx.fill(expected, handle.key)
    result = await _call(client, "lookup_uid", {"uid": "1.2.840.10008.1.1"})
    assert result.structured_content is not None
    assert UidLookupResults.model_validate(result.structured_content) == expected


async def test_lookup_uid_sop_class_context(client: Client) -> None:
    """A SOP class UID carries its SOP class context with the IOD name."""
    result = await _call(client, "lookup_uid", {"uid": "1.2.840.10008.1.1"})
    assert result.structured_content is not None
    entry = result.structured_content["results"][0]
    assert entry["sop_class"] is not None
    assert entry["sop_class"]["iod"] == "CT Image"


async def test_lookup_uid_needs_uid_or_name(client: Client) -> None:
    """A call with neither ``uid`` nor ``name`` raises a ``ToolError``."""
    with pytest.raises(ToolError):
        await _call(client, "lookup_uid", {})


async def test_lookup_uid_limit_cap(client: Client) -> None:
    """``limit`` above 100 is rejected by the §5.11 cap."""
    with pytest.raises(ToolError):
        await _call(client, "lookup_uid", {"uid": "1.2.840.10008.1.1", "limit": 101})


# --- search_docs ---------------------------------------------------------------------------------


async def test_search_docs_matches_the_model(client: Client) -> None:
    """``search_docs`` returns the §5.11 ``SearchResult`` model with hits and filters."""
    result = await _call(client, "search_docs", {"query": "CT image pixel data"})
    assert result.structured_content is not None
    model = SearchResult.model_validate(result.structured_content)
    assert model.hits, "expected at least one hit"
    assert model.filters.include_generic is True
    assert result.structured_content["edition"] == "2026z"


async def test_search_docs_part_notation_normalized(client: Client) -> None:
    """The ``part`` filter ``PS3-3`` normalises to ``PS3.03`` in the echoed filters."""
    result = await _call(client, "search_docs", {"query": "pixel", "part": "PS3-3"})
    assert result.structured_content is not None
    assert result.structured_content["filters"]["part"] == "PS3.03"


async def test_search_docs_modality_filter(client: Client) -> None:
    """The ``modality`` filter narrows the candidates to the CT-scoped chunks."""
    result = await _call(client, "search_docs", {"query": "image", "modality": "CT"})
    assert result.structured_content is not None
    assert result.structured_content["filters"]["modality"] == "CT"
    assert result.structured_content["candidate_count"] >= 1


async def test_search_docs_kinds_filter(client: Client) -> None:
    """The ``kinds`` filter keeps only hits of the requested chunk kind (§5.11)."""
    unfiltered = await _call(client, "search_docs", {"query": "pixel"})
    assert unfiltered.structured_content is not None
    kinds = {hit["kind"] for hit in unfiltered.structured_content["hits"]}
    assert "attribute_row" in kinds, "the corpus must hold a non-narrative hit to filter"
    narrowed = await _call(client, "search_docs", {"query": "pixel", "kinds": ["narrative"]})
    assert narrowed.structured_content is not None
    hits = narrowed.structured_content["hits"]
    assert hits, "the narrative filter must keep the narrative hits"
    for hit in hits:
        assert hit["kind"] == "narrative"
    assert len(hits) < len(unfiltered.structured_content["hits"])


async def test_search_docs_kinds_accepts_a_single_string(client: Client) -> None:
    """A single-string ``kinds`` works as a one-item list (§5.11 common list rule)."""
    result = await _call(client, "search_docs", {"query": "pixel", "kinds": "attribute_row"})
    assert result.structured_content is not None
    hits = result.structured_content["hits"]
    assert hits, "the attribute-row chunk must match the query"
    assert {hit["kind"] for hit in hits} == {"attribute_row"}


async def test_search_docs_query_cap(client: Client) -> None:
    """A query longer than 2000 characters is rejected by the §5.11 cap."""
    with pytest.raises(ToolError):
        await _call(client, "search_docs", {"query": "x" * 2001})


async def test_search_docs_limit_cap(client: Client) -> None:
    """``limit`` above 25 is rejected by the §5.11 cap."""
    with pytest.raises(ToolError):
        await _call(client, "search_docs", {"query": "pixel", "limit": 26})


# --- read_section -------------------------------------------------------------------------------


async def test_read_section_matches_the_model(
    client: Client, ctx: ServerContext, handle: IndexHandle
) -> None:
    """``read_section`` returns the §5.11 ``SectionRead`` model exactly."""
    expected = lookups.read_section(
        handle.reader,
        "PS3.03",
        "sect_page",
        html_base_url=ctx.config.settings.source.html_base_url,
    )
    expected = ctx.fill(expected, handle.key)
    result = await _call(client, "read_section", {"part": "PS3.03", "section": "sect_page"})
    assert result.structured_content is not None
    assert SectionRead.model_validate(result.structured_content) == expected


async def test_read_section_part_notation_normalized(client: Client) -> None:
    """The ``part`` argument ``PS3-3`` normalises to ``PS3.03`` in the result."""
    result = await _call(client, "read_section", {"part": "PS3-3", "section": "sect_page"})
    assert result.structured_content is not None
    assert result.structured_content["part"] == "PS3.03"


async def test_read_section_paging(client: Client, page_text: str) -> None:
    """``offset`` and ``max_chars`` page the section text without gaps or overlaps."""
    first = await _call(
        client, "read_section", {"part": "PS3.03", "section": "sect_page", "max_chars": 100}
    )
    assert first.structured_content is not None
    assert first.structured_content["char_count"] == 500
    assert first.structured_content["next_offset"] == 100
    collected: str = first.structured_content["text_md"]
    assert collected == page_text[:100]
    offset: int | None = first.structured_content["next_offset"]
    pages = 1
    while offset is not None:
        assert pages <= 6, "the paging does not terminate"
        page = await _call(
            client,
            "read_section",
            {"part": "PS3.03", "section": "sect_page", "offset": offset, "max_chars": 100},
        )
        assert page.structured_content is not None
        text: str = page.structured_content["text_md"]
        assert text, "a page is empty"
        assert text != collected[:100], "the second page must differ from the first"
        collected += text
        offset = page.structured_content["next_offset"]
        pages += 1
    assert collected == page_text, "the pages must cover the section without gaps or overlaps"


async def test_read_section_tables(client: Client) -> None:
    """``include_tables`` returns the section tables as Markdown."""
    result = await _call(client, "read_section", {"part": "PS3.03", "section": "sect_page"})
    assert result.structured_content is not None
    tables = result.structured_content["tables"]
    assert any(table["label"] == "C.7-1" for table in tables)


async def test_read_section_max_chars_cap(client: Client) -> None:
    """``max_chars`` above 40000 is rejected by the §5.11 cap."""
    with pytest.raises(ToolError):
        await _call(
            client, "read_section", {"part": "PS3.03", "section": "sect_page", "max_chars": 40001}
        )


# --- list_catalog -------------------------------------------------------------------------------


async def test_list_catalog_matches_the_model(
    client: Client, ctx: ServerContext, handle: IndexHandle
) -> None:
    """``list_catalog`` returns the §5.11 ``CatalogListing`` model exactly."""
    expected = lookups.list_catalog(handle.reader, "iods")
    expected = ctx.fill(expected, handle.key)
    result = await _call(client, "list_catalog", {"kind": "iods"})
    assert result.structured_content is not None
    assert CatalogListing.model_validate(result.structured_content) == expected


async def test_list_catalog_kinds_and_query(client: Client) -> None:
    """Each catalog kind lists its entries and ``query`` filters by substring."""
    parts = await _call(client, "list_catalog", {"kind": "parts"})
    assert parts.structured_content is not None
    assert parts.structured_content["total"] == 2
    iod_query = await _call(client, "list_catalog", {"kind": "iods", "query": "ct"})
    assert iod_query.structured_content is not None
    assert iod_query.structured_content["total"] == 1


async def test_list_catalog_limit_cap(client: Client) -> None:
    """``limit`` above 1000 is rejected by the §5.11 cap."""
    with pytest.raises(ToolError):
        await _call(client, "list_catalog", {"kind": "iods", "limit": 1001})


# --- get_status ---------------------------------------------------------------------------------


async def test_get_status_matches_the_model(client: Client) -> None:
    """``get_status`` returns the §5.11 ``StatusResult`` with a ready index."""
    result = await _call(client, "get_status", {})
    assert result.structured_content is not None
    model = StatusResult.model_validate(result.structured_content)
    assert model.index.status == "ready"
    assert model.edition == "2026z"
    assert model.index.chunk_count >= 1


async def test_get_status_uses_the_shared_builder(client: Client, ctx: ServerContext) -> None:
    """``get_status`` returns exactly the shared builder output the CLI ``status`` uses."""
    expected = build_status(ctx)
    result = await _call(client, "get_status", {})
    assert result.structured_content is not None
    assert StatusResult.model_validate(result.structured_content) == expected


# --- not-ready ----------------------------------------------------------------------------------


async def test_read_tool_raises_not_ready_with_stage(empty_ctx: ServerContext) -> None:
    """A read tool over a missing index raises a ``ToolError`` naming the stage and progress."""
    app = create_app(empty_ctx)
    async with Client(app) as client:
        with pytest.raises(ToolError) as excinfo:
            await client.call_tool("search_docs", {"query": "anything"})
        message = str(excinfo.value)
        assert "Documentation index is not ready" in message
        assert "stage=no_index" in message
        assert "0/0" in message


async def test_get_status_reports_missing(empty_ctx: ServerContext) -> None:
    """``get_status`` over a missing index reports ``status="missing"`` instead of raising."""
    app = create_app(empty_ctx)
    async with Client(app) as client:
        result = await client.call_tool("get_status", {})
        assert result.structured_content is not None
        assert result.structured_content["index"]["status"] == "missing"
        assert result.structured_content["edition"] is None


async def test_read_tools_raise_not_ready(empty_ctx: ServerContext) -> None:
    """Every read tool raises the not-ready ``ToolError``; ``get_status`` reports missing."""
    app = create_app(empty_ctx)
    async with Client(app) as client:
        for name, arguments in (
            ("lookup_tag", {"tags": ["(0010,0010)"]}),
            ("lookup_uid", {"uid": "1.2.840.10008.1.1"}),
            ("search_docs", {"query": "anything"}),
            ("read_section", {"part": "PS3.03", "section": "sect_page"}),
            ("list_catalog", {"kind": "iods"}),
        ):
            with pytest.raises(ToolError, match="Documentation index is not ready"):
                await client.call_tool(name, arguments)
        status = await client.call_tool("get_status", {})
        assert status.structured_content is not None
        assert status.structured_content["index"]["status"] == "missing"
