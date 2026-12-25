"""Markdown renderings of the §5.11 result models (plan §5.11, §5.12; iteration It14).

FastMCP emits each tool result as ``structuredContent`` (the Pydantic model) together with a
Markdown text block; the functions here produce that text. They are pure: no I/O, no logging, and
they never raise on a valid model — an empty list renders as a short note, not as a crash.
"""

from __future__ import annotations

from dicom_docs_mcp.models import (
    CatalogListing,
    SearchResult,
    SectionRead,
    StatusResult,
    TagLookupResults,
    UidLookupResults,
    UpdateResult,
)

__all__ = [
    "render_catalog",
    "render_search",
    "render_section",
    "render_status",
    "render_tags",
    "render_uids",
    "render_update",
]


def render_tags(result: TagLookupResults) -> str:
    """Render tag lookups as Markdown: registry row, hint, usages, definitions and mentions."""
    lines: list[str] = []
    for entry in result.results:
        label = entry.parsed.tag_str or entry.input
        lines.append(f"## {label} — {entry.parsed.match_kind}")
        if entry.registry is not None:
            reg = entry.registry
            retired = " (retired)" if reg.retired else ""
            lines.append(
                f"**{reg.name}** ({reg.keyword}, {reg.vr}, VM {reg.vm}){retired} — "
                f"{reg.registry} {reg.section_label}"
            )
            if reg.url:
                lines.append(f"<{reg.url}>")
        if entry.hint is not None:
            lines.append(f"_Hint:_ {entry.hint}")
        lines.append(
            f"{entry.usage_total} usage(s), {len(entry.definitions)} definition(s), "
            f"{len(entry.mentions)} mention(s)."
        )
        for usage in entry.usages:
            lines.append(
                f"- {usage.part} {usage.owner_kind} **{usage.owner}** [{usage.type_code}]: "
                f"{usage.description}"
            )
        for definition in entry.definitions:
            lines.append(
                f"- Definition {definition.part} {definition.section_label}: {definition.text_md}"
            )
        for mention in entry.mentions:
            lines.append(f"- Mention {mention.part} {mention.section_label}: {mention.snippet}")
        lines.append("")
    return "\n".join(lines).strip() or "No tag matches."


def render_uids(result: UidLookupResults) -> str:
    """Render UID lookups as Markdown: one line per match with its SOP class context."""
    if not result.results:
        return "No UID matches."
    lines: list[str] = []
    for entry in result.results:
        lines.append(
            f"- **{entry.uid}** {entry.name} ({entry.uid_type}) — {entry.part} "
            f"{entry.section_label} {entry.title}"
        )
        if entry.sop_class is not None:
            sop = entry.sop_class
            lines.append(f"  - SOP class: IOD {sop.iod or 'unknown'}")
        if entry.url:
            lines.append(f"  - <{entry.url}>")
    return "\n".join(lines)


def render_search(result: SearchResult) -> str:
    """Render a search result as Markdown: hits, code matches, tag match and degraded mode."""
    lines: list[str] = []
    degraded = f" _(degraded: {result.degraded})_" if result.degraded is not None else ""
    lines.append(
        f"{len(result.hits)} hit(s) of {result.candidate_count} candidate chunk(s){degraded}."
    )
    for hit in result.hits:
        sources = "+".join(hit.sources)
        lines.append(
            f"{hit.rank}. [{hit.score:.3f}] {hit.part} {hit.section_label} {hit.section_title} "
            f"({sources})"
        )
        lines.append(f"   {hit.snippet}")
        if hit.url:
            lines.append(f"   <{hit.url}>")
    for code in result.codes:
        lines.append(f"- Code {code.cid} {code.code_value} = {code.meaning} ({code.scheme})")
    if result.tag_match is not None:
        tag = result.tag_match
        lines.append(f"- Tag {tag.tag_str} **{tag.name}** ({tag.keyword}, {tag.vr})")
    return "\n".join(lines)


def render_section(result: SectionRead) -> str:
    """Render a section read as Markdown: heading, breadcrumb, text, tables and paging."""
    lines: list[str] = [f"# {result.label} {result.title}", result.breadcrumb]
    if result.text_md:
        lines.append(result.text_md)
    for table in result.tables:
        lines.append(f"## Table {table.label}: {table.caption}")
        lines.append(table.markdown)
    if result.next_offset is not None:
        lines.append(
            f"_Truncated: the next page starts at offset {result.next_offset} "
            f"of {result.char_count}._"
        )
    if result.url:
        lines.append(f"<{result.url}>")
    return "\n".join(lines)


def render_catalog(result: CatalogListing) -> str:
    """Render a catalog listing as Markdown: one line per item."""
    lines: list[str] = [f"{result.kind}: {result.total} item(s), offset {result.offset}."]
    for item in result.items:
        extra = item.title or item.label or ""
        lines.append(f"- {item.id}: {item.name} {extra}".rstrip())
    return "\n".join(lines)


def render_status(result: StatusResult) -> str:
    """Render the status as Markdown: edition, index, job, storage and update state."""
    index = result.index
    lines: list[str] = [f"# Status — edition {result.edition or 'unknown'}"]
    key = f" ({index.key})" if index.key else ""
    lines.append(f"Index: {index.status}{key}")
    if index.status == "ready":
        lines.append(f"- {index.chunk_count} chunk(s), built at {index.built_at or 'unknown'}")
        for part in index.parts:
            lines.append(
                f"  - {part.part}: {part.chunk_count} chunk(s), {part.warning_count} warning(s)"
            )
        if index.embedding is not None:
            lines.append(
                f"  - embedding: {index.embedding.provider} / {index.embedding.model} "
                f"(dim {index.embedding.dim})"
            )
    if result.job is not None:
        lines.append(
            f"Job: {result.job.stage} {result.job.done}/{result.job.total} — {result.job.message}"
        )
    if result.remote_edition is not None:
        lines.append(
            f"Remote edition: {result.remote_edition} "
            f"(checked {result.last_edition_check_at or 'unknown'})"
        )
    if result.update_available:
        lines.append("Update available: yes")
    if result.unmapped_iods:
        lines.append(f"Unmapped IODs: {', '.join(result.unmapped_iods[:10])}")
    lines.append(f"Source: {result.storage.xml_dir}")
    lines.append(f"Cache: {result.storage.cache_dir}")
    lines.append(f"Config: {result.storage.config_path or '(built-in defaults)'}")
    return "\n".join(lines)


def render_update(result: UpdateResult) -> str:
    """Render the update result as Markdown: state, job progress and change summary."""
    lines: list[str] = ["# Update documentation"]
    if result.already_running:
        lines.append("A build job is already running; this call changed nothing.")
    elif result.up_to_date:
        lines.append(f"The index is up to date (edition {result.edition or 'unknown'}).")
    elif result.started:
        lines.append("A build job was started.")
    if result.previous_edition is not None:
        lines.append(f"Previous edition: {result.previous_edition}")
    if result.job is not None:
        lines.append(
            f"Job: {result.job.stage} {result.job.done}/{result.job.total} — {result.job.message}"
        )
    if result.changed is not None:
        c = result.changed
        lines.append(
            f"Changed: {c.downloaded_files} downloaded, {c.reused_files} reused, "
            f"{c.chunks_embedded} chunks embedded."
        )
    if result.error is not None:
        lines.append(f"Error: {result.error}")
    if result.retry_after_seconds is not None:
        lines.append(f"Retry after {result.retry_after_seconds} second(s).")
    return "\n".join(lines)
