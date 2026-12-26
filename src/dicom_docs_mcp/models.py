"""The Pydantic v2 result models of the MCP tools (plan §5.11; iteration It12).

Every model here mirrors one result shape of the §5.11 tool table; the read lookups of
:mod:`dicom_docs_mcp.index.lookups`, the hybrid search of :mod:`dicom_docs_mcp.index.search`
and the server tools all return these models, and FastMCP serialises them as ``structuredContent``.
Every result carries ``edition`` and ``update_available`` through :class:`ToolResult`; the lookups
leave them at their defaults and the server fills them from the active index.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

__all__ = [
    "CatalogItem",
    "CatalogKind",
    "CatalogListing",
    "SearchCodeMatch",
    "SearchExtra",
    "SearchFilters",
    "SearchHit",
    "SearchResult",
    "SearchSource",
    "SearchTagMatch",
    "SectionRead",
    "SectionRef",
    "SectionTable",
    "StatusEmbedding",
    "StatusIndex",
    "StatusJob",
    "StatusPart",
    "StatusResult",
    "StatusStorage",
    "TagDefinition",
    "TagLookupResult",
    "TagLookupResults",
    "TagMention",
    "TagParsed",
    "TagRegistry",
    "TagUsage",
    "ToolResult",
    "UidLookupResult",
    "UidLookupResults",
    "UidSopClass",
    "UpdateChanged",
    "UpdateResult",
]


class ToolResult(BaseModel):
    """Common fields of every tool result (plan §5.11).

    ``edition`` is the edition string of the active index or ``None`` when it is unknown;
    ``update_available`` says whether a newer remote edition exists. The lookups leave both at
    their defaults; the server fills them in.
    """

    edition: str | None = None
    """Edition string of the active index, or ``None``."""

    update_available: bool = False
    """Whether a newer documentation edition is available."""


# --- search_docs -------------------------------------------------------------------------------

SearchSource = Literal["vector", "keyword"]
"""The two retrieval sources a hit can come from (plan §5.11)."""


class SearchExtra(BaseModel):
    """Structured context of a hit when the chunk belongs to a known object (plan §5.11)."""

    module: str | None = None
    """Name of the module the chunk's section belongs to, else ``None``."""

    macro: str | None = None
    """Name of the macro the chunk's section belongs to, else ``None``."""

    iods: list[str] = Field(default_factory=list)
    """Names of the IODs bounding the chunk, at most eight."""

    cid: str | None = None
    """``"CID <n>"`` of a context-group chunk, else ``None``."""

    code_value: str | None = None
    """Code Value of a code chunk, else ``None``."""

    meaning: str | None = None
    """Code Meaning of a code chunk, else ``None``."""


class SearchHit(BaseModel):
    """One fused search result (plan §5.11, ``search_docs`` ``hits[]``)."""

    rank: int = Field(ge=1)
    """1-based position in the result list."""

    score: float = Field(ge=0.0, le=1.0)
    """Fused score normalised to 0..1 (1 = the best hit)."""

    sources: list[SearchSource]
    """Which retrievals produced the hit: ``"vector"``, ``"keyword"`` or both."""

    similarity: float | None = None
    """Cosine similarity of the best vector match, ``None`` for keyword-only hits."""

    part: str
    """Canonical part id of the chunk's section."""

    section_label: str
    """Label of the chunk's section."""

    section_title: str
    """Title of the chunk's section."""

    breadcrumb: str
    """Breadcrumb of the chunk's section."""

    kind: str
    """Chunk kind (``narrative``, ``attribute_row``, …)."""

    snippet: str
    """Matching text around the query, at most the snippet cap of §5.11."""

    tags: list[str]
    """Data element tags of the chunk as ``"(gggg,eeee)"`` strings."""

    anchor_id: str
    """First ``xml:id`` inside the chunk, for the deep link."""

    section_id: str
    """``section_id`` of the chunk's section, for ``read_section``."""

    url: str
    """HTML url of the anchor or section."""

    extra: SearchExtra | None = None
    """Structured context when applicable, else ``None``."""


class SearchCodeMatch(BaseModel):
    """One PS3.16 code match of a query (plan §5.11, ``codes[]``, at most five)."""

    cid: str
    """``"CID <n>"`` of the context group."""

    title: str
    """Title of the context group."""

    code_value: str
    """Code Value cell of the row."""

    scheme: str
    """Coding Scheme Designator cell of the row."""

    meaning: str
    """Code Meaning cell of the row."""

    url: str
    """HTML url of the context group section."""


class SearchTagMatch(BaseModel):
    """Registry entry of a tag or keyword found inside the query (plan §5.11 ``tag_match``)."""

    tag_str: str
    """Tag as ``"(gggg,eeee)"``."""

    name: str
    """Name of the data element."""

    keyword: str
    """DICOM keyword of the data element."""

    vr: str
    """Value Representation of the data element."""


class SearchFilters(BaseModel):
    """Echo of the filters a search ran with (plan §5.11 ``filters``)."""

    part: str | None = None
    """Canonical part id filter, or ``None``."""

    modality: str | None = None
    """Modality code filter, or ``None``."""

    iod: str | None = None
    """IOD name filter, or ``None``."""

    include_generic: bool = True
    """Whether generic chunks stay in the candidate set."""


class SearchResult(ToolResult):
    """Result of :func:`dicom_docs_mcp.index.search.hybrid_search` (plan §5.11)."""

    hits: list[SearchHit]
    """Fused hits, best first, at most ``limit`` of them."""

    codes: list[SearchCodeMatch] = Field(default_factory=list)
    """PS3.16 code matches of the query, at most five."""

    tag_match: SearchTagMatch | None = None
    """Registry entry of a tag inside the query, else ``None``."""

    filters: SearchFilters
    """The filters the search ran with."""

    candidate_count: int
    """Size of the candidate set the fusion ran over."""

    degraded: Literal["vector_unavailable", "no_vectors"] | None = None
    """Why the vector leg is missing: the provider failed, or the index holds no vectors."""


# --- lookup_tag -------------------------------------------------------------------------------


class TagParsed(BaseModel):
    """How one ``lookup_tag`` input parsed (plan §5.11 ``parsed``)."""

    tag_int: int | None = None
    """Packed tag value ``group << 16 | element``, ``None`` when the input is no tag."""

    tag_str: str
    """Tag as ``"(gggg,eeee)"``, empty when the input is no tag."""

    keyword: str | None = None
    """DICOM keyword of the resolved registry entry, ``None`` when the tag is unknown."""

    match_kind: Literal["registry", "retired", "not_found"]
    """Whether the tag is in the registry, retired there, or unknown."""


class TagRegistry(BaseModel):
    """The registry row of a tag (plan §5.11 ``registry``, ``None`` when not found)."""

    name: str
    """Name of the data element."""

    keyword: str
    """DICOM keyword."""

    vr: str
    """Value Representation."""

    vm: str
    """Value Multiplicity."""

    retired: bool
    """Whether the element is retired in this edition."""

    registry: str
    """Registry the row comes from (``"PS3.06"``, …)."""

    part: str
    """Canonical part id of the registry section."""

    section_label: str
    """Label of the registry section."""

    url: str
    """HTML url of the registry section."""


class TagUsage(BaseModel):
    """One grouped attribute usage of a tag (plan §5.11 ``usages[]``)."""

    part: str
    """Canonical part id of the owner table."""

    owner_kind: str
    """``module``, ``macro`` or ``other``: what owns the table."""

    owner: str
    """Name of the owning module or macro."""

    type_code: str
    """Type cell of the row (``M``, ``U``, …)."""

    description: str
    """Description cell, capped at 600 characters (§5.11)."""

    iods: list[str]
    """Up to eight IOD names the owner belongs to."""

    iod_count: int
    """Total number of IODs the owner belongs to."""

    modalities: list[str]
    """Modality codes of those IODs."""

    section_label: str
    """Label of the owner section."""

    url: str
    """HTML url of the owner section."""


class TagDefinition(BaseModel):
    """One definition source of a tag (plan §5.11 ``definitions[]``)."""

    part: str
    """Canonical part id."""

    section_label: str
    """Label of the defining section."""

    title: str
    """Title of the defining section."""

    text_md: str
    """Definition text as Markdown, capped at 2500 characters (§5.11)."""

    url: str
    """HTML url of the defining section."""


class TagMention(BaseModel):
    """One chunk mentioning a tag (plan §5.11 ``mentions[]``)."""

    part: str
    """Canonical part id."""

    section_label: str
    """Label of the mentioning section."""

    title: str
    """Title of the mentioning section."""

    snippet: str
    """Chunk text around the tag, capped like a search snippet."""

    url: str
    """HTML url of the chunk anchor."""


class TagLookupResult(BaseModel):
    """Everything one ``lookup_tag`` input returns (plan §5.11 ``results[]``)."""

    input: str
    """The input string as the caller gave it."""

    parsed: TagParsed
    """How the input parsed."""

    registry: TagRegistry | None = None
    """The registry row, always returned when the tag is known (§5.11)."""

    hint: str | None = None
    """Classification of an unknown tag, or ``"unknown keyword"``, else ``None``."""

    usages: list[TagUsage] = Field(default_factory=list)
    """Attribute usages grouped per (part, owner), capped at ``max_usages``."""

    usage_total: int
    """Total number of usages before the cap."""

    definitions: list[TagDefinition] = Field(default_factory=list)
    """Up to five definition sources (§5.11)."""

    mentions: list[TagMention] = Field(default_factory=list)
    """Up to fifteen chunks mentioning the tag (§5.11)."""


class TagLookupResults(ToolResult):
    """Result of :func:`dicom_docs_mcp.index.lookups.lookup_tags` (plan §5.11)."""

    results: list[TagLookupResult]
    """One entry per input tag, in input order."""


# --- lookup_uid -------------------------------------------------------------------------------


class UidSopClass(BaseModel):
    """SOP class context of a UID (plan §5.11 ``sop_class``, ``None`` when not a SOP class)."""

    iod: str | None = None
    """Name of the IOD the SOP class belongs to, else ``None``."""

    ps3_3_section: str | None = None
    """Section id of the PS3.3 IOD definition, else ``None``."""

    ps3_4_section: str | None = None
    """Section id of the PS3.4 SOP class definition, else ``None``."""


class UidLookupResult(BaseModel):
    """One UID match (plan §5.11 ``lookup_uid`` ``results[]``)."""

    uid: str
    """The UID as stored."""

    name: str
    """Name of the UID."""

    uid_type: str
    """Type of the UID (SOP Class, Interface, …)."""

    part: str
    """Canonical part id."""

    section_label: str
    """Label of the section that defines the UID."""

    title: str
    """Title of that section."""

    url: str
    """HTML url of the section."""

    sop_class: UidSopClass | None = None
    """SOP class context when the UID is a SOP class, else ``None``."""


class UidLookupResults(ToolResult):
    """Result of :func:`dicom_docs_mcp.index.lookups.lookup_uids` (plan §5.11)."""

    results: list[UidLookupResult]
    """Up to ``limit`` matches, best first."""


# --- read_section ------------------------------------------------------------------------------


class SectionRef(BaseModel):
    """Reference to a section: the parent and the children of ``read_section`` (§5.11)."""

    label: str
    """Label of the section."""

    title: str
    """Title of the section."""

    section_id: str
    """``section_id`` of the section."""


class SectionTable(BaseModel):
    """One table of a section as Markdown (plan §5.11 ``tables[]``)."""

    label: str
    """Label of the table."""

    caption: str
    """Caption of the table."""

    markdown: str
    """Normalized Markdown of the table grid."""


class SectionRead(ToolResult):
    """Result of :func:`dicom_docs_mcp.index.lookups.read_section` (plan §5.11)."""

    part: str
    """Canonical part id."""

    section_id: str
    """``section_id`` of the section that was read."""

    label: str
    """Label of the section."""

    title: str
    """Title of the section."""

    breadcrumb: str
    """Breadcrumb of the section."""

    parent: SectionRef | None = None
    """Parent section reference, ``None`` at the top."""

    children: list[SectionRef] = Field(default_factory=list)
    """Direct child sections in document order."""

    text_md: str
    """Section prose as Markdown: the page starting at ``offset``, at most ``max_chars``
    characters (§5.11: 40000 per call)."""

    tables: list[SectionTable] = Field(default_factory=list)
    """Tables of the section when ``include_tables``."""

    char_count: int
    """Total character count of the section text before paging."""

    next_offset: int | None = None
    """Offset of the next page when ``text_md`` was truncated, else ``None``."""

    url: str
    """HTML url of the section."""


# --- list_catalog ------------------------------------------------------------------------------


CatalogKind = Literal[
    "parts", "modalities", "iods", "modules", "macros", "context_groups", "uid_types"
]
"""The seven catalog kinds of ``list_catalog`` (plan §5.11)."""


class CatalogItem(BaseModel):
    """One catalog entry (plan §5.11 ``items[]``); the optional fields depend on ``kind``."""

    id: str
    """Identifier of the entry: part id, modality code, IOD name, module/macro name, CID, …"""

    name: str
    """Display name of the entry."""

    title: str | None = None
    """Title, for parts, IODs and context groups."""

    label: str | None = None
    """Label, for modules and macros."""

    chunk_count: int | None = None
    """Chunks scoped to the entry, for IODs and modules."""

    iod_count: int | None = None
    """IODs of the entry, for modules and SOP-class-like entries."""

    code_count: int | None = None
    """Codes of the entry, for context groups and modalities listings."""


class CatalogListing(ToolResult):
    """Result of :func:`dicom_docs_mcp.index.lookups.list_catalog` (plan §5.11)."""

    kind: CatalogKind
    """The catalog kind that was listed."""

    total: int
    """Number of entries before ``offset`` and ``limit``."""

    offset: int
    """Offset the page starts at."""

    items: list[CatalogItem] = Field(default_factory=list)
    """The page of entries, filtered by ``query`` when given."""


# --- get_status -------------------------------------------------------------------------------


class StatusPart(BaseModel):
    """One indexed part (plan §5.11 ``index.parts[]``)."""

    part: str
    """Canonical part id."""

    title: str
    """Title of the part."""

    status: str
    """Extraction status of the part."""

    chunk_count: int
    """Chunks of the part."""

    warning_count: int
    """Build warnings recorded for the part."""


class StatusEmbedding(BaseModel):
    """Embedding setup of the index (plan §5.11 ``index.embedding``)."""

    provider: str
    """Provider name (``local``, ``openai_compatible``, …)."""

    model: str
    """Model identifier."""

    dim: int
    """Vector dimension."""


class StatusIndex(BaseModel):
    """State of the active index (plan §5.11 ``index``)."""

    status: Literal["ready", "building", "missing", "error"]
    """Whether the index is ready, being built, missing or broken."""

    key: str | None = None
    """Index key ``<edition>-<hash8>``, ``None`` when no index exists."""

    built_at: str | None = None
    """ISO-8601 build time from READY, ``None`` when not ready."""

    chunk_count: int = 0
    """Number of chunks, 0 when not ready."""

    parts: list[StatusPart] = Field(default_factory=list)
    """Per-part rows, empty when not ready."""

    embedding: StatusEmbedding | None = None
    """Embedding setup from the index meta, ``None`` when unknown."""


class StatusJob(BaseModel):
    """State of the background job (plan §5.11 ``job``); mirrors
    :class:`dicom_docs_mcp.index.jobs.Job`."""

    stage: str
    """Current stage of the job."""

    done: int
    """Units done."""

    total: int
    """Units total."""

    message: str
    """Human-readable progress message."""

    started_at: str | None = None
    """ISO-8601 start time, ``None`` when the job has not started."""

    error: str | None = None
    """Error of a failed job, else ``None``."""


class StatusStorage(BaseModel):
    """Storage paths of the installation (plan §5.11 ``storage``)."""

    xml_dir: str
    """Directory with the downloaded source XML."""

    cache_dir: str
    """Cache directory (models, indices, state)."""

    config_path: str | None = None
    """Path of the TOML config file in use, ``None`` when only defaults apply."""


class StatusResult(ToolResult):
    """Result of the ``get_status`` tool (plan §5.11); ``edition`` and ``update_available``
    come from :class:`ToolResult`."""

    index: StatusIndex
    """State of the active index."""

    job: StatusJob | None = None
    """The running or last job, ``None`` when there is none."""

    storage: StatusStorage
    """Storage paths."""

    last_edition_check_at: str | None = None
    """ISO-8601 time of the last remote edition check, ``None`` when never."""

    remote_edition: str | None = None
    """Edition seen on the remote, ``None`` when never checked."""

    unmapped_iods: list[str] = Field(default_factory=list)
    """IOD names missing from the modality mapping (generic until mapped, plan §5.9)."""


# --- update_documentation ----------------------------------------------------------------------


class UpdateChanged(BaseModel):
    """What a build changed (plan §5.11 ``changed``)."""

    downloaded_files: int
    """Source files downloaded."""

    reused_files: int
    """Source files reused from the cache."""

    chunks_embedded: int
    """Chunks newly embedded."""


class UpdateResult(ToolResult):
    """Result of the ``update_documentation`` tool (plan §5.11); ``edition`` comes from
    :class:`ToolResult`."""

    started: bool = False
    """Whether a build job was started by this call."""

    already_running: bool = False
    """Whether a job was already running and this call changed nothing."""

    up_to_date: bool = False
    """Whether the remote edition equals the active one and the index is valid."""

    job: StatusJob | None = None
    """State of the started or running job, ``None`` when no job is involved."""

    previous_edition: str | None = None
    """Edition of the index the build replaces, ``None`` when there was none."""

    changed: UpdateChanged | None = None
    """What the build changed, ``None`` until it finished."""

    error: str | None = None
    """Error of a failed call, else ``None``."""

    retry_after_seconds: int | None = None
    """Seconds to wait before retrying when ``wait=true`` timed out, else ``None``."""
