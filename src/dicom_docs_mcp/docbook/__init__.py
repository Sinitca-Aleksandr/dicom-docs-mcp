"""DocBook support of dicom-docs-mcp: streaming reader, table normalizer, Markdown renderer.

:func:`iter_sections` streams a part file into :class:`SectionContent` values and reports
every ``xml:id``; :func:`parse_table` normalizes the HTML-model tables into span-expanded
grids; :func:`render_blocks`, :func:`render_table_markdown` and :func:`math_to_text` turn
them into Markdown. References take their text from a :class:`LinkResolver`
(:meth:`LinkResolver.resolve_xref`, :meth:`LinkResolver.resolve_olink`), and a ``link``
element becomes a hyperlink when :meth:`LinkResolver.resolve_link` gives a URL. The reader
and the table normalizer keep markup as it is; the renderer writes the elements it knows as
Markdown and anything else as the text of its content, so unknown markup never raises.
Errors are not swallowed: broken XML (``lxml.etree.XMLSyntaxError``), I/O errors and the
exceptions of a resolver or callback reach the caller.

The extractor builds on them: :func:`collect_anchors` fills an :class:`AnchorRegistry` with
every ``xml:id`` of a part (pass 1); :class:`AnchorLinkResolver` answers references from the
registry; :func:`extract_part` turns a part into the records of the module
:mod:`dicom_docs_mcp.docbook.records` in one streaming pass (pass 2): :class:`PartRecord`,
:class:`AnchorRecord`, :class:`SectionRecord`, :class:`TableRecord`,
:class:`DataElementRecord`, :class:`PlaceholderElementRecord`, :class:`UsageRecord`,
:class:`IncludeRecord`, :class:`IodRecord`, :class:`IodModuleRecord`, :class:`SopClassRecord`,
:class:`UidRecord`, :class:`ContextGroupRecord`, :class:`CodeRecord` and
:class:`WarningRecord`. The rules behind the records are the pure functions of
:mod:`dicom_docs_mcp.docbook.roles`; the extractor is the only place where errors become
warnings.

:data:`BLOCK_ELEMENTS` is the block-level text set of :mod:`.xmlutil`;
:data:`RENDER_INLINE_ELEMENTS` and :data:`RENDER_BLOCK_ELEMENTS` are the dispatch tables of
the renderer.
"""

from __future__ import annotations

from dicom_docs_mcp.docbook.anchors import (
    Anchor,
    AnchorLinkResolver,
    AnchorRegistry,
    canonical_part,
    collect_anchors,
    part_link,
)
from dicom_docs_mcp.docbook.extract import extract_part
from dicom_docs_mcp.docbook.links import (
    KIND_PREFIXES,
    LinkResolver,
    StaticLinkResolver,
    format_olink,
    format_xref,
    parse_xrefstyle,
)
from dicom_docs_mcp.docbook.reader import (
    ANCHOR_KINDS,
    SECTION_ELEMENTS,
    TITLE_ELEMENTS,
    AnchorCallback,
    Block,
    NodeInfo,
    SectionContent,
    anchor_kind,
    iter_sections,
    read_book_info,
)
from dicom_docs_mcp.docbook.records import (
    TABLE_POINTER,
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
from dicom_docs_mcp.docbook.render import (
    RENDER_BLOCK_ELEMENTS,
    RENDER_INLINE_ELEMENTS,
    RenderOptions,
    math_to_text,
    render_block,
    render_blocks,
    render_cell,
    render_inline,
    render_table_markdown,
)
from dicom_docs_mcp.docbook.roles import (
    REGISTRY_NAMES,
    TABLE_ROLES,
    PartHeader,
    TableRole,
    breadcrumb_of,
    cid_of,
    classify_table,
    embed_prose_of,
    first_header_row,
    is_front_matter,
    is_placeholder_tag,
    is_retired_row,
    parse_part_header,
    parse_subtitle,
    registry_name,
    section_role_of,
    table_owner,
    table_pointer,
    tag_column,
    uid_column,
)
from dicom_docs_mcp.docbook.tables import (
    CALS_ELEMENTS,
    CELL_ELEMENTS,
    MAX_COL_SPAN,
    ROW_GROUP_ELEMENTS,
    TABLE_ELEMENTS,
    Cell,
    Table,
    header_texts,
    parse_table,
    row_texts,
)
from dicom_docs_mcp.docbook.xmlutil import (
    BLOCK_ELEMENTS,
    DOCBOOK_NS,
    MATHML_NS,
    PARSER_OPTIONS,
    VERBATIM_ELEMENTS,
    XML_ID_ATTR,
    XML_NS,
    element_text,
    is_docbook,
    is_mathml,
    is_table_element,
    local_name,
    make_parser,
    namespace,
    normalize_attribute,
    normalize_text,
    open_iterparse,
)

__all__ = [
    "ANCHOR_KINDS",
    "BLOCK_ELEMENTS",
    "CALS_ELEMENTS",
    "CELL_ELEMENTS",
    "DOCBOOK_NS",
    "KIND_PREFIXES",
    "MAX_COL_SPAN",
    "MATHML_NS",
    "PARSER_OPTIONS",
    "REGISTRY_NAMES",
    "RENDER_BLOCK_ELEMENTS",
    "RENDER_INLINE_ELEMENTS",
    "ROW_GROUP_ELEMENTS",
    "SECTION_ELEMENTS",
    "TABLE_ELEMENTS",
    "TABLE_POINTER",
    "TABLE_ROLES",
    "TITLE_ELEMENTS",
    "VERBATIM_ELEMENTS",
    "XML_ID_ATTR",
    "XML_NS",
    "Anchor",
    "AnchorCallback",
    "AnchorLinkResolver",
    "AnchorRecord",
    "AnchorRegistry",
    "Block",
    "Cell",
    "CodeRecord",
    "ContextGroupRecord",
    "DataElementRecord",
    "IodModuleRecord",
    "IodRecord",
    "IncludeRecord",
    "LinkResolver",
    "NodeInfo",
    "PartHeader",
    "PartRecord",
    "PlaceholderElementRecord",
    "Record",
    "RenderOptions",
    "SectionContent",
    "SectionRecord",
    "SopClassRecord",
    "StaticLinkResolver",
    "Table",
    "TableRecord",
    "TableRole",
    "UidRecord",
    "UsageRecord",
    "WarningRecord",
    "anchor_kind",
    "breadcrumb_of",
    "canonical_part",
    "cid_of",
    "classify_table",
    "collect_anchors",
    "element_text",
    "embed_prose_of",
    "extract_part",
    "first_header_row",
    "format_olink",
    "format_xref",
    "header_texts",
    "is_docbook",
    "is_front_matter",
    "is_mathml",
    "is_placeholder_tag",
    "is_retired_row",
    "is_table_element",
    "iter_sections",
    "local_name",
    "make_parser",
    "math_to_text",
    "namespace",
    "normalize_attribute",
    "normalize_text",
    "open_iterparse",
    "parse_part_header",
    "parse_subtitle",
    "parse_table",
    "parse_xrefstyle",
    "part_link",
    "read_book_info",
    "registry_name",
    "render_block",
    "render_blocks",
    "render_cell",
    "render_inline",
    "render_table_markdown",
    "row_texts",
    "section_role_of",
    "table_owner",
    "table_pointer",
    "tag_column",
    "uid_column",
]
