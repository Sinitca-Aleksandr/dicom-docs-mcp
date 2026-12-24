"""DocBook support of dicom-docs-mcp: streaming reader, table normalizer and Markdown renderer.

:func:`iter_sections` streams a part file into :class:`SectionContent` values and reports
every ``xml:id``; :func:`parse_table` normalizes the HTML-model tables into span-expanded
grids; :func:`render_blocks`, :func:`render_table_markdown` and :func:`math_to_text` turn
them into Markdown, with references formatted through a :class:`LinkResolver`. The modules
pass markup they do not know through untouched; only broken XML
(``lxml.etree.XMLSyntaxError``) and I/O errors propagate to the caller.

:data:`BLOCK_ELEMENTS` is the block-level text set of :mod:`.xmlutil`; the dispatch tables of
the renderer are ``render.INLINE_ELEMENTS`` and ``render.BLOCK_ELEMENTS``.
"""

from __future__ import annotations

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
from dicom_docs_mcp.docbook.render import (
    RenderOptions,
    math_to_text,
    render_block,
    render_blocks,
    render_cell,
    render_inline,
    render_table_markdown,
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
    "ROW_GROUP_ELEMENTS",
    "SECTION_ELEMENTS",
    "TABLE_ELEMENTS",
    "TITLE_ELEMENTS",
    "VERBATIM_ELEMENTS",
    "XML_ID_ATTR",
    "XML_NS",
    "AnchorCallback",
    "Block",
    "Cell",
    "LinkResolver",
    "NodeInfo",
    "RenderOptions",
    "SectionContent",
    "StaticLinkResolver",
    "Table",
    "anchor_kind",
    "element_text",
    "format_olink",
    "format_xref",
    "header_texts",
    "is_docbook",
    "is_mathml",
    "is_table_element",
    "iter_sections",
    "local_name",
    "make_parser",
    "math_to_text",
    "namespace",
    "normalize_attribute",
    "normalize_text",
    "open_iterparse",
    "parse_table",
    "parse_xrefstyle",
    "read_book_info",
    "render_block",
    "render_blocks",
    "render_cell",
    "render_inline",
    "render_table_markdown",
    "row_texts",
]
