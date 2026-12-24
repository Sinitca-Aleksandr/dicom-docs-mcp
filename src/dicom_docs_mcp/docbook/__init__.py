"""DocBook support of dicom-docs-mcp: streaming reader, table normalizer and, later, renderer.

:func:`iter_sections` streams a part file into :class:`SectionContent` values and reports
every ``xml:id``; :func:`parse_table` normalizes the HTML-model tables into span-expanded
grids. The modules pass markup they do not know through untouched; only broken XML
(``lxml.etree.XMLSyntaxError``) and I/O errors propagate to the caller.
"""

from __future__ import annotations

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
    "NodeInfo",
    "SectionContent",
    "Table",
    "anchor_kind",
    "element_text",
    "header_texts",
    "is_docbook",
    "is_mathml",
    "is_table_element",
    "iter_sections",
    "local_name",
    "make_parser",
    "namespace",
    "normalize_attribute",
    "normalize_text",
    "open_iterparse",
    "parse_table",
    "read_book_info",
    "row_texts",
]
