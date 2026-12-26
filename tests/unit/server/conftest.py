"""Shared fixtures of the It14 server tests (plan §5.11, §5.12).

The corpus is built directly with :class:`~dicom_docs_mcp.index.writer.IndexWriter` over invented
records (no DocBook parsing, no DICOM Standard text, no network): one part with a registry, a
module, a macro, two mapped IODs, a context group, UIDs, a SOP class, a table and a few chunks
embedded with the fake provider. Every name and value is invented test data.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Iterator
from pathlib import Path
from typing import Final

import pytest
from fastmcp import Client, FastMCP
from fastmcp.client.transports import FastMCPTransport

from dicom_docs_mcp.config import LoadedConfig, load_config
from dicom_docs_mcp.docbook.records import (
    AnchorRecord,
    CodeRecord,
    ContextGroupRecord,
    DataElementRecord,
    IodModuleRecord,
    IodRecord,
    PartRecord,
    SectionRecord,
    SopClassRecord,
    TableRecord,
    UidRecord,
    UsageRecord,
)
from dicom_docs_mcp.embedding.fake import FakeEmbedding
from dicom_docs_mcp.index.chunker import ChunkKind, ChunkRecord
from dicom_docs_mcp.index.manager import IndexManager
from dicom_docs_mcp.index.scopes import compute_scopes
from dicom_docs_mcp.index.writer import IndexWriter
from dicom_docs_mcp.server.app import create_app
from dicom_docs_mcp.server.context import ServerContext

PART: Final = "PS3.03"
"""The main part of the server test corpus."""

SECOND_PART: Final = "PS3.05"
"""A second part of the corpus: one usage of the shared tag lives there, so the ``part``
filter of §5.11 has an observable effect (plan It14)."""

EDITION: Final = "2026z"
"""Edition code of the corpus."""

DIM: Final = 8
"""Vector dimension of the corpus."""

KEY: Final = "2026z-aaaaaaaa"
"""Index key the pointer names; the index is built at ``index_dir / KEY``."""

FINGERPRINT: Final = FakeEmbedding(dim=DIM, seed=1).fingerprint()
"""Embedding fingerprint of the corpus provider, written into ``meta`` and ``READY``.

The It15 fingerprint guard compares it with ``provider.fingerprint()`` on every server search, so
the corpus must carry the fingerprint of the very provider the tests query with — a mismatch would
degrade every search to FTS-only.
"""

TAG_INT: Final = 0x00100010
"""The invented data element tag ``(0010,0010)`` used across the corpus."""

PAGE_TEXT: Final = "".join(chr(65 + i % 26) for i in range(500))
"""Position-varying prose of the ``sect_page`` section: every page differs from the first."""


def _isolated_env(base: Path) -> dict[str, str]:
    """Return an environment that finds no real configuration file outside ``base``."""
    return {
        "APPDATA": str(base / "appdata"),
        "XDG_CONFIG_HOME": str(base / "xdg"),
        "HOME": str(base / "home"),
        "USERPROFILE": str(base / "home"),
    }


def _make_config(tmp_path: Path) -> LoadedConfig:
    """Return a configuration isolated into ``tmp_path`` indexing only :data:`PART`."""
    return load_config(
        env=_isolated_env(tmp_path),
        cwd=tmp_path,
        overrides={"index.parts": [PART], "source.html_base_url": "https://example.invalid"},
    )


def _section(
    writer: IndexWriter,
    section_id: str,
    *,
    parent: str = "",
    role: str = "",
    text_md: str = "x",
) -> None:
    """Insert one invented section of the corpus."""
    writer.insert_section(
        SectionRecord(
            part=PART,
            section_id=section_id,
            kind="section",
            label=section_id,
            title=f"Title {section_id}",
            breadcrumb=f"PS3.3 › {section_id}",
            parent_id=parent,
            depth=0,
            ord=0,
            text_md=text_md,
            embed_prose=True,
            role=role,
        )
    )


def _build_corpus(directory: Path) -> None:
    """Build the synthetic corpus into ``directory`` and write its READY file."""
    provider = FakeEmbedding(dim=DIM, seed=1)
    writer = IndexWriter.open(
        directory,
        dim=DIM,
        provider="fake",
        model="fake-8",
        fingerprint=FINGERPRINT,
        edition=EDITION,
    )
    writer.insert_part(
        PartRecord(part=PART, edition=EDITION, title="Content Mapping Resource", xml_id="book3")
    )
    writer.insert_part(
        PartRecord(
            part=SECOND_PART, edition=EDITION, title="Invented Second Part", xml_id="book_second"
        )
    )
    _section(writer, "sect_root")
    _section(writer, "sect_registry", parent="sect_root")
    _section(writer, "sect_module", parent="sect_root", role="module")
    _section(writer, "sect_macro", parent="sect_root", role="macro")
    _section(writer, "sect_ct", parent="sect_root", role="iod")
    _section(writer, "sect_mr", parent="sect_root", role="iod")
    _section(writer, "sect_cid", parent="sect_root", role="context_group")
    _section(writer, "sect_uid", parent="sect_root")
    _section(writer, "sect_sop", parent="sect_root")
    _section(writer, "sect_attr", parent="sect_root")
    _section(writer, "sect_page", parent="sect_root", text_md=PAGE_TEXT)
    writer.insert_data_element(
        DataElementRecord(
            tag_int=TAG_INT,
            group_n=0x0010,
            element_n=0x0010,
            tag_str="(0010,0010)",
            name="Patient's Name",
            keyword="PatientName",
            vr="PN",
            vm="1",
            registry=PART,
            retired=False,
            part=PART,
            section_id="sect_registry",
            anchor_id="a_tag",
        )
    )
    writer.insert_usage(
        UsageRecord(
            part=PART,
            section_id="sect_module",
            anchor_id="a_use1",
            table_id="table_module",
            row_ord=0,
            owner_kind="module",
            owner_name="Image Pixel Module",
            tag_int=TAG_INT,
            name="Patient's Name",
            type_code="1",
            description_md="An invented description of the name in the module.",
        )
    )
    writer.insert_usage(
        UsageRecord(
            part=PART,
            section_id="sect_macro",
            anchor_id="a_use2",
            table_id="table_macro",
            row_ord=0,
            owner_kind="macro",
            owner_name="Person Identification Macro",
            tag_int=TAG_INT,
            name="Patient's Name",
            type_code="1",
            description_md="An invented description of the name in the macro.",
        )
    )
    writer.insert_usage(
        UsageRecord(
            part=SECOND_PART,
            section_id="sect_registry",
            anchor_id="a_use3",
            table_id="table_second",
            row_ord=0,
            owner_kind="module",
            owner_name="Second Pixel Module",
            tag_int=TAG_INT,
            name="Patient's Name",
            type_code="1",
            description_md="An invented description of the name in the second part.",
        )
    )
    ct = writer.insert_iod(IodRecord(part=PART, name="CT Image", title="CT", section_id="sect_ct"))
    writer.insert_iod(IodRecord(part=PART, name="MR Image", title="MR", section_id="sect_mr"))
    img = writer.insert_module(PART, "sect_module", "Image Pixel Module")
    writer.insert_macro(PART, "sect_macro", "Person Identification Macro")
    writer.insert_iod_module(
        ct,
        img,
        IodModuleRecord(
            part=PART,
            iod_name="CT Image",
            ie="N",
            module_name="Image Pixel Module",
            usage="M",
            reference_id="",
            reference_targetdoc="",
        ),
    )
    writer.insert_uid(
        UidRecord(
            part=PART,
            section_id="sect_uid",
            table_id="table_uid",
            anchor_id="a_uid",
            uid="1.2.840.10008.1.1",
            name="Invented Verification",
            uid_type="SOP Class UID",
        )
    )
    writer.insert_sop_class(
        SopClassRecord(
            part=PART,
            section_id="sect_sop",
            uid="1.2.840.10008.1.1",
            name="Invented Verification SOP Class",
            iod_section_id="sect_ct",
        ),
        iod_id=ct,
    )
    writer.insert_context_group(
        ContextGroupRecord(
            part=PART,
            cid="CID 7",
            title="Invented Laterality",
            uid="1.2.840.10008.2.16.4",
            keyword="Laterality",
            section_id="sect_cid",
            description_md="Laterality codes.",
        )
    )
    writer.insert_code(
        CodeRecord(
            part=PART, cid="CID 7", code_value="L", scheme="DCM", meaning="Left", retired=False
        )
    )
    writer.insert_anchors(
        [
            AnchorRecord(
                part=PART,
                xml_id="a_page",
                kind="para",
                label="",
                title="",
                section_id="sect_page",
            )
        ]
    )
    writer.insert_table(
        TableRecord(
            part=PART,
            table_id="table_page",
            section_id="sect_page",
            label="C.7-1",
            caption="An invented table",
            role="",
            header=("A", "B"),
            rows=(("1", "2"),),
            markdown="| A | B |\n| --- | --- |\n| 1 | 2 |",
        )
    )
    specs: tuple[tuple[str, ChunkKind, str, tuple[int, ...]], ...] = (
        (
            "sect_registry",
            ChunkKind.NARRATIVE,
            "registry prose about the patient name (0010,0010)",
            (TAG_INT,),
        ),
        ("sect_ct", ChunkKind.NARRATIVE, "CT image pixel data description", ()),
        ("sect_module", ChunkKind.NARRATIVE, "module attributes prose about pixel spacing", ()),
        (
            "sect_attr",
            ChunkKind.ATTRIBUTE_ROW,
            "attribute row: the pixel spacing of the image in millimetres",
            (),
        ),
        ("sect_page", ChunkKind.NARRATIVE, "P" * 600, ()),
    )
    chunks = [
        ChunkRecord(
            part=PART,
            section_id=section_id,
            anchor_id=f"anchor_{section_id}_{ord_}",
            kind=kind,
            ord=ord_,
            context_hdr="PS3.3",
            text=text,
            embed_text=text,
            token_count=max(1, len(text) // 3),
            content_hash=f"h{ord_}",
            is_generic=False,
            tags=tags,
        )
        for ord_, (section_id, kind, text, tags) in enumerate(specs)
    ]
    writer.insert_chunks(chunks, provider.embed([chunk.text for chunk in chunks]))
    compute_scopes(writer)
    writer.build_fts()
    writer.write_ready(FINGERPRINT)
    writer.close()


def _write_pointer(config: LoadedConfig) -> None:
    """Write ``CURRENT.json`` naming :data:`KEY` so the manager finds the built index."""
    config.index_dir.mkdir(parents=True, exist_ok=True)
    (config.index_dir / "CURRENT.json").write_text(
        json.dumps({"key": KEY, "schema_version": 1}), encoding="utf-8"
    )


@pytest.fixture
def page_text() -> str:
    """Return the position-varying prose of the corpus ``sect_page`` section."""
    return PAGE_TEXT


@pytest.fixture
def ctx(tmp_path: Path) -> Iterator[ServerContext]:
    """Yield a :class:`ServerContext` over a fake-provider index built in ``tmp_path``."""
    config = _make_config(tmp_path)
    _build_corpus(config.index_dir / KEY)
    _write_pointer(config)
    manager = IndexManager(config, lambda: FakeEmbedding(dim=DIM, seed=1))
    try:
        yield ServerContext(config, manager)
    finally:
        manager.close()


@pytest.fixture
def empty_ctx(tmp_path: Path) -> Iterator[ServerContext]:
    """Yield a :class:`ServerContext` with no index built (the not-ready case)."""
    config = _make_config(tmp_path)
    manager = IndexManager(config, lambda: FakeEmbedding(dim=DIM))
    try:
        yield ServerContext(config, manager)
    finally:
        manager.close()


@pytest.fixture
def app(ctx: ServerContext) -> FastMCP:
    """Return the FastMCP app built over ``ctx``."""
    return create_app(ctx)


@pytest.fixture
async def client(app: FastMCP) -> AsyncIterator[Client[FastMCPTransport]]:
    """Yield an in-memory :class:`Client` connected to ``app``."""
    async with Client(app) as connected:
        yield connected
