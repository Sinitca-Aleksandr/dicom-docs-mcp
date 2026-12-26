"""Shared fixtures of the It11 index tests (plan §5.3).

The corpus builders write invented DocBook XML into ``tmp_path``: a data element registry part
(PS3.06) and an information-object-definitions part (PS3.03) with modules, macros, an Include row,
IOD modules tables and a SOP class table. No DICOM Standard text is copied anywhere; every name
and value below is invented test data.
"""

from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import pytest

from dicom_docs_mcp.config import LoadedConfig, load_config
from dicom_docs_mcp.source.discovery import EditionInfo, RemoteFile
from dicom_docs_mcp.source.downloader import (
    DownloadReport,
    Manifest,
    ManifestEntry,
    save_manifest,
    sha256_of,
)

EDITION: Final = "2026z"
"""Edition code of the synthetic corpus."""

REGISTRY_PART: Final = "PS3.06"
"""The registry part of the synthetic corpus."""

IOD_PART: Final = "PS3.03"
"""The IOD part of the synthetic corpus."""

INDEX_PARTS: Final = ["PS3.03", "PS3.06"]
"""The parts the test configurations index."""


def _isolated_env(tmp_path: Path) -> dict[str, str]:
    """Point every configuration location into ``tmp_path`` so that no real file is found."""
    return {
        "APPDATA": str(tmp_path / "appdata"),
        "XDG_CONFIG_HOME": str(tmp_path / "xdg"),
        "HOME": str(tmp_path / "home"),
        "USERPROFILE": str(tmp_path / "home"),
    }


@pytest.fixture
def make_config():
    """Return a factory of :class:`LoadedConfig` values isolated into ``tmp_path``.

    ``index.parts`` defaults to the two corpus parts; every override is merged on top.
    """

    def _make(tmp_path: Path, overrides: dict[str, Any] | None = None) -> LoadedConfig:
        merged: dict[str, Any] = {"index.parts": INDEX_PARTS}
        merged.update(overrides or {})
        return load_config(env=_isolated_env(tmp_path), cwd=tmp_path, overrides=merged)

    return _make


@dataclass(frozen=True)
class CorpusFile:
    """One file of the synthetic corpus."""

    part: str
    rel_path: str


@dataclass(frozen=True)
class Corpus:
    """A synthetic two-part corpus written into a directory."""

    edition: str
    directory: Path
    files: tuple[CorpusFile, ...]

    def rel_path(self, part: str) -> str:
        """Return the ``rel_path`` of ``part``; raises ``KeyError`` when the part is absent."""
        for item in self.files:
            if item.part == part:
                return item.rel_path
        raise KeyError(part)


def _registry_xml(rows: int) -> str:
    """Return a registry part with ``rows`` invented data element rows, ``(0010,0001)`` up."""
    body = "\n".join(
        f'        <tr valign="top">'
        f'<td align="left" colspan="1" rowspan="1"><para>(0010,{element:04x})</para></td>'
        f'<td align="left"><para>Invented Element {element}</para></td>'
        f'<td align="left"><para>InventedElement{element}</para></td>'
        f'<td align="left"><para>LO</para></td>'
        f'<td align="left"><para>1</para></td>'
        f'<td align="left"/></tr>'
        for element in range(1, rows + 1)
    )
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<book xmlns="http://docbook.org/ns/docbook" label="PS3.06" version="5.0" xml:id="PS3.06">
  <title>PS3.06</title>
  <subtitle>DICOM PS3.06 2026z - Data Dictionary</subtitle>
  <chapter label="6" status="1" xml:id="chapter_6">
    <title>Invented Data Element Registry</title>
    <para xml:id="para_registry_intro">An invented paragraph before the registry table.</para>
    <table frame="box" label="6-1" rules="all" xml:id="table_6-1">
      <caption>Registry of Invented Data Elements</caption>
      <thead>
        <tr><th><para>Tag</para></th><th><para>Name</para></th><th><para>Keyword</para></th><th><para>VR</para></th><th><para>VM</para></th><th><para/></th></tr>
      </thead>
      <tbody>
{body}
      </tbody>
    </table>
    <para xml:id="para_registry_outro">An invented paragraph after the registry table.</para>
  </chapter>
</book>
"""


def _iod_xml(iod_count: int, cid_count: int = 0) -> str:
    """Return an IOD part with one module, two macros (one Include edge), ``iod_count`` IOD
    modules tables, a SOP class table pointing at the first IOD section and ``cid_count``
    invented CID sections (``sect_CID_<n>``) for the context-group chunking tests."""
    modules = """    <section label="C.7.6" status="3" xml:id="sect_C.7.6">
      <title>Invented Image Modules</title>
      <section label="C.7.6.2" status="4" xml:id="sect_C.7.6.2">
        <title>Image Plane Module</title>
        <para xml:id="para_module_intro">An invented introduction to the module.</para>
        <table frame="box" label="C.7-10" rules="all" xml:id="table_C.7-10">
          <caption>Image Plane Module Attributes</caption>
          <thead>
            <tr>
              <th><para>Attribute Name</para></th>
              <th><para>Tag</para></th>
              <th><para>Type</para></th>
              <th><para>Attribute Description</para></th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td><para>Invented Pixel Spacing</para></td>
              <td><para>(0028,0030)</para></td>
              <td><para>1</para></td>
              <td><para>An invented description of the spacing.</para></td>
            </tr>
            <tr>
              <td><para>Invented Rows</para></td>
              <td><para>(0028,0010)</para></td>
              <td><para>1</para></td>
              <td><para>An invented description of the rows.</para></td>
            </tr>
          </tbody>
        </table>
      </section>
      <section label="C.7.6.3" status="4" xml:id="sect_C.7.6.3">
        <title>Person Identification Macro</title>
        <para xml:id="para_macro_intro">An invented introduction to the macro.</para>
        <table frame="box" label="C.7-11" rules="all" xml:id="table_C.7-11">
          <caption>Person Identification Macro Attributes</caption>
          <thead>
            <tr>
              <th><para>Attribute Name</para></th>
              <th><para>Tag</para></th>
              <th><para>Type</para></th>
              <th><para>Attribute Description</para></th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td><para>Invented Patient Name</para></td>
              <td><para>(0010,0010)</para></td>
              <td><para>1</para></td>
              <td><para>An invented description of the name.</para></td>
            </tr>
            <tr>
              <td><para>Invented Patient ID</para></td>
              <td><para>(0010,0020)</para></td>
              <td><para>2</para></td>
              <td><para>An invented description of the id.</para></td>
            </tr>
            <tr>
              <td colspan="3">
                <para>&gt;Include
                  <xref linkend="table_C.7-12" xrefstyle="select: label"/>
                </para>
              </td>
              <td/>
            </tr>
          </tbody>
        </table>
      </section>
      <section label="C.7.6.4" status="4" xml:id="sect_C.7.6.4">
        <title>Basic Text Macro</title>
        <para xml:id="para_basic_intro">An invented introduction to the basic macro.</para>
        <table frame="box" label="C.7-12" rules="all" xml:id="table_C.7-12">
          <caption>Basic Text Macro Attributes</caption>
          <thead>
            <tr>
              <th><para>Attribute Name</para></th>
              <th><para>Tag</para></th>
              <th><para>Type</para></th>
              <th><para>Attribute Description</para></th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td><para>Invented Code Value</para></td>
              <td><para>(0008,0100)</para></td>
              <td><para>1</para></td>
              <td><para>An invented description of the value.</para></td>
            </tr>
          </tbody>
        </table>
      </section>
    </section>"""
    iod_sections = "\n".join(
        f"""    <section label="A.{index}" status="2" xml:id="sect_A.{index}">
      <title>Invented IOD {index}</title>
      <section label="A.{index}.3" status="3" xml:id="sect_A.{index}.3">
        <title>Invented IOD {index} IOD Modules</title>
        <para xml:id="para_A.{index}.3">
          An invented introduction that cites the modules table.
        </para>
        <table frame="box" label="A.{index}-1" rules="all" xml:id="table_A.{index}-1">
          <caption>Invented IOD {index} IOD Modules</caption>
          <thead>
            <tr>
              <th><para>IE</para></th>
              <th><para>Module</para></th>
              <th><para>Reference</para></th>
              <th><para>Usage</para></th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td><para>Invented Patient</para></td>
              <td><para>Image Plane Module</para></td>
              <td>
                <para>
                  <xref linkend="sect_C.7.6.2" xrefstyle="select: labelnumber"/>
                </para>
              </td>
              <td><para>M</para></td>
            </tr>
            <tr>
              <td><para>Invented Missing</para></td>
              <td><para>Invented Missing Module</para></td>
              <td><para><xref linkend="sect_C.7.6.2"/></para></td>
              <td><para>U</para></td>
            </tr>
          </tbody>
        </table>
      </section>
    </section>"""
        for index in range(1, iod_count + 1)
    )
    sop = """    <section label="B.5" status="2" xml:id="sect_B.5">
      <title>Invented Service Classes</title>
      <para xml:id="para_sop_intro">
        An invented introduction that cites the SOP classes table.
      </para>
      <table frame="box" label="B.5-1" rules="all" xml:id="table_B.5-1">
        <caption>Standard SOP Classes</caption>
        <thead>
          <tr>
            <th><para>SOP Class Name</para></th>
            <th><para>SOP Class UID</para></th>
            <th><para>IOD Specification (defined in )</para></th>
            <th><para>Specialization</para></th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td><para>Invented Verification SOP Class</para></td>
            <td><para>1.2.840.10008.1.1</para></td>
            <td>
              <para>
                <olink targetdoc="PS3.3" targetptr="sect_A.1" xrefstyle="select: labelnumber"/>
              </para>
            </td>
            <td><para>1</para></td>
          </tr>
          <tr>
            <td><para>Invented CT Image Storage</para></td>
            <td><para>1.2.840.10008.5.1.4.1.1.1</para></td>
            <td>
              <para>
                <olink targetdoc="PS3.3" targetptr="sect_A.1" xrefstyle="select: labelnumber"/>
              </para>
            </td>
            <td><para>1</para></td>
          </tr>
          <tr>
            <td><para>Invented Ultrasound Image Storage</para></td>
            <td><para>1.2.840.10008.5.1.4.1.1.2</para></td>
            <td><para/></td>
            <td><para>1</para></td>
          </tr>
        </tbody>
      </table>
    </section>"""
    cid_sections = "\n".join(
        f"""    <section label="D.{index}" status="3" xml:id="sect_CID_{index}">
      <title>Invented Coding Scheme {index}</title>
      <para xml:id="para_CID_{index}">CID {index} prose marker CIDPROSE{index}.</para>
    </section>"""
        for index in range(1, cid_count + 1)
    )
    cid_chapter = (
        f"""  <chapter label="D" status="1" xml:id="chapter_D">
    <title>Invented Coding Systems</title>
{cid_sections}
  </chapter>
"""
        if cid_count
        else ""
    )
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<book xmlns="http://docbook.org/ns/docbook" label="PS3.03" version="5.0" xml:id="PS3.03">
  <title>PS3.03</title>
  <subtitle>DICOM PS3.03 2026z - Information Object Definitions</subtitle>
  <chapter label="C" status="1" xml:id="chapter_C">
    <title>Invented Modules and Macros</title>
{modules}
  </chapter>
  <chapter label="A" status="1" xml:id="chapter_A">
    <title>Invented Composite IODs</title>
{iod_sections}
  </chapter>
  <chapter label="B" status="1" xml:id="chapter_B">
    <title>Invented Service Classes</title>
{sop}
  </chapter>
{cid_chapter}</book>
"""


@pytest.fixture
def build_corpus():
    """Return a factory writing the synthetic corpus into ``directory``."""

    def _build(
        directory: Path, *, registry_rows: int = 200, iod_count: int = 3, cid_count: int = 0
    ) -> Corpus:
        directory.mkdir(parents=True, exist_ok=True)
        registry = directory / "part06" / "part06.xml"
        registry.parent.mkdir(parents=True, exist_ok=True)
        registry.write_text(_registry_xml(registry_rows), encoding="utf-8")
        iods = directory / "part03" / "part03.xml"
        iods.parent.mkdir(parents=True, exist_ok=True)
        iods.write_text(_iod_xml(iod_count, cid_count), encoding="utf-8")
        return Corpus(
            EDITION,
            directory,
            (
                CorpusFile(REGISTRY_PART, "part06/part06.xml"),
                CorpusFile(IOD_PART, "part03/part03.xml"),
            ),
        )

    return _build


@pytest.fixture
def source_hooks():
    """Return a factory of offline ``(counters, discover, download)`` hooks serving a corpus.

    ``fail_download`` makes the download hook raise instead of copying the corpus, so a test can
    inject a failure at the download stage. ``with_manifest`` makes the download hook write a
    ``manifest.json`` with the SHA-256 and size of every copied file, so the pipeline's
    ``_sync_parts`` UPDATE path runs in a test.
    """

    def _make(
        corpus: Corpus,
        config: LoadedConfig,
        *,
        fail_download: bool = False,
        with_manifest: bool = False,
    ) -> tuple[dict[str, int], Any, Any]:
        counters = {"discover": 0, "download": 0}

        def discover_hook() -> EditionInfo:
            counters["discover"] += 1
            files = tuple(
                RemoteFile(
                    name=Path(item.rel_path).stem,
                    part=item.part,
                    url=f"https://source.invalid/{item.rel_path}",
                    rel_path=item.rel_path,
                )
                for item in corpus.files
            )
            return EditionInfo(
                edition=corpus.edition,
                base_url=config.settings.source.base_url,
                files=files,
                release_notes_file=f"releasenotes_{corpus.edition}.xml",
                source="catalog",
            )

        def download_hook(
            info: EditionInfo, xml_dir: Path, force: bool, progress: Any
        ) -> DownloadReport:
            counters["download"] += 1
            if fail_download:
                raise RuntimeError("the source is unreachable")
            edition_dir = Path(xml_dir) / info.edition
            entries: list[ManifestEntry] = []
            for item in corpus.files:
                dest = edition_dir / item.rel_path
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(corpus.directory / item.rel_path, dest)
                entries.append(
                    ManifestEntry(
                        name=Path(item.rel_path).stem,
                        part=item.part,
                        rel_path=item.rel_path,
                        bytes=dest.stat().st_size,
                        sha256=sha256_of(dest),
                    )
                )
            if with_manifest:
                save_manifest(
                    edition_dir,
                    Manifest(
                        edition=info.edition,
                        base_url=info.base_url,
                        fetched_at="2026-01-01T00:00:00+00:00",
                        files=tuple(sorted(entries, key=lambda entry: entry.rel_path)),
                    ),
                )
            report = DownloadReport(
                downloaded=[Path(item.rel_path).stem for item in corpus.files],
                bytes_downloaded=len(corpus.files),
            )
            if progress is not None:
                for index in range(len(corpus.files)):
                    progress(index + 1, len(corpus.files), Path(corpus.files[index].rel_path).stem)
            return report

        return counters, discover_hook, download_hook

    return _make
