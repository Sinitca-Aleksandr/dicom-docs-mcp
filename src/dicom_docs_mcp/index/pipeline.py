"""The resumable build pipeline of plan §5.3 (iteration It11).

:class:`BuildPipeline` runs the stages ``discover → download → extract → chunk → embed →
finalize`` over one source edition into a staging directory ``<index_dir>/<key>.staging`` and
swaps it in atomically when it is valid. Every stage records its completed units in the staging
``meta`` table (keys ``stage_download``, ``stage_extract``, ``stage_chunk`` holding JSON lists), so
a re-run continues after the last committed unit: completed files, parts and batches are skipped
and the embedding stage additionally skips chunks whose ``content_hash`` is already in the
``chunks`` table. Chunk records are persisted to ``<staging>/chunks/<part>.json`` between the
chunk and the embed stage, because the store commits ``chunks`` rows and vector rows together
(plan §5.5): a crash between the two would misalign every later ``chunk_id``. The finalize stage
deletes those intermediates, so the swapped index holds only ``index.db``, ``vectors.f32`` and
``READY`` (§5.2); a re-run after that point is safe because the embed stage only embeds chunks
the store does not hold yet, and finalize starts once every batch is committed.

The stages that touch the network or the corpus are injectable (:data:`DiscoverFn`,
:data:`DownloadFn`, :data:`ExtractFn`, :data:`ValidateFn`, :data:`ScopeFn`) so the tests run
offline over a synthetic corpus; the defaults use :mod:`dicom_docs_mcp.source.discovery`,
:mod:`dicom_docs_mcp.source.downloader`, :func:`dicom_docs_mcp.docbook.extract.extract_part`,
:func:`dicom_docs_mcp.index.validate.validate_index` and — when It12 ships it —
``dicom_docs_mcp.index.scopes.compute_scopes``.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import sqlite3
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from importlib import import_module
from pathlib import Path
from types import ModuleType
from typing import Final, TypeVar

import httpx

from dicom_docs_mcp.config import LoadedConfig
from dicom_docs_mcp.constants import EXTRACTOR_VERSION, PARTS, SCHEMA_VERSION
from dicom_docs_mcp.docbook.extract import extract_part
from dicom_docs_mcp.docbook.records import (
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
from dicom_docs_mcp.embedding.base import EmbeddingProvider
from dicom_docs_mcp.index.chunker import ChunkKind, ChunkPolicy, ChunkRecord, build_chunks
from dicom_docs_mcp.index.jobs import ProgressFn
from dicom_docs_mcp.index.reader import IndexReader
from dicom_docs_mcp.index.schema import DB_FILE_NAME
from dicom_docs_mcp.index.validate import validate_index
from dicom_docs_mcp.index.writer import IndexWriter
from dicom_docs_mcp.source.discovery import EditionInfo, discover
from dicom_docs_mcp.source.downloader import DownloadReport, download_edition, load_manifest

__all__ = [
    "EMBED_BATCH_SIZE",
    "WITHDRAWN_PARTS",
    "BuildError",
    "BuildFailure",
    "BuildPipeline",
    "BuildResult",
    "IndexSpec",
    "iod_modalities_path",
    "modality_mapping_hash",
]

logger: Final = logging.getLogger("dicom_docs_mcp.index.pipeline")

_T = TypeVar("_T")
"""Type variable of :meth:`BuildPipeline._guarded`."""

EMBED_BATCH_SIZE: Final = 128
"""Chunks embedded in one provider call and committed in one store transaction (plan §5.3)."""

WITHDRAWN_PARTS: Final = frozenset({"PS3.11", "PS3.12", "PS3.19"})
"""The withdrawn parts, indexed only when ``index.include_withdrawn_parts`` is set (§5.10)."""

_STAGING_SUFFIX: Final = ".staging"
"""Suffix of the staging directory name; retention never touches such a directory."""

_CHUNKS_DIR_NAME: Final = "chunks"
"""Name of the directory below staging that holds the per-part chunk JSON files."""

_FALLBACK_MAX_TOKENS: Final = 512
"""Chunk budget when ``index.chunk_max_tokens`` is 0 and the model window is unknown (§5.7)."""

_NO_MODALITY_FILE: Final = "dicom-docs-mcp: resources/iod_modalities.yaml absent"
"""Sentinel hashed into the index key until It12 ships the IOD → modality mapping."""

_STAGE_DOWNLOAD: Final = "stage_download"
"""``meta`` key holding the JSON list of downloaded ``rel_path`` values."""

_STAGE_EXTRACT: Final = "stage_extract"
"""``meta`` key holding the JSON list of extracted part ids."""

_STAGE_CHUNK: Final = "stage_chunk"
"""``meta`` key holding the JSON list of chunked part ids."""

_SWAP_ATTEMPTS: Final = 8
"""Attempts of one directory rename of the swap; a transient Windows lock (an antivirus or the
indexer scanning a file the build just rewrote) must not fail a finished build."""

_SWAP_DELAY_SECONDS: Final = 0.25
"""Delay between two rename attempts of the swap."""


class BuildError(RuntimeError):
    """Raised when a build stage fails; ``str()`` names the stage, the unit and the cause."""

    stage: str
    """Stage that failed: ``discover``, ``download``, ``extract``, ``chunk``, ``embed`` or
    ``finalize``."""

    unit: str
    """Unit of the stage that failed: a file, a part id, a batch or the index key."""

    message: str
    """What went wrong, without the stage prefix."""

    def __init__(self, stage: str, unit: str, message: str) -> None:
        """Store the stage, the unit and the cause; ``str()`` joins them."""
        super().__init__(f"{stage} stage failed on {unit!r}: {message}")
        self.stage = stage
        self.unit = unit
        self.message = message


@dataclass(frozen=True, slots=True)
class BuildFailure:
    """One unit of one stage that failed; the pipeline raises on the first one (It11)."""

    stage: str
    unit: str
    error: str


@dataclass(frozen=True, slots=True)
class IndexSpec:
    """The identity of one index build: edition plus the validity hash of plan §5.3.

    ``key = "<edition>-<hash8>"``; the hash covers the extractor and schema versions, the
    embedding fingerprint, the chunking, the parts, ``embed_codes``,
    ``include_withdrawn_parts``, ``source.base_url`` and the modality mapping hash. Any change of
    those produces a new key, so an old index is never mistaken for a new one.
    """

    edition: str
    """Source edition code such as ``2026e``."""

    extractor_version: str
    """Version of the docbook extractor that built the index."""

    schema_version: int
    """Schema version of the index store."""

    embedding_fingerprint: str
    """Fingerprint of the embedding provider configuration."""

    chunk_max_tokens: int
    """Configured chunk budget; ``0`` means 0.85 × the model window (§5.7)."""

    chunk_overlap_pct: int
    """Configured overlap between consecutive prose chunks, in percent."""

    parts: tuple[str, ...]
    """Canonical part ids the index covers, in catalog order."""

    embed_codes: bool
    """Whether the single codes of PS3.16 are embedded."""

    include_withdrawn_parts: bool
    """Whether the withdrawn parts are indexed."""

    source_base_url: str
    """Source base URL the edition was discovered from."""

    modality_mapping_hash: str
    """Hash of ``resources/iod_modalities.yaml`` or of the absent-file sentinel (It12, It16)."""

    @property
    def config_payload(self) -> dict[str, object]:
        """Return the dict the validity hash covers; ``parts`` is sorted so the order never
        matters."""
        return {
            "extractor_version": self.extractor_version,
            "schema_version": self.schema_version,
            "embedding_fingerprint": self.embedding_fingerprint,
            "chunk_max_tokens": self.chunk_max_tokens,
            "chunk_overlap_pct": self.chunk_overlap_pct,
            "parts": sorted(self.parts),
            "embed_codes": self.embed_codes,
            "include_withdrawn_parts": self.include_withdrawn_parts,
            "source_base_url": self.source_base_url,
            "modality_mapping_hash": self.modality_mapping_hash,
        }

    @property
    def config_hash(self) -> str:
        """Return the sha256 hex digest of the canonical JSON of :attr:`config_payload`."""
        payload = json.dumps(
            self.config_payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    @property
    def key(self) -> str:
        """Return the index key ``"<edition>-<hash8>"`` (plan §5.3)."""
        return f"{self.edition}-{self.config_hash[:8]}"

    @classmethod
    def from_config(
        cls,
        config: LoadedConfig,
        *,
        edition: str,
        embedding_fingerprint: str,
        mapping_hash: str | None = None,
    ) -> IndexSpec:
        """Return the spec of ``config`` for ``edition``; empty ``index.parts`` means every
        published part, minus the withdrawn ones when they are excluded."""
        index = config.settings.index
        parts = tuple(index.parts)
        if not parts:
            parts = tuple(
                part.id
                for part in PARTS
                if index.include_withdrawn_parts or part.id not in WITHDRAWN_PARTS
            )
        return cls(
            edition=edition,
            extractor_version=EXTRACTOR_VERSION,
            schema_version=SCHEMA_VERSION,
            embedding_fingerprint=embedding_fingerprint,
            chunk_max_tokens=index.chunk_max_tokens,
            chunk_overlap_pct=index.chunk_overlap_pct,
            parts=parts,
            embed_codes=index.embed_codes,
            include_withdrawn_parts=index.include_withdrawn_parts,
            source_base_url=config.settings.source.base_url,
            modality_mapping_hash=(
                modality_mapping_hash() if mapping_hash is None else mapping_hash
            ),
        )


def iod_modalities_path() -> Path:
    """Return the path of the IOD → modality mapping shipped inside the package (It12, It16)."""
    return Path(__file__).resolve().parent.parent / "resources" / "iod_modalities.yaml"


def modality_mapping_hash() -> str:
    """Return the sha256 of the modality mapping file, or of the absent-file sentinel.

    The sentinel keeps the index key stable (and distinct from a mapped index) until It12 ships
    ``resources/iod_modalities.yaml``; It16 then completes the mapping and the hash change
    triggers the ``config_changed`` rebuild of plan §5.3.
    """
    path = iod_modalities_path()
    data = path.read_bytes() if path.is_file() else _NO_MODALITY_FILE.encode("utf-8")
    return hashlib.sha256(data).hexdigest()


@dataclass
class BuildResult:
    """The outcome of one :meth:`BuildPipeline.run`; ``failures`` stays empty in It11 because
    every stage failure raises :class:`BuildError`."""

    key: str
    """Index key the build produced; the directory ``<index_dir>/<key>`` holds the index."""

    edition: str
    """Source edition the build used."""

    downloaded: int
    """Files the download stage fetched in this run."""

    reused: int
    """Files the download stage reused (manifest hash, 304 or a completed stage)."""

    extracted: int
    """Parts the extract stage processed in this run."""

    chunked: int
    """Parts the chunk stage processed in this run."""

    embedded: int
    """Chunks the embed stage embedded in this run."""

    chunks: int
    """Total chunks of the finished index."""

    duration_seconds: float
    """Wall time of the whole run."""

    failures: list[BuildFailure] = field(default_factory=list)
    """Units that failed; empty in It11 (the first failure raises)."""


DiscoverFn = Callable[[], EditionInfo]
"""Returns the :class:`EditionInfo` of the source; the default discovers it over HTTP."""

DownloadFn = Callable[[EditionInfo, Path, bool, ProgressFn | None], DownloadReport]
"""Downloads an edition into ``<xml_dir>/<edition>``; the default uses
:func:`dicom_docs_mcp.source.downloader.download_edition`."""

ExtractFn = Callable[[str, Path], list[Record]]
"""Extracts one part from ``<edition_dir>``; the default uses
:func:`dicom_docs_mcp.docbook.extract.extract_part`."""

ValidateFn = Callable[[Path], list[str]]
"""Returns the validity problems of an index directory; the default opens it and runs
:func:`dicom_docs_mcp.index.validate.validate_index`."""

ScopeFn = Callable[[IndexWriter], None]
"""Computes the modality scopes of a built index (It12); the default is a no-op until
``dicom_docs_mcp.index.scopes`` ships."""

BeforeSwapFn = Callable[[str], None]
"""Releases the directory an index key is about to replace; the default is a no-op. It raises
:class:`BuildError` when the replacement is not safe (a live lease still holds the index)."""


def _import_scopes() -> ModuleType | None:
    """Return the It12 ``dicom_docs_mcp.index.scopes`` module, or ``None`` when it is not
    shipped yet; the finalize stage then skips the scope computation."""
    try:
        return import_module("dicom_docs_mcp.index.scopes")
    except ModuleNotFoundError:
        return None


def _meta_list(aux: sqlite3.Connection, key: str) -> set[str]:
    """Return the JSON list stored under ``meta.key`` as a set; ``set()`` when absent or corrupt."""
    row = aux.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
    if row is None or row[0] is None:
        return set()
    try:
        data: object = json.loads(str(row[0]))
    except ValueError:
        return set()
    if not isinstance(data, list):
        return set()
    return {str(item) for item in data}


def _commit_units(aux: sqlite3.Connection, key: str, units: list[str]) -> None:
    """Merge ``units`` into the JSON list at ``meta.key`` and commit (one stage unit done)."""
    done = _meta_list(aux, key) | set(units)
    with aux:
        aux.execute(
            "INSERT INTO meta(key, value) VALUES(?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (key, json.dumps(sorted(done))),
        )


def _chunk_to_json(chunk: ChunkRecord) -> dict[str, object]:
    """Return the JSON-ready form of one chunk record."""
    return {
        "part": chunk.part,
        "section_id": chunk.section_id,
        "anchor_id": chunk.anchor_id,
        "kind": chunk.kind.value,
        "ord": chunk.ord,
        "context_hdr": chunk.context_hdr,
        "text": chunk.text,
        "embed_text": chunk.embed_text,
        "token_count": chunk.token_count,
        "content_hash": chunk.content_hash,
        "is_generic": chunk.is_generic,
        "tags": list(chunk.tags),
    }


def _chunks_from_json(path: Path) -> list[ChunkRecord]:
    """Return the chunk records stored at ``path``; a corrupt file raises ``ValueError``."""
    data: object = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"{path} must hold a JSON list of chunks")
    chunks: list[ChunkRecord] = []
    for item in data:
        if not isinstance(item, dict):
            raise ValueError(f"{path} holds an entry that is not a JSON object")
        chunks.append(
            ChunkRecord(
                part=str(item["part"]),
                section_id=str(item["section_id"]),
                anchor_id=str(item["anchor_id"]),
                kind=ChunkKind(str(item["kind"])),
                ord=int(item["ord"]),
                context_hdr=str(item["context_hdr"]),
                text=str(item["text"]),
                embed_text=str(item["embed_text"]),
                token_count=int(item["token_count"]),
                content_hash=str(item["content_hash"]),
                is_generic=bool(item["is_generic"]),
                tags=tuple(int(tag) for tag in item["tags"]),
            )
        )
    return chunks


class _Progress:
    """Monotonic ``(done, total, message)`` emitter shared by all stages of one run."""

    __slots__ = ("_done", "_emit", "_total")

    _emit: ProgressFn
    _done: int
    _total: int

    def __init__(self, emit: ProgressFn | None) -> None:
        """Wrap ``emit`` (a no-op when ``None``) and start at ``done = 0``, ``total = 0``."""
        self._emit = emit if emit is not None else lambda done, total, message: None
        self._done = 0
        self._total = 0

    def add_units(self, count: int) -> None:
        """Grow the total by ``count`` units (the embed stage adds its batches when known)."""
        self._total += count

    def sync(self, done: int) -> None:
        """Move ``done`` forward to ``done`` without going back (a sub-progress reached it)."""
        self._done = max(self._done, done)

    def sub(self, base: int) -> ProgressFn:
        """Return a callback mapping a sub-counter ``done`` onto ``base + done``."""

        def report(done: int, total: int, message: str) -> None:
            self._emit(base + done, max(self._total, total), message)

        return report

    def advance(self, message: str) -> None:
        """Count one completed unit and emit ``(done, total, message)``."""
        self._done += 1
        self._emit(self._done, self._total, message)


class BuildPipeline:
    """One resumable run of the build stages of plan §5.3 over one source edition.

    Use :meth:`run`; the keyword hooks replace the stages that need the network or the corpus in
    tests. A failed stage raises :class:`BuildError` and leaves the staging directory behind so the
    next run resumes after the last committed unit.
    """

    __slots__ = (
        "_before_swap",
        "_compute_scopes",
        "_config",
        "_discover",
        "_download",
        "_extract",
        "_provider",
        "_validate",
    )

    _config: LoadedConfig
    _provider: EmbeddingProvider
    _discover: DiscoverFn | None
    _download: DownloadFn | None
    _extract: ExtractFn | None
    _validate: ValidateFn | None
    _compute_scopes: ScopeFn | None
    _before_swap: BeforeSwapFn | None

    def __init__(
        self,
        config: LoadedConfig,
        provider: EmbeddingProvider,
        *,
        discover: DiscoverFn | None = None,
        download: DownloadFn | None = None,
        extract: ExtractFn | None = None,
        validate: ValidateFn | None = None,
        compute_scopes: ScopeFn | None = None,
        before_swap: BeforeSwapFn | None = None,
    ) -> None:
        """Bind the pipeline to ``config`` and ``provider``; ``None`` hooks use the defaults."""
        self._config = config
        self._provider = provider
        self._discover = discover
        self._download = download
        self._extract = extract
        self._validate = validate
        self._compute_scopes = compute_scopes
        self._before_swap = before_swap

    def run(self, progress: ProgressFn | None = None, *, force: bool = False) -> BuildResult:
        """Run every stage and return the :class:`BuildResult` of the swapped index.

        ``force`` deletes the staging directory first and downloads again. Raises
        :class:`BuildError` on the first failed stage or unit; the staging directory survives so a
        re-run resumes (except after a crash between a chunks commit and its vector append, which
        :class:`~dicom_docs_mcp.index.writer.IndexWriter` reports as corrupt).
        """
        started = time.monotonic()
        emitter = _Progress(progress)
        info = self._discover_stage(emitter)
        self._provider.count_tokens(["dicom-docs-mcp build"])
        fingerprint = self._provider.fingerprint()
        spec = IndexSpec.from_config(
            self._config, edition=info.edition, embedding_fingerprint=fingerprint
        )
        staging = self._config.index_dir / f"{spec.key}{_STAGING_SUFFIX}"
        if force and staging.exists():
            shutil.rmtree(staging)
        writer: IndexWriter | None = None
        aux: sqlite3.Connection | None = None
        try:
            writer = IndexWriter.open(
                staging,
                self._provider.dim,
                provider=self._provider.provider_id,
                model=self._provider.model_name,
                fingerprint=fingerprint,
                edition=info.edition,
            )
            aux = sqlite3.connect(staging / DB_FILE_NAME)
            self._seed_spec_meta(aux, spec)
            downloaded, reused = self._download_stage(info, spec, aux, force, emitter)
            extracted = self._extract_stage(writer, aux, info, spec, emitter)
            chunked = self._chunk_stage(aux, spec, staging, emitter)
            embedded = self._embed_stage(writer, aux, spec, staging, emitter)
            chunks = self._finalize_stage(writer, aux, info, spec, staging, fingerprint, emitter)
        finally:
            if aux is not None:
                aux.close()
            if writer is not None:
                writer.close()
        return BuildResult(
            key=spec.key,
            edition=info.edition,
            downloaded=downloaded,
            reused=reused,
            extracted=extracted,
            chunked=chunked,
            embedded=embedded,
            chunks=chunks,
            duration_seconds=time.monotonic() - started,
        )

    # --- the stages ------------------------------------------------------------------------------

    def _discover_stage(self, emitter: _Progress) -> EditionInfo:
        """Return the :class:`EditionInfo` of the source, over HTTP unless a hook replaces it."""
        emitter.add_units(1)
        emitter.advance("discover: source edition")
        if self._discover is not None:
            return self._guarded("discover", "", self._discover)
        client = httpx.Client(
            timeout=self._config.settings.source.timeout_seconds, follow_redirects=True
        )
        try:
            return self._guarded(
                "discover",
                self._config.settings.source.base_url,
                lambda: discover(self._config.settings.source.base_url, client),
            )
        finally:
            client.close()

    def _download_stage(
        self,
        info: EditionInfo,
        spec: IndexSpec,
        aux: sqlite3.Connection,
        force: bool,
        emitter: _Progress,
    ) -> tuple[int, int]:
        """Fetch the edition into ``<xml_dir>/<edition>``; a completed stage skips the hook."""
        files = info.files
        done = _meta_list(aux, _STAGE_DOWNLOAD)
        emitter.add_units(len(files))
        if not force and done >= {item.rel_path for item in files}:
            for item in files:
                emitter.advance(f"download: {item.name} (cached)")
            return 0, len(files)
        base = emitter._done
        sub = emitter.sub(base)
        report = self._guarded_download(info, force, sub)
        emitter.sync(base + len(files))
        if report.failures:
            names = ", ".join(failure.name for failure in report.failures)
            raise BuildError(
                "download",
                names,
                f"{len(report.failures)} of {len(files)} file(s) failed: "
                + "; ".join(failure.error for failure in report.failures),
            )
        _commit_units(aux, _STAGE_DOWNLOAD, sorted({item.rel_path for item in files} | done))
        return len(report.downloaded), len(report.reused)

    def _guarded_download(
        self,
        info: EditionInfo,
        force: bool,
        sub: ProgressFn,
    ) -> DownloadReport:
        """Call the download hook or the default downloader, turning errors into ``BuildError``."""
        download = self._download
        if download is not None:
            return self._guarded(
                "download",
                info.edition,
                lambda: download(info, self._config.xml_dir, force, sub),
            )
        return self._guarded(
            "download",
            info.edition,
            lambda: download_edition(
                info,
                self._config.xml_dir,
                force,
                sub,
                settings=self._config.settings.source,
            ),
        )

    def _extract_stage(
        self,
        writer: IndexWriter,
        aux: sqlite3.Connection,
        info: EditionInfo,
        spec: IndexSpec,
        emitter: _Progress,
    ) -> int:
        """Extract and ingest every part of ``spec.parts`` that the extract stage has not done."""
        rel_paths = {item.part: item.rel_path for item in info.files}
        edition_dir = self._config.xml_dir / info.edition
        done = _meta_list(aux, _STAGE_EXTRACT)
        emitter.add_units(len(spec.parts) - len([p for p in spec.parts if p in done]))
        extracted = 0
        for part in spec.parts:
            if part in done:
                continue
            rel_path = rel_paths.get(part)
            if rel_path is None:
                raise BuildError("extract", part, f"the edition has no source file for {part}")
            records = self._guarded(
                "extract",
                part,
                lambda part=part, rel_path=rel_path: self._extract_records(
                    part, edition_dir, rel_path
                ),
            )
            self._guarded(
                "extract",
                part,
                lambda part=part, records=records: self._ingest_part(writer, aux, part, records),
            )
            _commit_units(aux, _STAGE_EXTRACT, [part])
            emitter.advance(f"extract: {part}")
            extracted += 1
        return extracted

    def _extract_records(self, part: str, edition_dir: Path, rel_path: str) -> list[Record]:
        """Return the records of ``part`` with the default extractor, or the injected hook's.

        The hook receives the edition directory and resolves ``rel_path`` itself.
        """
        if self._extract is not None:
            return self._extract(part, edition_dir)
        return list(
            extract_part(
                edition_dir / rel_path,
                part,
                html_base_url=self._config.settings.source.html_base_url,
            )
        )

    def _chunk_stage(
        self,
        aux: sqlite3.Connection,
        spec: IndexSpec,
        staging: Path,
        emitter: _Progress,
    ) -> int:
        """Chunk every part the chunk stage has not done into ``<staging>/chunks/<part>.json``."""
        done = _meta_list(aux, _STAGE_CHUNK)
        emitter.add_units(len(spec.parts) - len([p for p in spec.parts if p in done]))
        chunked = 0
        for part in spec.parts:
            if part in done:
                continue
            chunks = self._guarded(
                "chunk", part, lambda part=part: self._chunks_for_part(aux, part, spec)
            )
            path = staging / _CHUNKS_DIR_NAME / f"{part}.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(path.name + ".tmp")
            tmp.write_text(
                json.dumps([_chunk_to_json(chunk) for chunk in chunks], ensure_ascii=False),
                encoding="utf-8",
            )
            os.replace(tmp, path)
            _commit_units(aux, _STAGE_CHUNK, [part])
            emitter.advance(f"chunk: {part}")
            chunked += 1
        return chunked

    def _embed_stage(
        self,
        writer: IndexWriter,
        aux: sqlite3.Connection,
        spec: IndexSpec,
        staging: Path,
        emitter: _Progress,
    ) -> int:
        """Embed the chunks of every part in batches, skipping the ones already in the store."""
        embedded = 0
        batches = 0
        pending_by_part: list[tuple[str, list[ChunkRecord]]] = []
        for part in spec.parts:
            path = staging / _CHUNKS_DIR_NAME / f"{part}.json"
            if not path.is_file():
                continue
            chunks = _chunks_from_json(path)
            if not chunks:
                continue
            done_hashes = {
                str(row[0])
                for row in aux.execute("SELECT content_hash FROM chunks WHERE part = ?", (part,))
            }
            pending = [chunk for chunk in chunks if chunk.content_hash not in done_hashes]
            if pending:
                pending_by_part.append((part, pending))
        batch_count = sum(
            -(-len(pending) // EMBED_BATCH_SIZE) for _part, pending in pending_by_part
        )
        emitter.add_units(batch_count)
        for part, pending in pending_by_part:
            for start in range(0, len(pending), EMBED_BATCH_SIZE):
                batch = pending[start : start + EMBED_BATCH_SIZE]
                vectors = self._guarded(
                    "embed",
                    f"{part} batch {start // EMBED_BATCH_SIZE + 1}",
                    lambda batch=batch: self._provider.embed([chunk.embed_text for chunk in batch]),
                )
                self._guarded(
                    "embed",
                    f"{part} batch {start // EMBED_BATCH_SIZE + 1}",
                    lambda batch=batch, vectors=vectors: writer.insert_chunks(batch, vectors),
                )
                embedded += len(batch)
                batches += 1
                emitter.advance(f"embed: {part} ({embedded} chunks)")
        if batches == 0:
            emitter.add_units(1)
            emitter.advance("embed: complete (cached)")
        return embedded

    def _finalize_stage(
        self,
        writer: IndexWriter,
        aux: sqlite3.Connection,
        info: EditionInfo,
        spec: IndexSpec,
        staging: Path,
        fingerprint: str,
        emitter: _Progress,
    ) -> int:
        """Scopes, tags, FTS, integrity, ``READY``, validation and the atomic swap; return the
        chunk count of the finished index."""
        chunks_dir = staging / _CHUNKS_DIR_NAME
        if chunks_dir.is_dir():
            try:
                shutil.rmtree(chunks_dir)
            except OSError as exc:
                logger.warning("could not remove the chunk intermediates %s: %s", chunks_dir, exc)
        emitter.add_units(4)
        emitter.advance("finalize: scopes")
        compute = self._compute_scopes
        if compute is not None:
            self._guarded("finalize", spec.key, lambda: compute(writer))
        else:
            scopes = _import_scopes()
            if scopes is not None:
                self._guarded("finalize", spec.key, lambda: scopes.compute_scopes(writer))
        emitter.advance("finalize: chunk_tags")
        self._guarded("finalize", spec.key, lambda: self._backfill_chunk_tags(aux, writer))
        self._guarded("finalize", spec.key, lambda: self._sync_parts(aux, info.edition))
        emitter.advance("finalize: fts")
        self._guarded("finalize", spec.key, writer.build_fts)
        problems = writer.integrity_check()
        if problems:
            raise BuildError("finalize", spec.key, "integrity check: " + "; ".join(problems))
        emitter.advance("finalize: ready")
        self._guarded("finalize", spec.key, writer.vacuum)
        writer.write_ready(fingerprint)
        row = aux.execute("SELECT COUNT(*) FROM chunks").fetchone()
        chunks = int(row[0]) if row is not None else 0
        writer.close()
        aux.close()
        validation = self._guarded("finalize", spec.key, lambda: self._validate_index(staging))
        if validation:
            raise BuildError("finalize", spec.key, "validation: " + "; ".join(validation))
        self._guarded("finalize", spec.key, lambda: self._swap(staging, spec))
        return chunks

    # --- helpers -------------------------------------------------------------------------------

    def _chunks_for_part(
        self, aux: sqlite3.Connection, part: str, spec: IndexSpec
    ) -> list[ChunkRecord]:
        """Return the chunks of ``part`` rebuilt from the staging database."""
        policy = self._policy()
        sections = self._sections(aux, part)
        records = self._records(aux, part, spec)
        chunks: list[ChunkRecord] = []
        for section in sections:
            chunks.extend(
                build_chunks(
                    section,
                    records.get(section.section_id, ()),
                    policy,
                    self._provider,
                    embed_codes=spec.embed_codes,
                )
            )
        return chunks

    def _policy(self) -> ChunkPolicy:
        """Return the chunk policy of the configuration under the provider's model window."""
        index = self._config.settings.index
        max_tokens = index.chunk_max_tokens
        if not max_tokens:
            window = self._provider.max_tokens
            max_tokens = int(0.85 * window) if window else _FALLBACK_MAX_TOKENS
        return ChunkPolicy(max_tokens=max_tokens, overlap_pct=index.chunk_overlap_pct)

    def _sections(self, aux: sqlite3.Connection, part: str) -> list[SectionRecord]:
        """Return the sections of ``part`` in document order, rebuilt from the staging database."""
        rows = aux.execute(
            "SELECT part, section_id, label, title, breadcrumb, parent_id, depth, ord, text_md, "
            "embed_prose, kind, role FROM sections WHERE part = ? ORDER BY ord",
            (part,),
        ).fetchall()
        return [
            SectionRecord(
                part=str(row[0]),
                section_id=str(row[1]),
                kind=str(row[10]),
                label=str(row[2]),
                title=str(row[3]),
                breadcrumb=str(row[4]),
                parent_id=str(row[5]),
                depth=int(row[6]),
                ord=int(row[7]),
                text_md=str(row[8]),
                embed_prose=bool(row[9]),
                role=str(row[11]),
            )
            for row in rows
        ]

    def _records(
        self, aux: sqlite3.Connection, part: str, spec: IndexSpec
    ) -> dict[str, list[Record]]:
        """Return the chunkable records of ``part`` grouped by ``section_id``."""
        by_section: dict[str, list[Record]] = {}

        def add(section_id: str, record: Record) -> None:
            by_section.setdefault(section_id, []).append(record)

        for row in aux.execute(
            "SELECT part, section_id, anchor_id, table_id, row_ord, owner_kind, owner_name, "
            "tag_int, name, type_code, description_md FROM attribute_usages WHERE part = ? "
            "ORDER BY usage_id",
            (part,),
        ):
            add(
                str(row[1]),
                UsageRecord(
                    part=str(row[0]),
                    section_id=str(row[1]),
                    anchor_id=str(row[2]),
                    table_id=str(row[3]),
                    row_ord=int(row[4]),
                    owner_kind=str(row[5]),
                    owner_name=str(row[6]),
                    tag_int=int(row[7]),
                    name=str(row[8]),
                    type_code=str(row[9]),
                    description_md=str(row[10]),
                ),
            )
        for row in aux.execute(
            "SELECT tag_int, group_n, element_n, tag_str, name, keyword, vr, vm, registry, "
            "retired, part, section_id, anchor_id FROM data_elements WHERE part = ? ORDER BY rowid",
            (part,),
        ):
            add(
                str(row[11]),
                DataElementRecord(
                    tag_int=int(row[0]),
                    group_n=int(row[1]),
                    element_n=int(row[2]),
                    tag_str=str(row[3]),
                    name=str(row[4]),
                    keyword=str(row[5]),
                    vr=str(row[6]),
                    vm=str(row[7]),
                    registry=str(row[8]),
                    retired=bool(row[9]),
                    part=str(row[10]),
                    section_id=str(row[11]),
                    anchor_id=str(row[12]),
                ),
            )
        for row in aux.execute(
            "SELECT part, section_id, anchor_id, tag_str, name, keyword, vr, vm, registry "
            "FROM data_element_placeholders WHERE part = ? ORDER BY rowid",
            (part,),
        ):
            add(
                str(row[1]),
                PlaceholderElementRecord(
                    part=str(row[0]),
                    section_id=str(row[1]),
                    anchor_id=str(row[2]),
                    tag_str=str(row[3]),
                    name=str(row[4]),
                    keyword=str(row[5]),
                    vr=str(row[6]),
                    vm=str(row[7]),
                    registry=str(row[8]),
                ),
            )
        for row in aux.execute(
            "SELECT uid, name, uid_type, part, section_id, anchor_id FROM uids WHERE part = ? "
            "ORDER BY rowid",
            (part,),
        ):
            add(
                str(row[4]),
                UidRecord(
                    part=str(row[3]),
                    section_id=str(row[4]),
                    table_id="",
                    anchor_id=str(row[5]),
                    uid=str(row[0]),
                    name=str(row[1]),
                    uid_type=str(row[2]),
                ),
            )
        for row in aux.execute(
            "SELECT cid, uid, title, keyword, part, section_id "
            "FROM context_groups WHERE part = ? ORDER BY rowid",
            (part,),
        ):
            add(
                str(row[5]),
                ContextGroupRecord(
                    part=str(row[4]),
                    cid=str(row[0]),
                    title=str(row[2]),
                    uid=str(row[1]),
                    keyword=str(row[3]),
                    section_id=str(row[5]),
                    # description_md duplicates the section prose, which build_chunks chunks
                    # from sections.text_md; embedding it here too would embed it twice (It7).
                    description_md="",
                ),
            )
        if spec.embed_codes:
            for row in aux.execute(
                "SELECT c.cid, c.code_value, c.scheme, c.meaning, c.retired, g.part, g.section_id "
                "FROM codes c JOIN context_groups g ON g.cid = c.cid WHERE g.part = ? "
                "ORDER BY c.rowid",
                (part,),
            ):
                add(
                    str(row[6]),
                    CodeRecord(
                        part=str(row[5]),
                        cid=str(row[0]),
                        code_value=str(row[1]),
                        scheme=str(row[2]),
                        meaning=str(row[3]),
                        retired=bool(row[4]),
                    ),
                )
        for row in aux.execute(
            "SELECT part, table_id, section_id, label, caption, role, header_json, rows_json, "
            "markdown FROM tables WHERE part = ? AND role = 'generic' ORDER BY rowid",
            (part,),
        ):
            add(
                str(row[2]),
                TableRecord(
                    part=str(row[0]),
                    table_id=str(row[1]),
                    section_id=str(row[2]),
                    label=str(row[3]),
                    caption=str(row[4]),
                    role=str(row[5]),
                    header=tuple(str(cell) for cell in json.loads(str(row[6]))) if row[6] else (),
                    rows=tuple(tuple(str(cell) for cell in raw) for raw in json.loads(str(row[7])))
                    if row[7]
                    else (),
                    markdown=str(row[8]),
                ),
            )
        return by_section

    def _seed_spec_meta(self, aux: sqlite3.Connection, spec: IndexSpec) -> None:
        """Record the index key and the validity hash in the staging ``meta`` table."""
        with aux:
            for key, value in (("key", spec.key), ("config_hash", spec.config_hash)):
                aux.execute(
                    "INSERT INTO meta(key, value) VALUES(?, ?) "
                    "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                    (key, value),
                )

    def _ingest_part(
        self,
        writer: IndexWriter,
        aux: sqlite3.Connection,
        part: str,
        records: list[Record],
    ) -> None:
        """Insert every record of one part, then resolve the links that need the whole part."""
        anchors: list[AnchorRecord] = []
        iod_ids_by_name: dict[str, int] = {}
        iod_ids_by_section: dict[tuple[str, str], int] = {}
        owners_by_section: dict[str, tuple[str, int]] = {}
        module_ids_by_name: dict[str, int] = {}
        macro_ids_by_name: dict[str, int] = {}
        pending_iod_modules: list[IodModuleRecord] = []
        pending_sop: list[SopClassRecord] = []
        pending_includes: list[IncludeRecord] = []
        for record in records:
            match record:
                case PartRecord():
                    writer.insert_part(record)
                case AnchorRecord():
                    anchors.append(record)
                case SectionRecord():
                    writer.insert_section(record)
                case TableRecord():
                    writer.insert_table(record)
                case DataElementRecord():
                    writer.insert_data_element(record)
                case PlaceholderElementRecord():
                    writer.insert_placeholder(record)
                case UsageRecord():
                    writer.insert_usage(record)
                    if record.owner_kind in ("module", "macro") and record.owner_name:
                        kind, owner_id = self._owner_id(writer, aux, part, record)
                        owners_by_section[record.section_id] = (kind, owner_id)
                        if kind == "module":
                            module_ids_by_name.setdefault(record.owner_name, owner_id)
                        else:
                            macro_ids_by_name.setdefault(record.owner_name, owner_id)
                case UidRecord():
                    writer.insert_uid(record)
                case ContextGroupRecord():
                    writer.insert_context_group(record)
                case CodeRecord():
                    writer.insert_code(record)
                case WarningRecord():
                    writer.insert_warning(record)
                case IodRecord():
                    iod_id = writer.insert_iod(record)
                    iod_ids_by_name[record.name] = iod_id
                    iod_ids_by_section[(record.part, record.section_id)] = iod_id
                case IodModuleRecord():
                    pending_iod_modules.append(record)
                case SopClassRecord():
                    pending_sop.append(record)
                case IncludeRecord():
                    pending_includes.append(record)
        writer.insert_anchors(anchors)
        for record in pending_iod_modules:
            iod_id = iod_ids_by_name.get(record.iod_name)
            if iod_id is None:
                logger.debug(
                    "part %s: the IOD %r is unknown; its module row is skipped",
                    part,
                    record.iod_name,
                )
                continue
            module_id = module_ids_by_name.get(record.module_name)
            if module_id is None:
                logger.debug(
                    "part %s: the module %r is unknown; the iod_modules row of %r is skipped",
                    part,
                    record.module_name,
                    record.iod_name,
                )
                continue
            writer.insert_iod_module(iod_id, module_id, record)
        for record in pending_sop:
            iod_id = self._resolve_sop_iod(iod_ids_by_section, part, record.iod_section_id)
            writer.insert_sop_class(record, iod_id)
        for record in pending_includes:
            self._resolve_include(writer, aux, part, record, owners_by_section)

    @staticmethod
    def _owner_id(
        writer: IndexWriter, aux: sqlite3.Connection, part: str, usage: UsageRecord
    ) -> tuple[str, int]:
        """Return ``(owner_kind, id)`` of the module or macro a usage belongs to, creating it
        when the part does not hold it yet."""
        table = "modules" if usage.owner_kind == "module" else "macros"
        column = "module_id" if usage.owner_kind == "module" else "macro_id"
        row = aux.execute(
            f"SELECT {column} FROM {table} WHERE part = ? AND section_id = ?",
            (part, usage.section_id),
        ).fetchone()
        if row is not None:
            return usage.owner_kind, int(row[0])
        if usage.owner_kind == "module":
            return "module", writer.insert_module(part, usage.section_id, usage.owner_name)
        return "macro", writer.insert_macro(part, usage.section_id, usage.owner_name)

    @staticmethod
    def _resolve_sop_iod(
        iod_ids_by_section: dict[tuple[str, str], int], part: str, iod_section_id: str
    ) -> int | None:
        """Return the ``iod_id`` a SOP class row points at: an exact section match first, then a
        unique ``"<id>."`` prefix match (the IOD modules table lives one level below the IOD
        section); ``None`` when there is no match or the prefix is ambiguous."""
        if not iod_section_id:
            return None
        exact = iod_ids_by_section.get((part, iod_section_id))
        if exact is not None:
            return exact
        prefix = iod_section_id + "."
        candidates = [
            iod_id
            for (other_part, section_id), iod_id in iod_ids_by_section.items()
            if other_part == part and section_id.startswith(prefix)
        ]
        if len(candidates) == 1:
            return candidates[0]
        if len(candidates) > 1:
            logger.debug(
                "part %s: the IOD section %r matches %d IODs; the SOP class link stays open",
                part,
                iod_section_id,
                len(candidates),
            )
        return None

    def _resolve_include(
        self,
        writer: IndexWriter,
        aux: sqlite3.Connection,
        part: str,
        record: IncludeRecord,
        owners_by_section: dict[str, tuple[str, int]],
    ) -> None:
        """Insert one Include edge when both its owner and its target macro are known."""
        parent = owners_by_section.get(record.parent_section_id)
        if (
            parent is None
            or record.parent_kind not in ("module", "macro")
            or parent[0] != record.parent_kind
        ):
            logger.debug(
                "part %s: the owner of the Include row in %s is unknown; the edge is skipped",
                part,
                record.parent_section_id,
            )
            return
        row = aux.execute(
            "SELECT section_id FROM tables WHERE part = ? AND table_id = ?",
            (part, record.target_id),
        ).fetchone()
        target_section = str(row[0]) if row is not None else record.target_id
        macro = owners_by_section.get(target_section)
        if macro is None or macro[0] != "macro":
            logger.debug(
                "part %s: the Include target %r is not a known macro; the edge is skipped",
                part,
                record.target_id,
            )
            return
        writer.insert_include(record.parent_kind, parent[1], macro[1])

    def _backfill_chunk_tags(self, aux: sqlite3.Connection, writer: IndexWriter) -> None:
        """Fill ``chunk_tags`` from the stored ``chunks.tags`` tokens in one transaction."""
        rows = aux.execute(
            "SELECT chunk_id, tags FROM chunks WHERE tags IS NOT NULL AND tags != ''"
        ).fetchall()
        pairs: list[tuple[int, int]] = []
        for chunk_id, tags in rows:
            for token in str(tags).split():
                if token.startswith("t") and len(token) == 9:
                    pairs.append((int(chunk_id), int(token[1:], 16)))
        if pairs:
            with aux:
                aux.executemany(
                    "INSERT OR IGNORE INTO chunk_tags(chunk_id, tag_int) VALUES(?, ?)", pairs
                )

    def _sync_parts(self, aux: sqlite3.Connection, edition: str) -> None:
        """Copy the manifest SHA-256 and size of every downloaded file into ``parts``."""
        manifest = load_manifest(self._config.xml_dir / edition)
        if manifest is None:
            return
        with aux:
            for entry in manifest.files:
                aux.execute(
                    "UPDATE parts SET sha256 = ?, bytes = ? WHERE part = ?",
                    (entry.sha256, entry.bytes, entry.part),
                )

    def _validate_index(self, staging: Path) -> list[str]:
        """Return the validity problems of ``staging`` with the injected hook or the default."""
        if self._validate is not None:
            return self._validate(staging)
        reader = IndexReader.open(staging)
        try:
            return validate_index(reader)
        finally:
            reader.close()

    def _swap(self, staging: Path, spec: IndexSpec) -> None:
        """Move the staging directory to its key and replace ``CURRENT.json`` atomically.

        When the key directory already exists (a rebuild of the same key), ``before_swap`` runs
        first so the owner of the manager can release an idle reader — Windows refuses to rename a
        directory whose files are open — or raise when a live lease still holds the index. Both
        renames retry transient sharing violations and the old index is restored when the new one
        cannot take its place, so the pointer never dangles.
        """
        target = self._config.index_dir / spec.key
        self._config.index_dir.mkdir(parents=True, exist_ok=True)
        stale: Path | None = None
        if target.exists():
            if self._before_swap is not None:
                self._before_swap(spec.key)
            stale = self._config.index_dir / f"{spec.key}.stale-{int(time.time())}"
            self._rename_with_retry(target, stale)
        try:
            self._rename_with_retry(staging, target)
        except OSError:
            if stale is not None:
                try:
                    self._rename_with_retry(stale, target)
                    logger.warning("restored the old index %s after the swap failed", target)
                except OSError as exc:
                    logger.error("could not restore the old index %s: %s", stale, exc)
            raise
        pointer = self._config.current_pointer
        tmp = pointer.with_name(pointer.name + ".tmp")
        tmp.write_text(
            json.dumps({"key": spec.key, "schema_version": SCHEMA_VERSION}), encoding="utf-8"
        )
        os.replace(tmp, pointer)
        logger.info("swapped the index %s in as %s", staging, target)

    @staticmethod
    def _rename_with_retry(source: Path, destination: Path) -> None:
        """Rename ``source`` to ``destination``, retrying transient ``PermissionError``s."""
        for attempt in range(_SWAP_ATTEMPTS):
            try:
                source.rename(destination)
                return
            except PermissionError:
                if attempt + 1 >= _SWAP_ATTEMPTS:
                    raise
                logger.debug(
                    "rename %s -> %s hit a transient lock; attempt %d of %d",
                    source,
                    destination,
                    attempt + 1,
                    _SWAP_ATTEMPTS,
                )
                time.sleep(_SWAP_DELAY_SECONDS)

    def _guarded(self, stage: str, unit: str, fn: Callable[[], _T]) -> _T:
        """Run ``fn`` and turn any exception into a :class:`BuildError` of ``stage``/``unit``."""
        try:
            return fn()
        except BuildError:
            raise
        except Exception as exc:
            raise BuildError(stage, unit, f"{type(exc).__name__}: {exc}") from exc
