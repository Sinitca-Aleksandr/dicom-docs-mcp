"""The index manager: active index, invalidation, swap and retention (plan §5.3; iteration It11).

:class:`IndexManager` owns the lifecycle of the built indexes: :meth:`~IndexManager.active` and
:meth:`~IndexManager.acquire` hand out a refcounted :class:`IndexHandle` (a context manager whose
``close()`` releases the lease), :meth:`~IndexManager.needs_build` reports why a build is due
(:class:`BuildReason`: ``no_index``, ``edition_changed``, ``config_changed`` or ``incomplete``) and
:meth:`~IndexManager.build` runs the :class:`~dicom_docs_mcp.index.pipeline.BuildPipeline` and then
applies retention: the newest ``storage.keep_versions`` index directories and source editions stay,
the rest is deleted with their handles closed — except a directory a live handle still holds.
"""

from __future__ import annotations

import functools
import json
import logging
import shutil
import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Final

from dicom_docs_mcp.config import LoadedConfig
from dicom_docs_mcp.embedding.base import EmbeddingProvider
from dicom_docs_mcp.index.errors import IndexCorruptError, IndexNotReadyError, IndexVersionError
from dicom_docs_mcp.index.pipeline import (
    BuildError,
    BuildPipeline,
    BuildResult,
    DiscoverFn,
    DownloadFn,
    ExtractFn,
    IndexSpec,
    ProgressFn,
    ScopeFn,
    ValidateFn,
)
from dicom_docs_mcp.index.reader import IndexReader
from dicom_docs_mcp.index.vectors import VectorMatrix
from dicom_docs_mcp.source.check import load_state
from dicom_docs_mcp.source.discovery import edition_key

__all__ = ["BuildReason", "IndexHandle", "IndexManager"]

logger: Final = logging.getLogger("dicom_docs_mcp.index.manager")

_STALE_MARKER: Final = ".stale-"
"""Marker of an index directory a same-key swap moved aside; retention deletes it."""

_STAGING_SUFFIX: Final = ".staging"
"""Suffix of a staging directory; retention never deletes one (a build may resume in it)."""

_DB_FILE_NAME: Final = "index.db"
"""Name of the database file that marks a directory as a built index."""


class BuildReason(StrEnum):
    """Why :meth:`IndexManager.needs_build` asks for a build (plan §5.3)."""

    NO_INDEX = "no_index"
    """No ``CURRENT.json`` or no index directory behind it."""

    EDITION_CHANGED = "edition_changed"
    """The active index was built from an older edition than the state or the source holds."""

    CONFIG_CHANGED = "config_changed"
    """The active index was built with another validity hash than the current configuration."""

    INCOMPLETE = "incomplete"
    """The active index directory exists but cannot be opened (missing ``READY``, corrupt files)."""


@dataclass(frozen=True)
class IndexHandle:
    """A lease on one built index; :meth:`close` releases it, ``with`` does the same."""

    key: str
    """Index key (``"<edition>-<hash8>"``) of the leased directory."""

    reader: IndexReader
    """The read-only reader of the index; queries run on it."""

    matrix: VectorMatrix
    """The shared read-only vector matrix of the index."""

    meta: Mapping[str, str]
    """Snapshot of the ``meta`` rows of the index at lease time."""

    _counted: bool = False
    """True when :meth:`IndexManager.acquire` counted this lease against retention."""

    _release: Callable[[], None] = field(default=lambda: None, repr=False)
    """Releases the lease; a no-op for the uncounted handle of :meth:`IndexManager.active`."""

    _released: bool = field(default=False, repr=False, compare=False)
    """True once :meth:`close` released this lease; a second close is a no-op."""

    _close_lock: threading.Lock = field(default_factory=threading.Lock, repr=False, compare=False)
    """Guards the check-then-set of :attr:`_released`, so two threads closing one lease at once
    release it exactly once."""

    def close(self) -> None:
        """Release the lease; safe to call twice, on an uncounted handle and from several
        threads at once."""
        if not self._counted:
            return
        with self._close_lock:
            if self._released:
                return
            object.__setattr__(self, "_released", True)
            self._release()

    def __enter__(self) -> IndexHandle:
        """Return the handle itself."""
        return self

    def __exit__(self, *exc_info: object) -> None:
        """Release the lease."""
        self.close()


class IndexManager:
    """The lifecycle of the built indexes of one configuration (plan §5.3).

    Use :meth:`needs_build` and :meth:`build` to keep the index current, :meth:`acquire` (or
    :meth:`active`) to read it; :meth:`close` releases every reader the manager holds. The
    keyword hooks replace the pipeline stages in tests exactly as on
    :class:`~dicom_docs_mcp.index.pipeline.BuildPipeline`.
    """

    __slots__ = (
        "_closed",
        "_compute_scopes",
        "_config",
        "_discover",
        "_download",
        "_extract",
        "_factory",
        "_lock",
        "_provider",
        "_readers",
        "_refcounts",
        "_validate",
    )

    _config: LoadedConfig
    _factory: Callable[[], EmbeddingProvider]
    _discover: DiscoverFn | None
    _download: DownloadFn | None
    _extract: ExtractFn | None
    _validate: ValidateFn | None
    _compute_scopes: ScopeFn | None
    _lock: threading.Lock
    _provider: EmbeddingProvider | None
    _readers: dict[str, IndexReader]
    _refcounts: dict[str, int]
    _closed: bool

    def __init__(
        self,
        config: LoadedConfig,
        provider_factory: Callable[[], EmbeddingProvider],
        *,
        discover: DiscoverFn | None = None,
        download: DownloadFn | None = None,
        extract: ExtractFn | None = None,
        validate: ValidateFn | None = None,
        compute_scopes: ScopeFn | None = None,
    ) -> None:
        """Bind the manager to ``config`` and a provider factory; ``None`` hooks use the
        defaults of :class:`~dicom_docs_mcp.index.pipeline.BuildPipeline`."""
        self._config = config
        self._factory = provider_factory
        self._discover = discover
        self._download = download
        self._extract = extract
        self._validate = validate
        self._compute_scopes = compute_scopes
        self._lock = threading.Lock()
        self._provider = None
        self._readers = {}
        self._refcounts = {}
        self._closed = False

    @property
    def provider(self) -> EmbeddingProvider:
        """Return the embedding provider, building it once from the factory on first use."""
        if self._provider is None:
            with self._lock:
                if self._provider is None:
                    self._provider = self._factory()
        return self._provider

    def needs_build(self) -> BuildReason | None:
        """Return why a build is due, or ``None`` when the active index is current.

        The checks run in order: a missing pointer or index directory is ``no_index``; an edition
        newer than the active index is ``edition_changed``; an index directory that cannot be
        opened is ``incomplete``; another validity hash is ``config_changed``.
        """
        self._check_open()
        key = self._pointer_key()
        if key is None or not (self._config.index_dir / key).is_dir():
            return BuildReason.NO_INDEX
        desired = self._desired_edition()
        active_edition = key.split("-", 1)[0] if "-" in key else ""
        if desired is not None and active_edition != desired:
            return BuildReason.EDITION_CHANGED
        try:
            reader = self._reader_for(key)
        except (IndexNotReadyError, IndexCorruptError, IndexVersionError) as exc:
            logger.warning("the index %s cannot be opened (%s)", key, exc)
            return BuildReason.INCOMPLETE
        try:
            spec = IndexSpec.from_config(
                self._config,
                edition=active_edition,
                embedding_fingerprint=self.provider.fingerprint(),
            )
        except Exception as exc:
            logger.warning(
                "cannot compute the index spec for %s (%s); skipping the config check", key, exc
            )
            return None
        if reader.meta().get("config_hash") != spec.config_hash:
            return BuildReason.CONFIG_CHANGED
        return None

    def build(
        self,
        reason: BuildReason | None = None,
        *,
        force: bool = False,
        progress: ProgressFn | None = None,
    ) -> BuildResult:
        """Run the build pipeline and apply retention; ``reason`` is logged, never changed.

        Raises:
            BuildError: when a stage fails; the previous active index stays readable because the
            swap happens only after a valid build.
        """
        self._check_open()
        logger.info("building the index (reason: %s, force: %s)", reason, force)
        result = self._pipeline().run(progress=progress, force=force)
        self._retention()
        return result

    def active(self) -> IndexHandle | None:
        """Return an uncounted lease on the index ``CURRENT.json`` points at, or ``None`` when
        there is no readable index."""
        self._check_open()
        with self._lock:
            key = self._pointer_key()
            if key is None or not (self._config.index_dir / key).is_dir():
                return None
            try:
                reader = self._reader_for_locked(key)
                return self._handle(key, reader, counted=False)
            except (IndexNotReadyError, IndexCorruptError, IndexVersionError) as exc:
                logger.warning("the index %s cannot be opened (%s); no active index", key, exc)
                return None

    def acquire(self) -> IndexHandle:
        """Return a refcounted lease on the active index; retention keeps it until it closes.

        The pointer, the reader and the refcount increment resolve in one critical section, so a
        concurrent same-key swap cannot close the reader in between and leak the count.

        Raises:
            IndexNotReadyError: when there is no readable index; run a build first.
        """
        self._check_open()
        with self._lock:
            key = self._pointer_key()
            if key is None or not (self._config.index_dir / key).is_dir():
                raise IndexNotReadyError(
                    "no readable index; run a build first "
                    "(dicom-docs-mcp init or IndexManager.build)"
                )
            try:
                reader = self._reader_for_locked(key)
                handle = self._handle(key, reader, counted=True)
            except (IndexNotReadyError, IndexCorruptError, IndexVersionError) as exc:
                raise IndexNotReadyError(
                    f"the index {key} cannot be leased ({exc}); run a build first"
                ) from exc
            self._refcounts[key] = self._refcounts.get(key, 0) + 1
            return handle

    def close(self) -> None:
        """Close every reader the manager holds; safe to call twice."""
        with self._lock:
            self._closed = True
            readers = list(self._readers.values())
            self._readers.clear()
        for reader in readers:
            reader.close()

    def _pipeline(self) -> BuildPipeline:
        """Return a :class:`BuildPipeline` bound to the configuration and the provider."""
        return BuildPipeline(
            self._config,
            self.provider,
            discover=self._discover,
            download=self._download,
            extract=self._extract,
            validate=self._validate,
            compute_scopes=self._compute_scopes,
            before_swap=self._before_swap,
        )

    def _before_swap(self, key: str) -> None:
        """Free the ``key`` directory for a same-key replacement (plan §5.3).

        An idle cached reader is closed so Windows can rename the directory; a key a live lease
        still holds raises :class:`BuildError` — the old index stays pointered and readable, and
        the build can be retried once the leases are closed (the staging directory resumes).
        """
        with self._lock:
            leased = self._refcounts.get(key, 0)
            reader = None if leased else self._readers.pop(key, None)
        if leased:
            raise BuildError(
                "finalize",
                key,
                f"the index {key} is held by {leased} live lease(s); close them with "
                "handle.close() and build again",
            )
        if reader is not None:
            reader.close()

    def _handle(self, key: str, reader: IndexReader, *, counted: bool) -> IndexHandle:
        """Return a lease on ``reader``; a counted lease releases its refcount on close."""
        release = functools.partial(self._release_refcount, key) if counted else (lambda: None)
        return IndexHandle(
            key=key,
            reader=reader,
            matrix=reader.vector_matrix,
            meta=reader.meta(),
            _counted=counted,
            _release=release,
        )

    def _release_refcount(self, key: str) -> None:
        """Drop one lease of ``key``; never below zero."""
        with self._lock:
            count = self._refcounts.get(key, 0)
            if count > 0:
                self._refcounts[key] = count - 1

    def _reader_for(self, key: str) -> IndexReader:
        """Return the cached reader of ``key``, opening it when absent or closed."""
        with self._lock:
            return self._reader_for_locked(key)

    def _reader_for_locked(self, key: str) -> IndexReader:
        """Return the cached reader of ``key``, opening it when absent or closed; the caller
        must hold ``self._lock`` because the cache is shared with :meth:`_before_swap`."""
        reader = self._readers.get(key)
        if reader is not None:
            try:
                reader.meta()
                return reader
            except IndexNotReadyError:
                self._readers.pop(key, None)
        reader = IndexReader.open(self._config.index_dir / key)
        self._readers[key] = reader
        return reader

    def _pointer_key(self) -> str | None:
        """Return the index key of ``CURRENT.json``, or ``None`` when it is absent or unreadable."""
        path = self._config.current_pointer
        if not path.is_file():
            return None
        try:
            data: object = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            logger.warning("the pointer file %s is not readable JSON; treating it as absent", path)
            return None
        if not isinstance(data, dict):
            return None
        key = data.get("key")
        return str(key) if isinstance(key, str) and key else None

    def _desired_edition(self) -> str | None:
        """Return the edition the source should be at: the state file first, else the newest
        downloaded edition directory; ``None`` when neither exists."""
        edition = load_state(self._config.state_path).get("edition")
        if isinstance(edition, str) and edition:
            return edition
        if self._config.xml_dir.is_dir():
            names = [entry.name for entry in self._config.xml_dir.iterdir() if entry.is_dir()]
            if names:
                return max(names, key=edition_key)
        return None

    def _retention(self) -> None:
        """Delete the stale directories and the indexes and editions older than
        ``storage.keep_versions``; a directory a live handle holds survives (plan §5.3)."""
        keep = self._config.settings.storage.keep_versions
        index_root = self._config.index_dir
        if index_root.is_dir():
            pointer_key = self._pointer_key()
            for entry in index_root.iterdir():
                if entry.is_dir() and _STALE_MARKER in entry.name:
                    base = entry.name.split(_STALE_MARKER, 1)[0]
                    if base == pointer_key and not (index_root / base).is_dir():
                        logger.info(
                            "retention keeps %s: a failed swap left it as the only copy of %s",
                            entry.name,
                            base,
                        )
                        continue
                    self._remove_index_dir(entry.name)
            candidates = [
                entry
                for entry in index_root.iterdir()
                if entry.is_dir()
                and (entry / _DB_FILE_NAME).is_file()
                and not entry.name.endswith(_STAGING_SUFFIX)
                and _STALE_MARKER not in entry.name
            ]
            candidates.sort(key=lambda entry: entry.stat().st_mtime, reverse=True)
            for old in candidates[keep:]:
                self._remove_index_dir(old.name)
        xml_dir = self._config.xml_dir
        if xml_dir.is_dir():
            editions = sorted(
                (entry for entry in xml_dir.iterdir() if entry.is_dir()),
                key=lambda entry: edition_key(entry.name),
                reverse=True,
            )
            for old in editions[keep:]:
                try:
                    shutil.rmtree(old)
                    logger.info("retention deleted the source edition %s", old)
                except OSError as exc:
                    logger.warning("retention could not delete %s: %s", old, exc)

    def _remove_index_dir(self, key: str) -> None:
        """Delete one index directory unless a live handle holds it; its reader is closed first."""
        with self._lock:
            if self._refcounts.get(key, 0) > 0:
                logger.info("retention keeps %s: a reader still holds it", key)
                return
            reader = self._readers.pop(key, None)
        if reader is not None:
            reader.close()
        target = self._config.index_dir / key
        try:
            shutil.rmtree(target)
            logger.info("retention deleted the index %s", target)
        except OSError as exc:
            logger.warning("retention could not delete %s: %s", target, exc)

    def _check_open(self) -> None:
        """Raise when the manager is closed."""
        if self._closed:
            raise RuntimeError("the IndexManager is closed; create a new one")
