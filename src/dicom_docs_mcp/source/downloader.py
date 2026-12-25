"""Resumable, verified download of a DICOM source edition (plan §5.2, §5.3, It10).

:func:`download_edition` streams every file of a discovered :class:`EditionInfo` into
``<xml_dir>/<edition>/`` through a ``.partial`` file and an atomic ``os.replace``, verifies
the ``Content-Length`` and the SHA-256, reuses a local file whose hash matches the manifest,
sends a conditional GET when validators are known, and writes ``manifest.json`` atomically
after every committed file so a re-run continues where it stopped.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import threading
import time
from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Final

import httpx

from dicom_docs_mcp.config import SourceSettings
from dicom_docs_mcp.source._http import (
    CHUNK_BYTES,
    REQUEST_HEADERS,
    RetryableError,
    with_retries,
)
from dicom_docs_mcp.source.discovery import EditionInfo, RemoteFile
from dicom_docs_mcp.source.errors import DownloadError

__all__ = [
    "MANIFEST_NAME",
    "DownloadReport",
    "FileFailure",
    "Manifest",
    "ManifestEntry",
    "download_edition",
    "load_manifest",
    "save_manifest",
    "sha256_of",
]

LOG = logging.getLogger("dicom_docs_mcp.source.downloader")

MANIFEST_NAME: Final = "manifest.json"
"""Name of the edition manifest below the edition directory (§5.2)."""


class _Truncated(RetryableError):
    """A download body shorter than the announced ``Content-Length``; retried, then a failure."""


@dataclass(frozen=True)
class ManifestEntry:
    """One file recorded in the edition manifest (§5.2).

    ``sha256`` is ``None`` only for a hand-written manifest that carries validators but no digest; a
    file this module downloads always records one.
    """

    name: str
    part: str
    rel_path: str
    bytes: int
    sha256: str | None = None
    etag: str | None = None
    last_modified: str | None = None

    def to_json(self) -> dict[str, object]:
        """Return the JSON-ready form stored in ``manifest.json``."""
        return {
            "name": self.name,
            "part": self.part,
            "rel_path": self.rel_path,
            "bytes": self.bytes,
            "sha256": self.sha256,
            "etag": self.etag,
            "last_modified": self.last_modified,
        }

    @classmethod
    def from_json(cls, data: Mapping[str, object]) -> ManifestEntry:
        """Return an entry from its JSON form; raises ``KeyError``/``TypeError`` on a bad shape."""
        size = data["bytes"]
        if not isinstance(size, int):
            raise TypeError("manifest entry needs an integer bytes")
        sha256 = data.get("sha256")
        if sha256 is not None and not isinstance(sha256, str):
            raise TypeError("manifest sha256 must be a string or null")
        etag = data.get("etag")
        last_modified = data.get("last_modified")
        return cls(
            name=str(data["name"]),
            part=str(data["part"]),
            rel_path=str(data["rel_path"]),
            bytes=size,
            sha256=sha256 if isinstance(sha256, str) else None,
            etag=str(etag) if etag is not None else None,
            last_modified=str(last_modified) if last_modified is not None else None,
        )


@dataclass(frozen=True)
class Manifest:
    """The edition manifest: its edition, base URL, fetch time and files (§5.2)."""

    edition: str
    base_url: str
    fetched_at: str
    files: tuple[ManifestEntry, ...]


@dataclass(frozen=True)
class FileFailure:
    """One file that could not be downloaded after the configured retries."""

    name: str
    part: str
    url: str
    error: str


@dataclass
class DownloadReport:
    """The outcome of one :func:`download_edition` run."""

    downloaded: list[str] = field(default_factory=list)
    reused: list[str] = field(default_factory=list)
    bytes_downloaded: int = 0
    failures: list[FileFailure] = field(default_factory=list)


def sha256_of(path: Path) -> str:
    """Return the hex SHA-256 of a file, read in chunks."""
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(CHUNK_BYTES), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def _content_length(response: httpx.Response) -> int | None:
    """Return the un-compressed ``Content-Length`` of a response, or ``None`` when not sent."""
    value = response.headers.get("content-length")
    return int(value) if value is not None else None


def load_manifest(edition_dir: Path) -> Manifest | None:
    """Return the manifest of an edition directory, or ``None`` when it is absent or unreadable.

    A corrupt manifest is treated as absent (the edition is downloaded again); the reason is logged.
    """
    path = edition_dir / MANIFEST_NAME
    if not path.is_file():
        return None
    try:
        data: object = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as exc:
        LOG.warning("manifest %s unreadable (%s); treating the edition as new", path, exc)
        return None
    if not isinstance(data, dict):
        return None
    edition = data.get("edition")
    base_url = data.get("base_url")
    fetched_at = data.get("fetched_at")
    files = data.get("files")
    if not isinstance(edition, str) or not isinstance(base_url, str):
        return None
    entries: list[ManifestEntry] = []
    if isinstance(files, list):
        for item in files:
            if isinstance(item, dict):
                try:
                    entries.append(ManifestEntry.from_json(item))
                except (KeyError, TypeError, ValueError) as exc:
                    LOG.warning("skipping a malformed manifest entry (%s)", exc)
    return Manifest(
        edition=edition,
        base_url=base_url,
        fetched_at=fetched_at if isinstance(fetched_at, str) else "",
        files=tuple(entries),
    )


def save_manifest(edition_dir: Path, manifest: Manifest) -> None:
    """Write ``manifest.json`` atomically (a temporary file then ``os.replace``)."""
    edition_dir.mkdir(parents=True, exist_ok=True)
    path = edition_dir / MANIFEST_NAME
    payload = {
        "edition": manifest.edition,
        "base_url": manifest.base_url,
        "fetched_at": manifest.fetched_at,
        "files": [entry.to_json() for entry in manifest.files],
    }
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _utc_now_iso() -> str:
    """Return the current UTC time as an ISO-8601 string."""
    return datetime.now(UTC).isoformat()


def _build_manifest(info: EditionInfo, entries: Mapping[str, ManifestEntry]) -> Manifest:
    """Return a :class:`Manifest` from the collected entries, sorted by ``rel_path``."""
    return Manifest(
        edition=info.edition,
        base_url=info.base_url,
        fetched_at=_utc_now_iso(),
        files=tuple(entries[key] for key in sorted(entries)),
    )


def _conditional_status(
    client: httpx.Client,
    remote: RemoteFile,
    entry: ManifestEntry,
    settings: SourceSettings,
    sleep: Callable[[float], None],
) -> int:
    """Send a conditional GET with the cached validators and return the status code."""
    headers = dict(REQUEST_HEADERS)
    if entry.etag:
        headers["If-None-Match"] = entry.etag
    elif entry.last_modified:
        headers["If-Modified-Since"] = entry.last_modified

    def do() -> int:
        response = client.get(remote.url, headers=headers)
        if response.status_code >= 400:
            response.raise_for_status()
        return response.status_code

    return with_retries(do, max_retries=settings.max_retries, sleep=sleep)


def _reuse_verdict(
    client: httpx.Client,
    remote: RemoteFile,
    dest: Path,
    entry: ManifestEntry | None,
    settings: SourceSettings,
    sleep: Callable[[float], None],
) -> bool:
    """Return True when the local file can be reused without downloading it again.

    A manifest hash that matches reuses without any network call; a hash mismatch (corrupt or stale
    local file) downloads again. Without a hash but with validators, a conditional GET that answers
    304 reuses; anything else downloads.
    """
    if entry is not None and entry.sha256:
        return sha256_of(dest) == entry.sha256
    if entry is not None and (entry.etag or entry.last_modified):
        return _conditional_status(client, remote, entry, settings, sleep) == 304
    return False


def _download_file(
    client: httpx.Client,
    remote: RemoteFile,
    dest: Path,
    settings: SourceSettings,
    sleep: Callable[[float], None],
) -> ManifestEntry:
    """Download one file through a ``.partial`` file, verify it and move it into place."""
    partial = dest.with_name(dest.name + ".partial")

    def do() -> tuple[int, str, str | None, str | None]:
        head = client.head(remote.url, headers=dict(REQUEST_HEADERS))
        head.raise_for_status()
        expected = _content_length(head)
        etag = head.headers.get("etag")
        last_modified = head.headers.get("last-modified")
        hasher = hashlib.sha256()
        size = 0
        with client.stream("GET", remote.url, headers=dict(REQUEST_HEADERS)) as response:
            response.raise_for_status()
            with partial.open("wb") as handle:
                for chunk in response.iter_bytes(CHUNK_BYTES):
                    handle.write(chunk)
                    hasher.update(chunk)
                    size += len(chunk)
        if expected is not None and size != expected:
            raise _Truncated(
                f"{remote.url}: received {size} bytes but Content-Length is {expected}"
            )
        os.replace(partial, dest)
        return size, hasher.hexdigest(), etag, last_modified

    try:
        size, digest, etag, last_modified = with_retries(
            do, max_retries=settings.max_retries, sleep=sleep
        )
    except _Truncated as exc:
        raise DownloadError(str(exc)) from exc
    except (httpx.TransportError, httpx.HTTPStatusError) as exc:
        raise DownloadError(f"{remote.url}: {exc}") from exc
    return ManifestEntry(
        name=remote.name,
        part=remote.part,
        rel_path=remote.rel_path,
        bytes=size,
        sha256=digest,
        etag=etag,
        last_modified=last_modified,
    )


def _fetch_one(
    client: httpx.Client,
    remote: RemoteFile,
    dest: Path,
    entry: ManifestEntry | None,
    force: bool,
    settings: SourceSettings,
    sleep: Callable[[float], None],
) -> tuple[str, ManifestEntry | None]:
    """Return ``("reused", None)`` or ``("downloaded", entry)``; raise :class:`DownloadError`."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not force and dest.is_file():
        if _reuse_verdict(client, remote, dest, entry, settings, sleep):
            return ("reused", None)
    return ("downloaded", _download_file(client, remote, dest, settings, sleep))


def download_edition(
    info: EditionInfo,
    xml_dir: Path,
    force: bool,
    progress: Callable[[int, int, str], None] | None = None,
    *,
    settings: SourceSettings,
    client: httpx.Client | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> DownloadReport:
    """Download every file of ``info`` into ``<xml_dir>/<edition>/`` and return the report.

    ``settings`` supplies the timeout, the retry budget and the concurrency; ``client`` is an
    ``httpx.Client`` the caller owns (one that follows redirects is built and closed when it is
    ``None``); ``sleep`` is injectable so retry backoff never blocks a test. Files are downloaded
    in parallel, each committed to the manifest before the next starts, so a re-run resumes. A file
    that fails after its retries is recorded in ``report.failures`` and the others still complete.
    ``progress`` runs outside the lock, so under concurrency its callbacks may be observed out of
    order; a caller that needs a strict sequence clamps ``done`` itself (the job runner does).
    """
    owns_client = client is None
    if client is None:
        client = httpx.Client(timeout=settings.timeout_seconds, follow_redirects=True)
    edition_dir = xml_dir / info.edition
    edition_dir.mkdir(parents=True, exist_ok=True)
    existing = load_manifest(edition_dir)
    entries: dict[str, ManifestEntry] = (
        {entry.rel_path: entry for entry in existing.files} if existing is not None else {}
    )
    lock = threading.Lock()
    report = DownloadReport()
    total = len(info.files)
    done = 0

    def work(remote: RemoteFile) -> None:
        nonlocal done
        dest = edition_dir / remote.rel_path
        try:
            verdict, entry = _fetch_one(
                client, remote, dest, entries.get(remote.rel_path), force, settings, sleep
            )
        except (DownloadError, httpx.HTTPError, OSError) as exc:
            LOG.error("download failed for %s: %s", remote.url, exc)
            with lock:
                report.failures.append(
                    FileFailure(name=remote.name, part=remote.part, url=remote.url, error=str(exc))
                )
                done += 1
                current = done
            if progress is not None:
                progress(current, total, remote.name)
            return
        with lock:
            if verdict == "downloaded" and entry is not None:
                entries[remote.rel_path] = entry
                save_manifest(edition_dir, _build_manifest(info, entries))
                report.downloaded.append(remote.name)
                report.bytes_downloaded += entry.bytes
            else:
                report.reused.append(remote.name)
            done += 1
            current = done
        if progress is not None:
            progress(current, total, remote.name)

    try:
        with ThreadPoolExecutor(max_workers=settings.concurrency) as pool:
            list(pool.map(work, info.files))
    finally:
        if owns_client and client is not None:
            client.close()
    with lock:
        save_manifest(edition_dir, _build_manifest(info, entries))
    LOG.info(
        "edition %s: %d downloaded, %d reused, %d failed, %d bytes",
        info.edition,
        len(report.downloaded),
        len(report.reused),
        len(report.failures),
        report.bytes_downloaded,
    )
    return report
