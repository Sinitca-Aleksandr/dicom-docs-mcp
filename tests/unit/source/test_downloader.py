"""Unit tests of the It10 resumable downloader (plan §5.2, §5.3): fresh download, reuse by hash,
corrupt re-download, 304 reuse, truncation retry, per-file failure isolation, request headers
and the atomic manifest. Every body below is invented."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Final

import httpx
import respx

from dicom_docs_mcp.config import SourceSettings
from dicom_docs_mcp.source.discovery import EditionInfo, RemoteFile
from dicom_docs_mcp.source.downloader import (
    MANIFEST_NAME,
    Manifest,
    ManifestEntry,
    download_edition,
    load_manifest,
    save_manifest,
    sha256_of,
)

BASE_URL: Final = "https://source.test/docbook"
EDITION: Final = "2026e"
BODY: Final = b"<book>invented part</book>"


def _settings(**overrides: object) -> SourceSettings:
    """Return source settings with a small retry budget and concurrency for tests."""
    values: dict[str, object] = {"timeout_seconds": 5, "max_retries": 2, "concurrency": 2}
    values.update(overrides)
    return SourceSettings(**values)  # type: ignore[arg-type]


def _remote(name: str, part: str, rel_path: str) -> RemoteFile:
    """Return a :class:`RemoteFile` below :data:`BASE_URL`."""
    return RemoteFile(name=name, part=part, url=f"{BASE_URL}/{rel_path}", rel_path=rel_path)


def _info(*files: RemoteFile) -> EditionInfo:
    """Return an :class:`EditionInfo` over the given files."""
    return EditionInfo(
        edition=EDITION,
        base_url=BASE_URL,
        files=files,
        release_notes_file="releasenotes_2026e.xml",
        source="listing",
    )


def _mock_download(
    respx_mock: respx.MockRouter,
    remote: RemoteFile,
    body: bytes,
    *,
    announced: int | None = None,
    etag: str | None = None,
    last_modified: str | None = None,
    head_status: int = 200,
) -> tuple[respx.Route, respx.Route]:
    """Mock the HEAD and GET of one file; return the two routes for call assertions."""
    headers: dict[str, str] = {}
    if head_status == 200:
        headers["Content-Length"] = str(len(body) if announced is None else announced)
        if etag is not None:
            headers["ETag"] = etag
        if last_modified is not None:
            headers["Last-Modified"] = last_modified
    head = respx_mock.head(remote.url).mock(
        return_value=httpx.Response(head_status, headers=headers)
    )
    get = respx_mock.get(remote.url).mock(return_value=httpx.Response(200, content=body))
    return head, get


def _seed(
    tmp_path: Path,
    remote: RemoteFile,
    body: bytes,
    *,
    sha256: str | None,
    etag: str | None = None,
    last_modified: str | None = None,
) -> Path:
    """Write a local file and a manifest entry for it; return the file path."""
    edition_dir = tmp_path / EDITION
    dest = edition_dir / remote.rel_path
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(body)
    entry = ManifestEntry(
        name=remote.name,
        part=remote.part,
        rel_path=remote.rel_path,
        bytes=len(body),
        sha256=sha256,
        etag=etag,
        last_modified=last_modified,
    )
    save_manifest(
        edition_dir,
        Manifest(
            edition=EDITION,
            base_url=BASE_URL,
            fetched_at="2026-01-01T00:00:00+00:00",
            files=(entry,),
        ),
    )
    return dest


def _digest(body: bytes) -> str:
    """Return the hex SHA-256 of ``body``."""
    return hashlib.sha256(body).hexdigest()


# --------------------------------------------------------------------------- helpers


def test_sha256_of(tmp_path: Path) -> None:
    """``sha256_of`` hashes a file in chunks."""
    path = tmp_path / "x.bin"
    path.write_bytes(BODY)
    assert sha256_of(path) == _digest(BODY)


def test_manifest_round_trip(tmp_path: Path) -> None:
    """A saved manifest loads back with every field."""
    edition_dir = tmp_path / EDITION
    entry = ManifestEntry(
        name="part06",
        part="PS3.06",
        rel_path="part06/part06.xml",
        bytes=3,
        sha256="ab",
        etag='"e"',
    )
    save_manifest(edition_dir, Manifest(EDITION, BASE_URL, "2026-01-01T00:00:00+00:00", (entry,)))
    loaded = load_manifest(edition_dir)
    assert loaded is not None
    assert loaded.edition == EDITION
    assert loaded.files == (entry,)


def test_load_manifest_missing_and_corrupt(tmp_path: Path) -> None:
    """A missing or corrupt manifest loads as ``None`` without raising."""
    assert load_manifest(tmp_path / "nope") is None
    edition_dir = tmp_path / EDITION
    edition_dir.mkdir()
    (edition_dir / MANIFEST_NAME).write_text("{not json", encoding="utf-8")
    assert load_manifest(edition_dir) is None


# --------------------------------------------------------------------------- download paths


def test_download_fresh(respx_mock: respx.MockRouter, tmp_path: Path) -> None:
    """Two files are downloaded, verified, written and recorded in the manifest."""
    a = _remote("part06", "PS3.06", "part06/part06.xml")
    b = _remote("part01", "PS3.01", "part01/part01.xml")
    _mock_download(respx_mock, a, BODY)
    _mock_download(respx_mock, b, BODY)
    report = download_edition(_info(a, b), tmp_path, False, settings=_settings())
    assert sorted(report.downloaded) == ["part01", "part06"]
    assert report.reused == []
    assert report.failures == []
    assert report.bytes_downloaded == 2 * len(BODY)
    assert (tmp_path / EDITION / "part06" / "part06.xml").read_bytes() == BODY
    manifest = load_manifest(tmp_path / EDITION)
    assert manifest is not None
    assert {entry.rel_path for entry in manifest.files} == {
        "part06/part06.xml",
        "part01/part01.xml",
    }
    assert all(entry.sha256 == _digest(BODY) for entry in manifest.files)


def test_download_reuses_by_hash_without_network(
    respx_mock: respx.MockRouter, tmp_path: Path
) -> None:
    """A local file whose hash matches the manifest is reused with no request at all."""
    remote = _remote("part06", "PS3.06", "part06/part06.xml")
    _seed(tmp_path, remote, BODY, sha256=_digest(BODY))
    head, get = _mock_download(respx_mock, remote, BODY)
    report = download_edition(_info(remote), tmp_path, False, settings=_settings())
    assert report.reused == ["part06"]
    assert report.downloaded == []
    assert head.calls.call_count == 0
    assert get.calls.call_count == 0


def test_download_corrupt_local_is_redownloaded(
    respx_mock: respx.MockRouter, tmp_path: Path
) -> None:
    """A local file whose hash differs from the manifest is downloaded again."""
    remote = _remote("part06", "PS3.06", "part06/part06.xml")
    _seed(tmp_path, remote, b"corrupt", sha256=_digest(BODY))
    _mock_download(respx_mock, remote, BODY)
    report = download_edition(_info(remote), tmp_path, False, settings=_settings())
    assert report.downloaded == ["part06"]
    assert (tmp_path / EDITION / "part06" / "part06.xml").read_bytes() == BODY


def test_download_304_reuses(respx_mock: respx.MockRouter, tmp_path: Path) -> None:
    """Without a digest but with an ETag, a conditional GET that answers 304 reuses the file."""
    remote = _remote("part06", "PS3.06", "part06/part06.xml")
    _seed(tmp_path, remote, BODY, sha256=None, etag='"v1"')
    respx_mock.get(remote.url).mock(return_value=httpx.Response(304))
    report = download_edition(_info(remote), tmp_path, False, settings=_settings())
    assert report.reused == ["part06"]
    assert report.downloaded == []


def test_download_200_after_conditional_get_redownloads(
    respx_mock: respx.MockRouter, tmp_path: Path
) -> None:
    """A conditional GET that answers 200 (the file changed) downloads again."""
    remote = _remote("part06", "PS3.06", "part06/part06.xml")
    _seed(tmp_path, remote, b"old", sha256=None, etag='"v1"')
    respx_mock.get(remote.url).mock(
        side_effect=[httpx.Response(200), httpx.Response(200, content=BODY)]
    )
    respx_mock.head(remote.url).mock(
        return_value=httpx.Response(200, headers={"Content-Length": str(len(BODY))})
    )
    report = download_edition(_info(remote), tmp_path, False, settings=_settings())
    assert report.downloaded == ["part06"]


def test_download_truncated_body_retries_then_fails(
    respx_mock: respx.MockRouter, tmp_path: Path
) -> None:
    """A body shorter than the announced Content-Length is retried, then reported as a failure."""
    remote = _remote("part06", "PS3.06", "part06/part06.xml")
    head, get = _mock_download(respx_mock, remote, b"short", announced=len(BODY) + 50)
    report = download_edition(_info(remote), tmp_path, False, settings=_settings(max_retries=2))
    assert report.downloaded == []
    assert len(report.failures) == 1
    assert report.failures[0].part == "PS3.06"
    assert get.calls.call_count == 3  # one attempt plus two retries


def test_download_one_404_isolated(respx_mock: respx.MockRouter, tmp_path: Path) -> None:
    """One file answering 404 is recorded as a failure while the others still download."""
    good = _remote("part06", "PS3.06", "part06/part06.xml")
    bad = _remote("part01", "PS3.01", "part01/part01.xml")
    _mock_download(respx_mock, good, BODY)
    respx_mock.head(bad.url).mock(return_value=httpx.Response(404))
    respx_mock.get(bad.url).mock(return_value=httpx.Response(404))
    report = download_edition(_info(good, bad), tmp_path, False, settings=_settings(max_retries=0))
    assert report.downloaded == ["part06"]
    assert len(report.failures) == 1
    assert report.failures[0].part == "PS3.01"


def test_download_force_redownloads(respx_mock: respx.MockRouter, tmp_path: Path) -> None:
    """``force`` re-downloads even when the local hash matches."""
    remote = _remote("part06", "PS3.06", "part06/part06.xml")
    _seed(tmp_path, remote, BODY, sha256=_digest(BODY))
    _mock_download(respx_mock, remote, BODY)
    report = download_edition(_info(remote), tmp_path, True, settings=_settings())
    assert report.downloaded == ["part06"]
    assert report.reused == []


def test_download_sends_identity_encoding(respx_mock: respx.MockRouter, tmp_path: Path) -> None:
    """Every download request (HEAD and GET) carries identity encoding and the no-cache headers."""
    remote = _remote("part06", "PS3.06", "part06/part06.xml")
    captured: list[dict[str, str]] = []

    def side(request: httpx.Request) -> httpx.Response:
        captured.append({key.lower(): value for key, value in request.headers.items()})
        return httpx.Response(200, content=BODY)

    respx_mock.head(remote.url).mock(side_effect=side)
    respx_mock.get(remote.url).mock(side_effect=side)
    download_edition(_info(remote), tmp_path, False, settings=_settings())
    assert len(captured) == 2, "the HEAD and the GET were not both requested"
    assert all(entry.get("accept-encoding") == "identity" for entry in captured)
    assert all(entry.get("cache-control") == "no-cache" for entry in captured)
    assert all(entry.get("pragma") == "no-cache" for entry in captured)


def test_download_retries_server_error_then_succeeds(
    respx_mock: respx.MockRouter, tmp_path: Path
) -> None:
    """A 503 is retried with a jittered backoff; the second attempt downloads the file."""
    remote = _remote("part06", "PS3.06", "part06/part06.xml")
    respx_mock.head(remote.url).mock(
        side_effect=[
            httpx.Response(503),
            httpx.Response(200, headers={"Content-Length": str(len(BODY))}),
        ]
    )
    respx_mock.get(remote.url).mock(return_value=httpx.Response(200, content=BODY))
    sleeps: list[float] = []
    report = download_edition(
        _info(remote), tmp_path, False, settings=_settings(max_retries=2), sleep=sleeps.append
    )
    assert report.downloaded == ["part06"]
    assert report.failures == []
    assert len(sleeps) == 1
    assert 0.5 <= sleeps[0] <= 1.0  # the jittered first backoff of one second


def test_download_honours_retry_after(respx_mock: respx.MockRouter, tmp_path: Path) -> None:
    """A 429 with ``Retry-After`` sleeps exactly the announced delay before the retry."""
    remote = _remote("part06", "PS3.06", "part06/part06.xml")
    respx_mock.head(remote.url).mock(
        side_effect=[
            httpx.Response(429, headers={"Retry-After": "7"}),
            httpx.Response(200, headers={"Content-Length": str(len(BODY))}),
        ]
    )
    respx_mock.get(remote.url).mock(return_value=httpx.Response(200, content=BODY))
    sleeps: list[float] = []
    report = download_edition(
        _info(remote), tmp_path, False, settings=_settings(), sleep=sleeps.append
    )
    assert report.downloaded == ["part06"]
    assert sleeps == [7.0]


def test_download_progress_is_monotonic(respx_mock: respx.MockRouter, tmp_path: Path) -> None:
    """The progress callback reports a monotonic ``done`` up to ``total``."""
    a = _remote("part06", "PS3.06", "part06/part06.xml")
    b = _remote("part01", "PS3.01", "part01/part01.xml")
    _mock_download(respx_mock, a, BODY)
    _mock_download(respx_mock, b, BODY)
    seen: list[int] = []
    download_edition(
        _info(a, b),
        tmp_path,
        False,
        progress=lambda done, total, _msg: seen.append(done),
        settings=_settings(),
    )
    assert sorted(seen) == [1, 2]


def test_download_leaves_no_partial(respx_mock: respx.MockRouter, tmp_path: Path) -> None:
    """A successful download leaves no ``.partial`` file behind."""
    remote = _remote("part06", "PS3.06", "part06/part06.xml")
    _mock_download(respx_mock, remote, BODY)
    download_edition(_info(remote), tmp_path, False, settings=_settings())
    edition_dir = tmp_path / EDITION
    assert not list(edition_dir.rglob("*.partial"))
    assert (edition_dir / "part06" / "part06.xml").is_file()


def test_download_manifest_is_valid_json(respx_mock: respx.MockRouter, tmp_path: Path) -> None:
    """The manifest on disk is valid JSON with the §5.2 shape."""
    remote = _remote("part06", "PS3.06", "part06/part06.xml")
    _mock_download(respx_mock, remote, BODY)
    download_edition(_info(remote), tmp_path, False, settings=_settings())
    data = json.loads((tmp_path / EDITION / MANIFEST_NAME).read_text(encoding="utf-8"))
    assert data["edition"] == EDITION
    assert data["base_url"] == BASE_URL
    assert isinstance(data["fetched_at"], str)
    assert data["files"][0]["rel_path"] == "part06/part06.xml"
    assert data["files"][0]["sha256"] == _digest(BODY)


def test_download_conditional_get_sends_etag(respx_mock: respx.MockRouter, tmp_path: Path) -> None:
    """Without a digest but with an ETag, the conditional GET sends ``If-None-Match``."""
    remote = _remote("part06", "PS3.06", "part06/part06.xml")
    _seed(tmp_path, remote, BODY, sha256=None, etag='"v1"')
    captured: list[dict[str, str]] = []

    def side(request: httpx.Request) -> httpx.Response:
        captured.append({key.lower(): value for key, value in request.headers.items()})
        return httpx.Response(304)

    respx_mock.get(remote.url).mock(side_effect=side)
    report = download_edition(_info(remote), tmp_path, False, settings=_settings())
    assert report.reused == ["part06"]
    assert captured and captured[0].get("if-none-match") == '"v1"'


def test_download_conditional_get_sends_last_modified(
    respx_mock: respx.MockRouter, tmp_path: Path
) -> None:
    """Without a digest and ETag but with Last-Modified, the conditional GET sends it."""
    remote = _remote("part06", "PS3.06", "part06/part06.xml")
    _seed(tmp_path, remote, BODY, sha256=None, last_modified="Wed, 21 Oct 2026 02:46:00 GMT")
    captured: list[dict[str, str]] = []

    def side(request: httpx.Request) -> httpx.Response:
        captured.append({key.lower(): value for key, value in request.headers.items()})
        return httpx.Response(304)

    respx_mock.get(remote.url).mock(side_effect=side)
    report = download_edition(_info(remote), tmp_path, False, settings=_settings())
    assert report.reused == ["part06"]
    assert captured and captured[0].get("if-modified-since") == "Wed, 21 Oct 2026 02:46:00 GMT"


def test_download_does_not_close_a_caller_client(
    respx_mock: respx.MockRouter, tmp_path: Path
) -> None:
    """A client the caller passes is left open; only an internally built one is closed."""
    remote = _remote("part06", "PS3.06", "part06/part06.xml")
    _mock_download(respx_mock, remote, BODY)
    client = httpx.Client()
    try:
        download_edition(_info(remote), tmp_path, False, settings=_settings(), client=client)
        assert not client.is_closed
    finally:
        client.close()


def test_download_skips_malformed_manifest_entries(
    respx_mock: respx.MockRouter, tmp_path: Path
) -> None:
    """A manifest entry without ``bytes`` is skipped: its file downloads while a good one reuses."""
    good = _remote("part01", "PS3.01", "part01/part01.xml")
    bad = _remote("part06", "PS3.06", "part06/part06.xml")
    edition_dir = tmp_path / EDITION
    edition_dir.mkdir(parents=True)
    for remote in (good, bad):
        dest = edition_dir / remote.rel_path
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(BODY)
    good_entry = ManifestEntry(
        name=good.name,
        part=good.part,
        rel_path=good.rel_path,
        bytes=len(BODY),
        sha256=_digest(BODY),
    )
    payload = {
        "edition": EDITION,
        "base_url": BASE_URL,
        "fetched_at": "2026-01-01T00:00:00+00:00",
        "files": [
            good_entry.to_json(),
            {"name": "part06", "part": "PS3.06", "rel_path": "part06/part06.xml", "sha256": "x"},
        ],
    }
    (edition_dir / MANIFEST_NAME).write_text(json.dumps(payload), encoding="utf-8")
    _mock_download(respx_mock, bad, BODY)
    report = download_edition(_info(good, bad), tmp_path, False, settings=_settings())
    assert report.reused == ["part01"]
    assert report.downloaded == ["part06"]
