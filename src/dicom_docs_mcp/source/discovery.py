"""Discovery of the DICOM source edition (plan §5.1, §5.2, It10).

:func:`discover` reads the server directory listing and the ``part01`` subtitle to learn the
edition and the release-notes file name, and falls back to the static catalog in
:mod:`dicom_docs_mcp.constants` when the listing is unavailable. The listing parser is a pure
function so it can be tested against a saved sample without a network.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Final

import httpx

from dicom_docs_mcp.constants import PARTS, PartSpec
from dicom_docs_mcp.source._http import REQUEST_HEADERS
from dicom_docs_mcp.source.errors import EditionError

__all__ = [
    "SOURCE_CATALOG",
    "SOURCE_LISTING",
    "EditionInfo",
    "ParsedListing",
    "RemoteFile",
    "discover",
    "edition_key",
    "parse_listing",
    "parse_subtitle",
    "release_notes_names",
]

LOG = logging.getLogger("dicom_docs_mcp.source.discovery")

SOURCE_LISTING: Final = "listing"
"""The file list came from the server directory listing."""

SOURCE_CATALOG: Final = "catalog"
"""The file list came from the static catalog in :mod:`dicom_docs_mcp.constants`."""

_PART_FOLDER: Final = re.compile(r"^part(\d{2})$")
_LINK: Final = re.compile(r'<a\s+href="([^"]+)"\s*>([^<]+)</a>', re.IGNORECASE)
_RELEASE_NOTES_FILE: Final = re.compile(
    r'href="(?:[^"/]*/)*(releasenotes_[0-9a-z]+)\.xml"', re.IGNORECASE
)
_EDITION: Final = re.compile(r"(\d{4}[a-z])")
_SUBTITLE_TAG: Final = re.compile(r"<subtitle>(.*?)</subtitle>", re.IGNORECASE | re.DOTALL)
_SUBTITLE: Final = re.compile(r"^DICOM\s+PS3\.(\d+)\s+(\d{4}[a-z])\s+-\s+(.*)$")
_TAG: Final = re.compile(r"<[^>]+>")
_PART01_URL_SUFFIX: Final = "part01/part01.xml"
_RANGE: Final = "bytes=0-4096"


@dataclass(frozen=True)
class RemoteFile:
    """One source file to download: a part XML or the release notes."""

    name: str
    """File stem without the ``.xml`` suffix, e.g. ``part06`` or ``releasenotes_2026e``."""

    part: str
    """Canonical part id, e.g. ``PS3.06`` or ``RN``."""

    url: str
    """Absolute URL of the file below the source base URL."""

    rel_path: str
    """Path below the edition directory, e.g. ``part06/part06.xml`` (§5.2)."""

    bytes: int | None = None
    """Expected size in bytes when known; ``None`` until the downloader asks the server."""

    etag: str | None = None
    """Entity tag for a conditional GET, when known."""

    last_modified: str | None = None
    """Last-Modified value for a conditional GET, when known."""


@dataclass(frozen=True)
class EditionInfo:
    """Everything the downloader needs about one source edition."""

    edition: str
    """Edition code such as ``2026e``, taken from the ``part01`` subtitle."""

    base_url: str
    """Source base URL without a trailing slash."""

    files: tuple[RemoteFile, ...]
    """The parts and the release notes to download, in catalog order."""

    release_notes_file: str
    """File name of the release notes, e.g. ``releasenotes_2026e.xml``."""

    source: str
    """:data:`SOURCE_LISTING` or :data:`SOURCE_CATALOG`."""


@dataclass(frozen=True)
class ParsedListing:
    """The part folders and the release-notes directory found in a directory listing."""

    part_folders: tuple[str, ...]
    """Folder names such as ``part01`` that the listing links, in listing order."""

    release_notes_dir: bool
    """True when the listing links a ``releasenotes/`` directory."""


def parse_listing(text: str) -> ParsedListing:
    """Return the part folders and the release-notes directory linked in an Apache-style listing.

    Pure and offline: it reads the ``<a href>`` links of a saved directory index. The
    parent-directory link and any non-part entry are ignored.
    """
    folders: list[str] = []
    release_notes_dir = False
    for href, label in _LINK.findall(text):
        name = label.strip()
        if _PART_FOLDER.match(name):
            folders.append(name)
        elif name == "releasenotes" or href.rstrip("/").endswith("/releasenotes"):
            release_notes_dir = True
    return ParsedListing(tuple(folders), release_notes_dir)


def release_notes_names(listing: str) -> tuple[str, ...]:
    """Return the sorted ``releasenotes_<edition>.xml`` file names linked in a listing.

    Absolute links (``/medical/dicom/.../releasenotes_2026e.xml``) and bare file names are both
    accepted; duplicates collapse. The ``.xml`` suffix is part of every returned name.
    """
    bases = set(_RELEASE_NOTES_FILE.findall(listing))
    return tuple(sorted(f"{base}.xml" for base in bases))


def parse_subtitle(subtitle: str) -> tuple[str, str, str] | None:
    """``DICOM PS3.6 2026e - Data Dictionary`` → ``("6", "2026e", "Data Dictionary")``.

    Returns ``None`` when the text does not match the expected shape.
    """
    match = _SUBTITLE.match(subtitle.strip())
    if match is None:
        return None
    return match.group(1), match.group(2), match.group(3)


def edition_key(file_name: str) -> tuple[int, str]:
    """Sort key for ``releasenotes_<year><letter>.xml`` names, so the newest edition sorts last."""
    match = _EDITION.search(file_name)
    if match is None:
        return (0, "")
    code = match.group(1)
    return (int(code[:-1]), code[-1])


def _get_text(client: httpx.Client, url: str) -> str:
    """GET a small text resource and return its body; raises on a non-2xx status."""
    response = client.get(url, headers=dict(REQUEST_HEADERS))
    response.raise_for_status()
    return response.text


def _plain(text: str) -> str:
    """Strip markup tags and collapse whitespace, the plain-text form of a DocBook element."""
    return " ".join(_TAG.sub("", text).split())


def _subtitle_of(client: httpx.Client, url: str, *, ranged: bool) -> str | None:
    """Return the ``part01`` subtitle text, or ``None`` when it cannot be read.

    With ``ranged`` a ``Range: bytes=0-4096`` request asks for the head of the file, where the
    subtitle lives; a server that ignores the range (200) or refuses it (416) yields ``None`` so the
    caller can fall back to a full GET.
    """
    headers = dict(REQUEST_HEADERS)
    if ranged:
        headers["Range"] = _RANGE
    try:
        response = client.get(url, headers=headers)
    except httpx.HTTPError:
        return None
    if response.status_code >= 400:
        return None
    match = _SUBTITLE_TAG.search(response.text)
    return _plain(match.group(1)) if match is not None else None


def _edition_from_part01(client: httpx.Client, base_url: str) -> str:
    """Return the edition from the ``part01`` subtitle, trying a ranged GET before a full one."""
    url = f"{base_url}/{_PART01_URL_SUFFIX}"
    for ranged in (True, False):
        subtitle = _subtitle_of(client, url, ranged=ranged)
        if subtitle is None:
            continue
        parsed = parse_subtitle(subtitle)
        if parsed is not None:
            return parsed[1]
    raise EditionError(f"cannot determine the edition: the part01 subtitle is unusable at {url}")


def _release_notes_file(
    client: httpx.Client, base_url: str, edition: str, listing: ParsedListing
) -> str:
    """Return the release-notes file name, read from the ``releasenotes/`` listing when possible.

    Without a usable listing the name is derived from the edition as ``releasenotes_<edition>.xml``.
    """
    if listing.release_notes_dir:
        try:
            names = release_notes_names(_get_text(client, f"{base_url}/releasenotes/"))
        except (httpx.HTTPError, EditionError) as exc:
            LOG.warning("releasenotes listing unavailable (%s); deriving the file name", exc)
        else:
            if names:
                exact = f"releasenotes_{edition}.xml"
                if exact in names:
                    return exact
                return max(names, key=edition_key)
    return f"releasenotes_{edition}.xml"


def _catalog_file(base_url: str, spec: PartSpec, release_notes_file: str) -> RemoteFile:
    """Return the :class:`RemoteFile` of one catalog part or of the release notes."""
    if spec.number is None:
        rel_path = f"{spec.folder}/{release_notes_file}"
        name = release_notes_file.removesuffix(".xml")
    else:
        rel_path = f"{spec.folder}/{spec.folder}.xml"
        name = spec.folder
    return RemoteFile(name=name, part=spec.id, url=f"{base_url}/{rel_path}", rel_path=rel_path)


def _build_files(
    base_url: str, release_notes_file: str, listing: ParsedListing, source: str
) -> tuple[RemoteFile, ...]:
    """Return the files to download from the static catalog, warning when the listing disagrees."""
    files = tuple(_catalog_file(base_url, spec, release_notes_file) for spec in PARTS)
    if source == SOURCE_LISTING:
        catalog_folders = {spec.folder for spec in PARTS if spec.number is not None}
        listed = set(listing.part_folders)
        missing = catalog_folders - listed
        unknown = listed - catalog_folders
        if missing:
            LOG.warning("catalog parts absent from the listing: %s", ", ".join(sorted(missing)))
        if unknown:
            LOG.warning("listing folders not in the catalog: %s", ", ".join(sorted(unknown)))
    return files


def _warn_mixed_editions(release_notes_file: str, edition: str) -> None:
    """Warn when the release-notes file name and the part01 subtitle disagree on the edition."""
    match = _EDITION.search(release_notes_file)
    if match is not None and match.group(1) != edition:
        LOG.warning(
            "mixed editions: part01 subtitle says %s but the release notes are %s",
            edition,
            release_notes_file,
        )


def discover(base_url: str, client: httpx.Client) -> EditionInfo:
    """Return the :class:`EditionInfo` of the source at ``base_url``.

    The edition comes from the ``part01`` subtitle (a ranged GET first, a full GET as fallback); the
    file list comes from the directory listing when it is available and from the static catalog
    otherwise. A network or parse failure of the listing never raises: it falls back to the catalog.
    Only when the edition itself cannot be determined does :class:`EditionError` propagate.
    """
    base = base_url.rstrip("/")
    listing_text: str | None = None
    try:
        listing_text = _get_text(client, f"{base}/")
    except httpx.HTTPError as exc:
        LOG.warning("directory listing unavailable (%s); using the static catalog", exc)
    listing = parse_listing(listing_text) if listing_text is not None else ParsedListing((), False)
    source = SOURCE_LISTING if listing_text is not None else SOURCE_CATALOG
    edition = _edition_from_part01(client, base)
    release_notes_file = _release_notes_file(client, base, edition, listing)
    _warn_mixed_editions(release_notes_file, edition)
    files = _build_files(base, release_notes_file, listing, source)
    LOG.info("edition %s discovered from the %s (%d files)", edition, source, len(files))
    return EditionInfo(
        edition=edition,
        base_url=base,
        files=files,
        release_notes_file=release_notes_file,
        source=source,
    )
