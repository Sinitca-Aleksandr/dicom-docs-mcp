"""Modality and IOD scopes of a built index (plan §5.9; iteration It12).

:func:`load_iod_modalities` reads the curated ``resources/iod_modalities.yaml`` shipped inside
the package; :func:`compute_scopes` runs in the finalize stage of the build pipeline and fills
``iods.mapped`` / ``iods.is_generic``, ``iod_modalities``, ``chunks.is_generic``,
``chunk_iods`` and ``chunk_modalities`` from the rules of §5.9. An IOD whose name is missing
from the mapping file becomes generic (``mapped = 0``, ``is_generic = 1``), raises a build
warning and is reported, so the search never silently loses it before It16 completes the
mapping. An IOD mapped to an empty code list (``[]``) is modality-agnostic: it stays mapped
(``mapped = 1``, never reported as unmapped) but becomes generic (``is_generic = 1``), so its
chunks survive modality filters and drop only under ``include_generic = false``. The mapping
file holds IOD names and Modality code values only — never standard text (the data rule of
``AGENTS.md``).
"""

from __future__ import annotations

import importlib.resources
import logging
import re
import sqlite3
from dataclasses import dataclass
from typing import Final

from dicom_docs_mcp.docbook.records import WarningRecord
from dicom_docs_mcp.domain.modalities import MODALITIES
from dicom_docs_mcp.index.schema import DB_FILE_NAME
from dicom_docs_mcp.index.writer import IndexWriter

__all__ = ["ScopeReport", "compute_scopes", "load_iod_modalities"]

logger: Final = logging.getLogger("dicom_docs_mcp.index.scopes")

_RESOURCE_NAME: Final = "iod_modalities.yaml"
"""Name of the curated IOD → modality mapping inside :mod:`dicom_docs_mcp.resources`."""

_UNSCOPED_KINDS: Final[frozenset[str]] = frozenset(
    {"registry_entry", "uid_entry", "code_group", "code"}
)
"""Chunk kinds whose scope is always empty (plan §5.9); every other kind walks the sections.

The scoped section roles are ``iod``, ``module``, ``macro`` and ``sop_class_group``; a
``context_group`` section and a section without a role do not bound the walk.
"""

_LINE: Final[re.Pattern[str]] = re.compile(r"^\[(?P<codes>[A-Za-z0-9,\s]*)\]\s*(?P<comment>#.*)?$")
"""The ``[CODE, CODE]`` value of a mapping line, with an optional trailing comment."""


@dataclass(frozen=True, slots=True)
class ScopeReport:
    """What :func:`compute_scopes` computed over the staging index."""

    chunks: int
    """Number of chunks whose scope was computed."""

    generic_chunks: int
    """Chunks whose scope is empty or holds a generic (unmapped or modality-agnostic) IOD."""

    mapped_iods: int
    """IODs whose name is present in the mapping file."""

    unmapped_iods: tuple[str, ...]
    """Sorted names of the IODs missing from the mapping file, for ``get_status``."""


def load_iod_modalities() -> dict[str, tuple[str, ...]]:
    """Return the curated IOD name → Modality code mapping of the packaged resource.

    The file uses one restricted line per IOD, ``Name: [CODE, CODE]`` (an empty list marks a
    modality-agnostic IOD); blank and ``#`` comment lines are skipped. A malformed line, a
    duplicate name or a code outside :data:`~dicom_docs_mcp.domain.modalities.MODALITIES`
    raises ``ValueError`` naming the line — the resource ships with the package, so a failure
    here is a packaging bug, not user input.
    """
    reference = importlib.resources.files("dicom_docs_mcp.resources").joinpath(_RESOURCE_NAME)
    with importlib.resources.as_file(reference) as path:
        text = path.read_text(encoding="utf-8")
    mapping: dict[str, tuple[str, ...]] = {}
    for lineno, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        name, separator, rest = line.partition(":")
        name = name.strip()
        if not separator or not name:
            raise ValueError(
                f"{_RESOURCE_NAME} line {lineno}: expected 'Name: [CODE, ...]', got {line!r}"
            )
        match = _LINE.match(rest.strip())
        if match is None:
            raise ValueError(
                f"{_RESOURCE_NAME} line {lineno}: expected '[CODE, ...]', got {rest.strip()!r}"
            )
        codes = tuple(code.strip() for code in match.group("codes").split(",") if code.strip())
        unknown = sorted(code for code in codes if code not in MODALITIES)
        if unknown:
            raise ValueError(
                f"{_RESOURCE_NAME} line {lineno}: unknown modality code(s) {', '.join(unknown)} "
                f"for IOD {name!r}; the known codes are in list_catalog(kind='modalities')"
            )
        if name in mapping:
            raise ValueError(f"{_RESOURCE_NAME} line {lineno}: IOD {name!r} is mapped twice")
        mapping[name] = codes
    return mapping


def _macro_includers(
    macro_rows: list[tuple[int, str, str]], include_rows: list[tuple[str, int, int]]
) -> dict[int, tuple[int, ...]]:
    """Return ``macro_id -> module_ids`` for every macro, transitively through ``includes``.

    A module includes a macro; a macro may include further macros (``parent_kind`` ``"macro"``),
    so the modules of a macro chunk are every module that includes the macro or any macro that
    transitively includes it. The walk keeps a visited set, so an include cycle terminates.
    """
    parents_of: dict[int, list[tuple[str, int]]] = {}
    for parent_kind, parent_id, macro_id in include_rows:
        parents_of.setdefault(macro_id, []).append((parent_kind, parent_id))
    includers: dict[int, tuple[int, ...]] = {}
    for macro_id, _part, _section_id in macro_rows:
        modules: list[int] = []
        seen_modules: set[int] = set()
        seen_macros: set[int] = {macro_id}
        stack = [macro_id]
        while stack:
            current = stack.pop()
            for parent_kind, parent_id in parents_of.get(current, ()):
                if parent_kind == "module":
                    if parent_id not in seen_modules:
                        seen_modules.add(parent_id)
                        modules.append(parent_id)
                elif parent_kind == "macro" and parent_id not in seen_macros:
                    seen_macros.add(parent_id)
                    stack.append(parent_id)
        includers[macro_id] = tuple(modules)
    return includers


def compute_scopes(writer: IndexWriter) -> ScopeReport:
    """Compute and store the modality scopes of the staging index behind ``writer`` (plan §5.9).

    Runs in the finalize stage: the writer's own connection is idle between pipeline steps, so
    this opens one connection to the staging ``index.db``, computes every scope in memory,
    writes all rows in a single transaction, closes the connection and only then records the
    unmapped-IOD warnings through the writer. Idempotent: a resumed finalize recomputes the
    same rows (``INSERT OR IGNORE`` and plain ``UPDATE``).
    """
    mapping = load_iod_modalities()
    db_path = writer.vectors.path.parent / DB_FILE_NAME
    conn = sqlite3.connect(db_path)
    try:
        report, warnings = _compute_and_write(conn, mapping)
    finally:
        conn.close()
    for part, section_id, name in warnings:
        writer.insert_warning(
            WarningRecord(
                part=part,
                section_id=section_id,
                message=(
                    f"IOD {name!r} is missing from resources/iod_modalities.yaml; its chunks are "
                    "generic (no modality scope) until the mapping is completed"
                ),
            )
        )
    logger.info(
        "scoped %d chunks (%d generic); %d IODs mapped, %d unmapped",
        report.chunks,
        report.generic_chunks,
        report.mapped_iods,
        len(report.unmapped_iods),
    )
    return report


def _compute_and_write(
    conn: sqlite3.Connection, mapping: dict[str, tuple[str, ...]]
) -> tuple[ScopeReport, list[tuple[str, str, str]]]:
    """Compute every scope over ``conn`` and write it back in one transaction.

    Returns the report and the ``(part, section_id, name)`` of every unmapped IOD, which the
    caller records as build warnings through the writer.
    """
    iod_rows = conn.execute("SELECT iod_id, name, part, section_id FROM iods").fetchall()
    section_rows = conn.execute("SELECT part, section_id, parent_id, role FROM sections").fetchall()
    chunk_rows = conn.execute("SELECT chunk_id, part, section_id, kind FROM chunks").fetchall()
    module_rows = conn.execute("SELECT module_id, part, section_id FROM modules").fetchall()
    macro_rows = conn.execute("SELECT macro_id, part, section_id FROM macros").fetchall()
    iod_module_rows = conn.execute("SELECT iod_id, module_id FROM iod_modules").fetchall()
    include_rows = conn.execute("SELECT parent_kind, parent_id, macro_id FROM includes").fetchall()
    sop_rows = conn.execute(
        "SELECT iod_id, part, section_id FROM sop_classes WHERE iod_id IS NOT NULL"
    ).fetchall()

    section_index: dict[tuple[str, str], tuple[str | None, str]] = {
        (part, section_id): (parent_id, role) for part, section_id, parent_id, role in section_rows
    }
    iods_by_section: dict[tuple[str, str], list[int]] = {}
    for iod_id, _name, part, section_id in iod_rows:
        iods_by_section.setdefault((part, section_id), []).append(iod_id)
    module_by_section: dict[tuple[str, str], int] = {
        (part, section_id): module_id for module_id, part, section_id in module_rows
    }
    macro_by_section: dict[tuple[str, str], int] = {
        (part, section_id): macro_id for macro_id, part, section_id in macro_rows
    }
    iods_of_module: dict[int, list[int]] = {}
    for iod_id, module_id in iod_module_rows:
        iods_of_module.setdefault(module_id, []).append(iod_id)
    sop_iods_by_section: dict[tuple[str, str], list[int]] = {}
    for iod_id, part, section_id in sop_rows:
        sop_iods_by_section.setdefault((part, section_id), []).append(iod_id)
    includers_of_macro = _macro_includers(macro_rows, include_rows)

    generic_iods: set[int] = set()
    iod_modality_rows: list[tuple[int, str]] = []
    iod_status_rows: list[tuple[int, int, int]] = []
    warnings: list[tuple[str, str, str]] = []
    for iod_id, name, part, section_id in iod_rows:
        codes = mapping.get(name)
        if codes is None:
            generic_iods.add(iod_id)
            iod_status_rows.append((0, 1, iod_id))
            warnings.append((part, section_id, name))
        elif not codes:
            generic_iods.add(iod_id)
            iod_status_rows.append((1, 1, iod_id))
        else:
            iod_status_rows.append((1, 0, iod_id))
            iod_modality_rows.extend((iod_id, code) for code in codes)

    scope_cache: dict[tuple[str, str], frozenset[int]] = {}

    def scope_of(part: str, section_id: str) -> frozenset[int]:
        """Return the IOD ids bounding ``section_id``: the nearest scoped ancestor decides."""
        key = (part, section_id)
        cached = scope_cache.get(key)
        if cached is not None:
            return cached
        scope: set[int] = set()
        current: str | None = section_id
        visited: set[str] = set()
        while current and current not in visited:
            visited.add(current)
            entry = section_index.get((part, current))
            if entry is None:
                break
            parent_id, role = entry
            if role == "iod":
                scope.update(iods_by_section.get((part, current), ()))
                break
            if role == "module":
                module_id = module_by_section.get((part, current))
                if module_id is not None:
                    scope.update(iods_of_module.get(module_id, ()))
                break
            if role == "macro":
                macro_id = macro_by_section.get((part, current))
                if macro_id is not None:
                    for included in includers_of_macro.get(macro_id, ()):
                        scope.update(iods_of_module.get(included, ()))
                break
            if role == "sop_class_group":
                scope.update(sop_iods_by_section.get((part, current), ()))
                break
            current = parent_id
        result = frozenset(scope)
        scope_cache[key] = result
        return result

    iod_modalities_by_iod: dict[int, list[str]] = {}
    for iod_id, code in iod_modality_rows:
        iod_modalities_by_iod.setdefault(iod_id, []).append(code)

    status_cache: dict[frozenset[int], tuple[int, tuple[str, ...]]] = {}

    def status_of(scope: frozenset[int]) -> tuple[int, tuple[str, ...]]:
        """Return ``(is_generic, modalities)`` of a scope: generic when empty or generic-bound."""
        cached = status_cache.get(scope)
        if cached is not None:
            return cached
        is_generic = 1 if not scope or any(iod_id in generic_iods for iod_id in scope) else 0
        modalities: set[str] = set()
        for iod_id in scope:
            if iod_id not in generic_iods:
                modalities.update(iod_modalities_by_iod.get(iod_id, ()))
        result = (is_generic, tuple(sorted(modalities)))
        status_cache[scope] = result
        return result

    chunk_updates: list[tuple[int, int]] = []
    chunk_iod_links: list[tuple[int, int]] = []
    chunk_modality_links: list[tuple[int, str]] = []
    generic_chunks = 0
    for chunk_id, part, section_id, kind in chunk_rows:
        scope = frozenset() if kind in _UNSCOPED_KINDS else scope_of(part, section_id)
        is_generic, modalities = status_of(scope)
        generic_chunks += is_generic
        chunk_updates.append((is_generic, chunk_id))
        chunk_iod_links.extend((chunk_id, iod_id) for iod_id in sorted(scope))
        chunk_modality_links.extend((chunk_id, code) for code in modalities)

    with conn:
        conn.executemany(
            "UPDATE iods SET mapped = ?, is_generic = ? WHERE iod_id = ?", iod_status_rows
        )
        conn.executemany(
            "INSERT OR IGNORE INTO iod_modalities(iod_id, modality) VALUES(?, ?)", iod_modality_rows
        )
        conn.executemany("UPDATE chunks SET is_generic = ? WHERE chunk_id = ?", chunk_updates)
        conn.executemany(
            "INSERT OR IGNORE INTO chunk_iods(chunk_id, iod_id) VALUES(?, ?)", chunk_iod_links
        )
        conn.executemany(
            "INSERT OR IGNORE INTO chunk_modalities(chunk_id, modality) VALUES(?, ?)",
            chunk_modality_links,
        )

    report = ScopeReport(
        chunks=len(chunk_rows),
        generic_chunks=generic_chunks,
        mapped_iods=sum(1 for mapped, _generic, _iod in iod_status_rows if mapped == 1),
        unmapped_iods=tuple(sorted(name for _part, _section_id, name in warnings)),
    )
    return report, warnings
