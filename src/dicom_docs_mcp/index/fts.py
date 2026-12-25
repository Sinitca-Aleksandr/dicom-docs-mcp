"""FTS5 query building and search helpers (plan §5.4, §5.11; iteration It9).

Every search quotes each token of the query, tries AND first and falls back to OR when AND
returns nothing (§5.11); the ``unicode61`` tokenizer (with ``remove_diacritics 1``) folds case
and diacritics on both sides, and tag tokens such as ``t00100010`` match exactly. All four FTS
tables are external-content tables whose columns match the content tables by name, so the
searches join them with their content tables and return raw ``bm25()`` scores: more negative
means more relevant, and results are ordered ascending.
"""

from __future__ import annotations

import re
import sqlite3
from collections.abc import Sequence
from typing import Any, Final

__all__ = [
    "fts_query",
    "search_chunks",
    "search_codes",
    "search_data_elements",
    "search_uids",
]

_TOKEN_RE: Final[re.Pattern[str]] = re.compile(r"\w+", re.UNICODE)
"""Query tokens: runs of letters, digits and underscores, the unit ``unicode61`` indexes."""


def fts_query(text: str) -> str:
    """Return the FTS5 MATCH expression of ``text``: every token quoted, ANDed (§5.11).

    Raises ``ValueError`` when ``text`` holds no token at all; an empty MATCH is a syntax error.
    """
    tokens = _tokenize(text)
    if not tokens:
        raise ValueError(
            f"fts_query needs at least one alphanumeric token, got {text!r}; "
            "validate the query at the tool boundary"
        )
    return " ".join(f'"{token}"' for token in tokens)


def _tokenize(text: str) -> list[str]:
    """Return the query tokens of ``text`` as given (case and diacritics kept)."""
    return _TOKEN_RE.findall(text)


def _quoted(tokens: Sequence[str]) -> list[str]:
    """Return every token as a quoted FTS5 phrase."""
    return [f'"{token}"' for token in tokens]


def _require_tokens(match: str, name: str) -> list[str]:
    """Return the tokens of ``match`` and raise ``ValueError`` when there are none."""
    tokens = _tokenize(match)
    if not tokens:
        raise ValueError(
            f"{name} needs at least one alphanumeric token, got {match!r}; "
            "validate the query at the tool boundary"
        )
    return tokens


def _rows_with_fallback(
    conn: sqlite3.Connection,
    tokens: Sequence[str],
    sql: str,
    limit: int,
) -> list[tuple[Any, ...]]:
    """Run ``sql`` with the AND expression, then with OR when AND returns nothing (§5.11)."""
    quoted = _quoted(tokens)
    rows = conn.execute(sql, [" ".join(quoted), limit]).fetchall()
    if not rows and len(quoted) > 1:
        rows = conn.execute(sql, [" OR ".join(quoted), limit]).fetchall()
    return rows


def search_chunks(
    conn: sqlite3.Connection,
    match: str,
    candidate_sql: str | None,
    limit: int,
) -> list[tuple[int, float]]:
    """Return ``(chunk_id, bm25_score)`` pairs for the query ``match``, best first.

    ``match`` is raw query text (tokenized, quoted, AND first with OR fallback).
    ``candidate_sql`` is a self-contained SQL expression of chunk ids — a literal list or a
    subquery such as ``SELECT chunk_id FROM chunk_tags WHERE tag_int = 66064``; when given,
    only those chunks are searched. It is embedded into the query verbatim, so it must be a
    trusted, build-time SQL expression — never put user-derived values into it.
    ``bm25_score`` is the raw ``bm25()`` value: more negative is more relevant.
    """
    tokens = _require_tokens(match, "search_chunks")
    sql = (
        "SELECT chunks.chunk_id, bm25(chunks_fts) AS score FROM chunks_fts "
        "JOIN chunks ON chunks.chunk_id = chunks_fts.rowid WHERE chunks_fts MATCH ?"
    )
    if candidate_sql:
        sql += f" AND chunks.chunk_id IN ({candidate_sql})"
    sql += " ORDER BY score LIMIT ?"
    return [(int(row[0]), float(row[1])) for row in _rows_with_fallback(conn, tokens, sql, limit)]


def search_data_elements(
    conn: sqlite3.Connection,
    match: str,
    limit: int,
) -> list[tuple[int, float]]:
    """Return ``(tag_int, bm25_score)`` pairs matching ``match`` in ``data_elements_fts``."""
    tokens = _require_tokens(match, "search_data_elements")
    sql = (
        "SELECT data_elements.tag_int, bm25(data_elements_fts) AS score "
        "FROM data_elements_fts "
        "JOIN data_elements ON data_elements.tag_int = data_elements_fts.rowid "
        "WHERE data_elements_fts MATCH ? ORDER BY score LIMIT ?"
    )
    return [(int(row[0]), float(row[1])) for row in _rows_with_fallback(conn, tokens, sql, limit)]


def search_uids(
    conn: sqlite3.Connection,
    match: str,
    limit: int,
) -> list[tuple[str, float]]:
    """Return ``(uid, bm25_score)`` pairs matching ``match`` in ``uids_fts``."""
    tokens = _require_tokens(match, "search_uids")
    sql = (
        "SELECT uids.uid, bm25(uids_fts) AS score FROM uids_fts "
        "JOIN uids ON uids.rowid = uids_fts.rowid "
        "WHERE uids_fts MATCH ? ORDER BY score LIMIT ?"
    )
    return [(str(row[0]), float(row[1])) for row in _rows_with_fallback(conn, tokens, sql, limit)]


def search_codes(
    conn: sqlite3.Connection,
    match: str,
    limit: int,
) -> list[tuple[str, str, str, float]]:
    """Return ``(cid, code_value, scheme, bm25_score)`` tuples matching ``match``."""
    tokens = _require_tokens(match, "search_codes")
    sql = (
        "SELECT codes.cid, codes.code_value, codes.scheme, bm25(codes_fts) AS score "
        "FROM codes_fts JOIN codes ON codes.rowid = codes_fts.rowid "
        "WHERE codes_fts MATCH ? ORDER BY score LIMIT ?"
    )
    return [
        (str(row[0]), str(row[1]), str(row[2]), float(row[3]))
        for row in _rows_with_fallback(conn, tokens, sql, limit)
    ]
