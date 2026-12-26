"""Unit tests of the It9 vector writer and memory-mapped matrix (plan §5.5): append and
resume, size validation, ``top_k`` against a brute-force reference with and without a mask and
close semantics that release the memory map."""

from __future__ import annotations

import mmap
from pathlib import Path
from typing import IO, Final, cast

import numpy as np
import pytest

from dicom_docs_mcp.index import vectors as vectors_module
from dicom_docs_mcp.index.errors import IndexCorruptError
from dicom_docs_mcp.index.vectors import VECTOR_FILE_NAME, VectorMatrix, VectorWriter

DIM: Final = 8


def _matrix_file(tmp_path: Path) -> Path:
    """Return the path of the vector file inside ``tmp_path``."""
    return tmp_path / VECTOR_FILE_NAME


def _random_vectors(count: int, seed: int) -> np.typing.NDArray[np.float32]:
    """Return ``count`` deterministic L2-normalized float32 rows of ``DIM`` values."""
    rng = np.random.default_rng(seed)
    vectors = rng.standard_normal((count, DIM), dtype=np.float32)
    return (vectors / np.linalg.norm(vectors, axis=1, keepdims=True)).astype(np.float32)


def _written_matrix(
    tmp_path: Path, count: int, seed: int
) -> tuple[Path, np.typing.NDArray[np.float32]]:
    """Write ``count`` vectors to ``tmp_path`` and return ``(path, vectors)``."""
    vectors = _random_vectors(count, seed)
    writer = VectorWriter(tmp_path, DIM)
    writer.append(vectors)
    writer.close()
    return _matrix_file(tmp_path), vectors


def test_writer_appends_rows_and_tracks_count(tmp_path: Path) -> None:
    """Two appends give ``row_count`` 5 and a file of ``5 * dim * 4`` bytes."""
    writer = VectorWriter(tmp_path, DIM)
    try:
        assert writer.row_count == 0
        writer.append(_random_vectors(3, 1))
        writer.append(_random_vectors(2, 2))
        assert writer.row_count == 5
        writer.flush()
    finally:
        writer.close()
    assert _matrix_file(tmp_path).stat().st_size == 5 * DIM * 4


def test_writer_resumes_in_append_mode(tmp_path: Path) -> None:
    """A second ``VectorWriter`` on the same directory continues after the existing rows."""
    writer = VectorWriter(tmp_path, DIM)
    writer.append(_random_vectors(2, 1))
    writer.close()
    resumed = VectorWriter(tmp_path, DIM)
    try:
        assert resumed.row_count == 2
        resumed.append(_random_vectors(1, 2))
        assert resumed.row_count == 3
    finally:
        resumed.close()


def test_writer_rejects_truncated_file_on_open(tmp_path: Path) -> None:
    """A file whose size is not a multiple of ``dim * 4`` is corrupt, not resumable."""
    _matrix_file(tmp_path).write_bytes(b"\x00" * (DIM * 4 + 2))
    with pytest.raises(IndexCorruptError, match="multiple"):
        VectorWriter(tmp_path, DIM)


def test_writer_rejects_wrong_dtype(tmp_path: Path) -> None:
    """``append`` rejects anything but float32."""
    writer = VectorWriter(tmp_path, DIM)
    try:
        wrong = cast("np.typing.NDArray[np.float32]", np.zeros((2, DIM), dtype=np.float64))
        with pytest.raises(ValueError, match="float32"):
            writer.append(wrong)
        assert writer.row_count == 0
    finally:
        writer.close()


def test_writer_rejects_wrong_shape(tmp_path: Path) -> None:
    """``append`` rejects 1-D arrays and rows of the wrong dimension."""
    writer = VectorWriter(tmp_path, DIM)
    try:
        with pytest.raises(ValueError, match="2-D"):
            writer.append(np.zeros((DIM,), dtype=np.float32))
        with pytest.raises(ValueError, match="dim"):
            writer.append(np.zeros((2, DIM + 1), dtype=np.float32))
        assert writer.row_count == 0
    finally:
        writer.close()


def test_writer_close_is_idempotent(tmp_path: Path) -> None:
    """Closing twice does not raise."""
    writer = VectorWriter(tmp_path, DIM)
    writer.append(_random_vectors(1, 1))
    writer.close()
    writer.close()


def test_matrix_rejects_size_mismatch(tmp_path: Path) -> None:
    """A file that is not exactly ``n * dim * 4`` bytes raises ``IndexCorruptError``."""
    path = _matrix_file(tmp_path)
    path.write_bytes(b"\x00" * (3 * DIM * 4 + 4))
    with pytest.raises(IndexCorruptError, match=r"n\*dim\*4"):
        VectorMatrix.open(path, 3, DIM)
    path.write_bytes(b"\x00" * (3 * DIM * 4 - 4))
    with pytest.raises(IndexCorruptError, match=r"n\*dim\*4"):
        VectorMatrix.open(path, 3, DIM)


def test_matrix_rejects_missing_file(tmp_path: Path) -> None:
    """Opening a missing vector file raises ``IndexCorruptError``."""
    with pytest.raises(IndexCorruptError, match="does not exist"):
        VectorMatrix.open(_matrix_file(tmp_path), 1, DIM)


def test_matrix_reopened_equals_written_data(tmp_path: Path) -> None:
    """A reopened matrix returns every written row unchanged."""
    path, vectors = _written_matrix(tmp_path, 50, 7)
    matrix = VectorMatrix.open(path, 50, DIM)
    try:
        assert matrix.row_count == 50
        assert matrix.dim == DIM
        for index in range(50):
            assert np.array_equal(matrix.row(index), vectors[index])
    finally:
        matrix.close()


def test_top_k_matches_bruteforce_without_mask(tmp_path: Path) -> None:
    """``top_k`` equals dot products plus a descending argsort on random data."""
    path, vectors = _written_matrix(tmp_path, 200, 11)
    query = _random_vectors(1, 12)[0]
    matrix = VectorMatrix.open(path, 200, DIM)
    try:
        ids, sims = matrix.top_k(query, 7)
        reference = vectors @ query
        order = np.argsort(-reference, kind="stable")[:7]
        assert np.array_equal(ids, order)
        assert np.allclose(sims, reference[order])
    finally:
        matrix.close()


def test_top_k_matches_bruteforce_with_mask(tmp_path: Path) -> None:
    """A candidate mask pushes disallowed rows to -inf before the top-k selection."""
    path, vectors = _written_matrix(tmp_path, 200, 13)
    query = _random_vectors(1, 14)[0]
    rng = np.random.default_rng(15)
    mask = rng.integers(0, 2, size=200).astype(bool)
    mask[:7] = True
    matrix = VectorMatrix.open(path, 200, DIM)
    try:
        ids, sims = matrix.top_k(query, 7, mask)
        reference = vectors @ query
        reference[~mask] = -np.inf
        order = np.argsort(-reference, kind="stable")[:7]
        assert np.array_equal(ids, order)
        assert np.allclose(sims, reference[order])
        assert mask[ids].all()
    finally:
        matrix.close()


def test_top_k_with_k_above_row_count(tmp_path: Path) -> None:
    """``k`` above the row count returns every row, still sorted by similarity."""
    path, vectors = _written_matrix(tmp_path, 5, 16)
    query = _random_vectors(1, 17)[0]
    matrix = VectorMatrix.open(path, 5, DIM)
    try:
        ids, sims = matrix.top_k(query, 10)
        reference = vectors @ query
        order = np.argsort(-reference, kind="stable")
        assert np.array_equal(ids, order)
        assert np.allclose(sims, reference[order])
    finally:
        matrix.close()


def test_top_k_on_empty_matrix(tmp_path: Path) -> None:
    """A zero-row matrix answers with empty id and similarity arrays."""
    writer = VectorWriter(tmp_path, DIM)
    writer.close()
    matrix = VectorMatrix.open(_matrix_file(tmp_path), 0, DIM)
    try:
        ids, sims = matrix.top_k(_random_vectors(1, 18)[0], 3)
        assert ids.shape == (0,)
        assert sims.shape == (0,)
    finally:
        matrix.close()


def test_top_k_rejects_wrong_query(tmp_path: Path) -> None:
    """``top_k`` rejects queries of the wrong shape or a non-floating dtype."""
    path, _vectors = _written_matrix(tmp_path, 10, 19)
    matrix = VectorMatrix.open(path, 10, DIM)
    try:
        with pytest.raises(ValueError, match="1-D"):
            matrix.top_k(np.zeros((2, DIM), dtype=np.float32), 3)
        with pytest.raises(ValueError, match="dim"):
            matrix.top_k(np.zeros((DIM + 1,), dtype=np.float32), 3)
        wrong_query = cast("np.typing.NDArray[np.float32]", np.zeros((DIM,), dtype=np.int64))
        with pytest.raises(ValueError, match="dtype"):
            matrix.top_k(wrong_query, 3)
    finally:
        matrix.close()


def test_matrix_close_is_idempotent_and_blocks_queries(tmp_path: Path) -> None:
    """After ``close`` the map is released: queries raise and the file can be deleted."""
    path, _vectors = _written_matrix(tmp_path, 10, 20)
    matrix = VectorMatrix.open(path, 10, DIM)
    matrix.close()
    matrix.close()
    with pytest.raises(RuntimeError, match="closed"):
        matrix.top_k(_random_vectors(1, 21)[0], 3)
    path.unlink()
    with pytest.raises(IndexCorruptError, match="does not exist"):
        VectorMatrix.open(path, 10, DIM)


def test_writer_appends_little_endian_float32(tmp_path: Path) -> None:
    """Rows land on disk as little-endian float32 (plan §5.5) on every platform."""
    writer = VectorWriter(tmp_path, DIM)
    row = np.zeros((1, DIM), dtype=np.float32)
    row[0, 0] = 1.0
    row[0, 1] = 2.0
    writer.append(row)
    writer.close()
    raw = _matrix_file(tmp_path).read_bytes()
    assert raw[:8] == np.array([1.0, 2.0], dtype="<f4").tobytes()


def test_matrix_open_closes_the_file_when_mapping_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failing ``mmap`` still closes the file handle: no leak on the exception path."""
    path, _vectors = _written_matrix(tmp_path, 5, 1)
    held: list[IO[bytes]] = []
    real_open = open

    def tracking_open(file: Path, mode: str = "rb") -> IO[bytes]:
        handle = real_open(file, mode)
        held.append(handle)
        return handle

    def failing_mmap(*args: object, **kwargs: object) -> mmap.mmap:
        raise OSError("boom")

    monkeypatch.setattr(vectors_module, "open", tracking_open, raising=False)
    monkeypatch.setattr(mmap, "mmap", failing_mmap)
    with pytest.raises(OSError, match="boom"):
        VectorMatrix.open(path, 5, DIM)
    assert held
    assert held[0].closed
