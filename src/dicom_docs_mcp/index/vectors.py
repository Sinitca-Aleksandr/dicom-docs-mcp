"""The float32 vector matrix of plan §5.5 (iteration It9).

:class:`VectorWriter` appends L2-normalized float32 rows to a header-less little-endian
``vectors.f32`` during the build; :class:`VectorMatrix` opens the finished file read-only as a
memory map and answers top-k similarity queries. Row ``i`` of the matrix is ``chunk_id == i``
of the ``chunks`` table; similarity is the dot product. The matrix must be closed before its
file is deleted or replaced (Windows): :meth:`VectorMatrix.close` and the context manager do
that, releasing the memory map and the file handle.
"""

from __future__ import annotations

import mmap
from pathlib import Path
from typing import IO, Final

import numpy as np

from dicom_docs_mcp.index.errors import IndexCorruptError

__all__ = ["VECTOR_FILE_NAME", "VectorMatrix", "VectorWriter"]

VECTOR_FILE_NAME: Final = "vectors.f32"
"""Name of the vector file inside an index or staging directory (plan §5.2)."""

_FLOAT_SIZE: Final = 4
"""Bytes per float32 value."""


class VectorWriter:
    """Appends float32 rows to ``directory/vectors.f32`` during the build (plan §5.5).

    An existing file is resumed in append mode, so a re-run continues after the last committed
    chunk; a file whose size is not a multiple of ``dim * 4`` is corrupt and raises.
    """

    __slots__ = ("_count", "_dim", "_handle", "_path")

    _path: Path
    _dim: int
    _count: int
    _handle: IO[bytes]

    def __init__(self, directory: Path, dim: int) -> None:
        """Create or open ``directory/vectors.f32`` for appending; ``dim`` must be at least 1."""
        if isinstance(dim, bool) or not isinstance(dim, int) or dim < 1:
            raise ValueError(f"VectorWriter dim must be an integer of at least 1, got {dim!r}")
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        self._path = directory / VECTOR_FILE_NAME
        self._dim = dim
        self._count = 0
        if self._path.exists():
            size = self._path.stat().st_size
            if size % (dim * _FLOAT_SIZE) != 0:
                raise IndexCorruptError(
                    f"{self._path} holds {size} bytes, not a multiple of "
                    f"dim*4={dim * _FLOAT_SIZE}; the vector file is truncated or was written "
                    "with another dimension — delete the staging directory and rebuild"
                )
            self._count = size // (dim * _FLOAT_SIZE)
        self._handle = open(self._path, "ab")

    @property
    def path(self) -> Path:
        """Path of the vector file."""
        return self._path

    @property
    def dim(self) -> int:
        """Dimension of every appended row."""
        return self._dim

    @property
    def row_count(self) -> int:
        """Number of rows written so far, existing rows of a resumed file included."""
        return self._count

    def append(self, vectors: np.typing.NDArray[np.float32]) -> None:
        """Append ``vectors`` (``[n, dim]`` float32; L2-normalization is the caller's job).

        Rows land on disk as little-endian float32 (plan §5.5) whatever the platform byte
        order. Raises ``ValueError`` on a wrong dtype, shape or dimension without writing
        anything.
        """
        array = np.asarray(vectors)
        if array.dtype != np.float32:
            raise ValueError(
                f"VectorWriter.append requires dtype float32, got {array.dtype}; "
                "embed with an EmbeddingProvider (it returns float32) or cast with np.float32(...)"
            )
        if array.ndim != 2:
            raise ValueError(
                f"VectorWriter.append requires a 2-D [n, dim] array, got {array.ndim}-D "
                f"with shape {array.shape}"
            )
        if array.shape[1] != self._dim:
            raise ValueError(
                f"VectorWriter.append requires dim {self._dim}, got {array.shape[1]}; the index "
                "was opened with a different embedding dimension"
            )
        if array.shape[0] > 0:
            self._handle.write(np.ascontiguousarray(array, dtype="<f4").tobytes())
        self._count += int(array.shape[0])
        self._handle.flush()

    def flush(self) -> None:
        """Push buffered rows to the operating system.

        :meth:`append` already flushes, so this is only needed after external changes; it
        keeps the file size in step with the committed rows (plan §5.3: one unit per commit).
        """
        self._handle.flush()

    def close(self) -> None:
        """Flush and close the file; safe to call twice."""
        if not self._handle.closed:
            self._handle.flush()
            self._handle.close()


class VectorMatrix:
    """Read-only memory-mapped view of a finished ``vectors.f32`` (plan §5.5).

    Opened with :meth:`open`, which validates the file size against ``n * dim * 4``; queries
    compute ``M @ query`` and select the top ``k`` with ``argpartition`` plus a sort. Close the
    matrix before deleting or replacing its file (Windows).
    """

    __slots__ = ("_closed", "_data", "_dim", "_file", "_mmap", "_n")

    _n: int
    _dim: int
    _data: np.typing.NDArray[np.float32] | None
    _mmap: mmap.mmap | None
    _file: IO[bytes] | None
    _closed: bool

    def __init__(self, n: int, dim: int) -> None:
        """Initialize the slots; use :meth:`open` to map a real file."""
        self._n = n
        self._dim = dim
        self._data = None
        self._mmap = None
        self._file = None
        self._closed = False

    @classmethod
    def open(cls, path: Path, n: int, dim: int) -> VectorMatrix:
        """Map ``path`` read-only as ``[n, dim]`` float32 and validate its size.

        Raises ``IndexCorruptError`` when the file is missing or its size differs from
        ``n * dim * 4``.
        """
        path = Path(path)
        if n < 0:
            raise ValueError(f"VectorMatrix row count must not be negative, got {n}")
        if isinstance(dim, bool) or not isinstance(dim, int) or dim < 1:
            raise ValueError(f"VectorMatrix dim must be an integer of at least 1, got {dim!r}")
        if not path.is_file():
            raise IndexCorruptError(
                f"vector matrix file {path} does not exist; the index directory is incomplete "
                "— rebuild the index"
            )
        expected = n * dim * _FLOAT_SIZE
        size = path.stat().st_size
        if size != expected:
            raise IndexCorruptError(
                f"{path} holds {size} bytes but {n} rows of dim {dim} need {expected} "
                "(n*dim*4); the file is truncated, grown or was written with another model "
                "— rebuild the index"
            )
        matrix = cls(n, dim)
        if n > 0:
            matrix._file = open(path, "rb")
            try:
                matrix._mmap = mmap.mmap(matrix._file.fileno(), 0, access=mmap.ACCESS_READ)
                matrix._data = np.frombuffer(matrix._mmap, dtype="<f4").reshape(n, dim)
            except BaseException:
                matrix.close()
                raise
        return matrix

    @property
    def row_count(self) -> int:
        """Number of rows (== ``count(chunks)``) of the mapped matrix."""
        return self._n

    @property
    def dim(self) -> int:
        """Dimension of every row."""
        return self._dim

    def row(self, index: int) -> np.typing.NDArray[np.float32]:
        """Return the float32 row ``index`` of the matrix."""
        self._require_open()
        if not 0 <= index < self._n:
            raise IndexError(f"row index {index} is outside the matrix of {self._n} rows")
        if self._data is None:
            raise RuntimeError("VectorMatrix is closed; reopen it with VectorMatrix.open")
        return self._data[index]

    def top_k(
        self,
        query: np.typing.NDArray[np.float32],
        k: int,
        allowed_mask: np.typing.NDArray[np.bool_] | None = None,
    ) -> tuple[np.typing.NDArray[np.int64], np.typing.NDArray[np.float32]]:
        """Return the ``(ids, similarities)`` of the ``k`` most similar rows.

        ``query`` is a normalized ``[dim]`` float32 vector; similarity is the dot product.
        ``allowed_mask`` (when given) sets every disallowed row to -inf before the selection.
        ``ids`` are chunk ids (== matrix rows), similarities are float32 dot products in
        descending order;         ``k`` above the row count returns every row.
        """
        self._require_open()
        vector = np.asarray(query)
        if vector.ndim != 1:
            raise ValueError(
                f"top_k query must be a 1-D vector of dim {self._dim}, got shape {vector.shape}"
            )
        if vector.shape[0] != self._dim:
            raise ValueError(
                f"top_k query must have dim {self._dim}, got {vector.shape[0]}; the matrix was "
                "built with another embedding model"
            )
        if not np.issubdtype(vector.dtype, np.floating):
            raise ValueError(
                f"top_k query must be a floating point vector, got dtype {vector.dtype}"
            )
        if self._n == 0:
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32)
        if self._data is None:
            raise RuntimeError("VectorMatrix is closed; reopen it with VectorMatrix.open")
        sims = self._data @ vector.astype(np.float32)
        if allowed_mask is not None:
            mask = np.asarray(allowed_mask)
            if mask.ndim != 1 or mask.shape[0] != self._n:
                raise ValueError(
                    f"allowed_mask must be a 1-D boolean array of length {self._n}, "
                    f"got shape {mask.shape}"
                )
            sims[~mask.astype(bool)] = -np.inf
        k_eff = min(k, self._n)
        if k_eff <= 0:
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32)
        if k_eff >= self._n:
            order = np.argsort(-sims, kind="stable")
        else:
            part = np.argpartition(-sims, k_eff - 1)[:k_eff]
            order = part[np.argsort(-sims[part], kind="stable")]
        return order, sims[order]

    def _require_open(self) -> None:
        """Raise when the matrix was closed."""
        if self._closed:
            raise RuntimeError(
                "VectorMatrix is closed; reopen it with VectorMatrix.open before querying"
            )

    def close(self) -> None:
        """Release the memory map and the file handle; safe to call twice.

        The numpy export is dropped first: while the mapped array is alive the memory map
        cannot be closed (Windows would also refuse to delete or replace the file).
        """
        if self._closed:
            return
        self._closed = True
        self._data = None
        if self._mmap is not None:
            self._mmap.close()
            self._mmap = None
        if self._file is not None:
            self._file.close()
            self._file = None

    def __enter__(self) -> VectorMatrix:
        """Return the matrix itself."""
        return self

    def __exit__(self, *exc_info: object) -> None:
        """Close the matrix."""
        self.close()
