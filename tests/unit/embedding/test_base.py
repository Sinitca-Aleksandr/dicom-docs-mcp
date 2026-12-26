"""Unit tests of the shared embedding helpers of dicom-docs-mcp (plan §5.6; iteration It8).

:func:`dicom_docs_mcp.embedding.base.l2_normalize` is the row normalization every provider
applies to the vectors it returns before handing them to the caller.
"""

from __future__ import annotations

import numpy as np

from dicom_docs_mcp.embedding.base import l2_normalize


def test_l2_normalize_divides_rows_by_their_norm() -> None:
    """Each row is divided by its norm; a zero-norm row stays zero."""
    matrix = np.asarray(
        [[3.0, 0.0, 4.0, 0.0], [0.0, 0.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0]], dtype=np.float32
    )
    result = l2_normalize(matrix)
    assert result.dtype == np.float32
    assert np.allclose(result[0], [0.6, 0.0, 0.8, 0.0])
    assert np.all(result[1] == 0.0)
    assert np.allclose(result[2], [0.5, 0.5, 0.5, 0.5])


def test_l2_normalize_keeps_unit_rows_normalized() -> None:
    """An already normalized row is returned unchanged, and the input is not mutated."""
    matrix = np.asarray([[0.0, 2.0, 0.0, 0.0]], dtype=np.float32)
    original = matrix.copy()
    result = l2_normalize(matrix)
    assert np.allclose(result, [[0.0, 1.0, 0.0, 0.0]])
    assert np.array_equal(matrix, original)
