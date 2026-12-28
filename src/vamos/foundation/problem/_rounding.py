"""Sums over the variables whose rounding does not depend on the block of solutions.

A solution must have one value, whatever its row and however many rows are evaluated with it.
Otherwise a run whose workers evaluate parts of the population differs from the serial one, and of two
equal solutions one can dominate the other.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray


def weighted_row_sums(rows: NDArray[Any], weights: NDArray[np.float64]) -> NDArray[np.float64]:
    """``rows @ weights``, each row rounded on its own.

    The matrix product of the BLAS library groups the rows, and adds the last ones of the block in
    another order.
    """
    values = np.asarray(rows, dtype=float, order="C")
    return np.asarray(np.einsum("ij,j->i", values, weights), dtype=float)


def row_sums_by_column(columns: NDArray[np.float64]) -> NDArray[np.float64]:
    """``columns.sum(axis=1)`` for columns taken by index or mask, with one row as with many.

    NumPy adds such an array column after column, except when it has a single row: then the
    numbers are contiguous, and it adds them in groups.
    """
    if columns.shape[0] == 1 and columns.shape[1]:
        return np.asarray(np.cumsum(columns, axis=1)[:, -1], dtype=float)
    return np.asarray(np.sum(columns, axis=1), dtype=float)


__all__ = ["row_sums_by_column", "weighted_row_sums"]
