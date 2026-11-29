"""Compiled kernels of PESA-II's archive incorporation (Corne, Knowles and Oates, 2000), exposed through ``KernelBackend.pesa2_kernels``.

The reference is the NumPy code of ``vamos.engine.algorithm.pesa2.archive`` and of the adaptive
grid it shares with PAES. These kernels make the same decisions from the same values: comparisons
use the same operators, so NaN values compare as in NumPy, and grid cells are computed with the
same floating-point operations in the same order, by the grid of the compiled PAES kernels. They
draw no random values.

- :func:`dominated_by_archive`: whether a member dominates the candidate, and which members the
  candidate dominates, under constrained dominance; a member equal to the candidate does neither.
- :func:`most_crowded`: the members of the most crowded cells of the grid over the archive.
"""

from __future__ import annotations

from functools import cache

import numpy as np
from numpy.typing import NDArray

from ._numba_paes import _bounds, _cell, _member_counts
from .numba_ops import njit

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]
BoolArray = NDArray[np.bool_]


@njit(cache=True)
def dominated_by_archive(F: FloatArray, V: FloatArray, f: FloatArray, v: float) -> tuple[bool, BoolArray]:
    """``(dominated, beaten)``: whether a member dominates the candidate ``(f, v)``, and the members it dominates."""
    n, m = F.shape
    beaten = np.zeros(n, dtype=np.bool_)
    dominated = False
    for i in range(n):
        no_worse = True
        no_better = True
        for j in range(m):
            if not F[i, j] <= f[j]:
                no_worse = False
            if not F[i, j] >= f[j]:
                no_better = False
        same = V[i] == v
        if V[i] < v or (same and no_worse and not no_better):
            dominated = True
        if V[i] > v or (same and no_better and not no_worse):
            beaten[i] = True
    return dominated, beaten


@njit(cache=True)
def most_crowded(F: FloatArray, bisections: int) -> IntArray:
    """The rows of ``F`` in its most crowded cells, in row order, in the grid over ``F``."""
    n, m = F.shape
    dummy = np.empty(0)
    lower, upper = _bounds(F, dummy, False)
    cells = np.empty((n, m), dtype=np.int64)
    for i in range(n):
        _cell(F[i], lower, upper, bisections, cells[i])
    counts = _member_counts(cells, bisections)
    most = 0
    for i in range(n):
        if counts[i] > most:
            most = counts[i]
    total = 0
    for i in range(n):
        if counts[i] == most:
            total += 1
    rows = np.empty(total, dtype=np.int64)
    k = 0
    for i in range(n):
        if counts[i] == most:
            rows[k] = i
            k += 1
    return rows


class NumbaPESA2Kernels:
    """Compiled PESA-II archive kernels exposed through ``KernelBackend.pesa2_kernels``."""

    name = "numba"
    dominated_by_archive = staticmethod(dominated_by_archive)
    most_crowded = staticmethod(most_crowded)


@cache
def numba_pesa2_kernels() -> NumbaPESA2Kernels:
    """Shared compiled PESA-II kernels (created on first use, not at import)."""
    return NumbaPESA2Kernels()


__all__ = ["NumbaPESA2Kernels", "dominated_by_archive", "most_crowded", "numba_pesa2_kernels"]
