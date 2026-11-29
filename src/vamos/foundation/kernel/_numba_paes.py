"""Compiled kernels of a PAES step (Knowles and Corne, 1999), exposed through ``KernelBackend.paes_kernels``.

The reference is the NumPy code of ``vamos.engine.algorithm.paes``. These kernels make the same
decisions from the same values: comparisons use the same operators, so NaN values compare as in
NumPy, and grid cells are computed with the same floating-point operations in the same order. The
algorithm draws every random value from the run's ``numpy.random.Generator`` in the reference
order; the kernels only consume the draws.

- :func:`mutate_polynomial_clip`: the polynomial mutation of one row from its two draw rows, then
  ``np.clip`` to the bounds, as the reference operator and the clip repair.
- :func:`assess`: the relation of the current solution to the mutant and the mutant's comparison
  with the archive, under constrained dominance.
- :func:`crowded_members`: the members of the most crowded cells of a full archive, when the mutant's
  cell holds fewer members than they do.
- :func:`less_crowded`: whether the mutant's cell holds fewer archive members than the current
  solution's.
"""

from __future__ import annotations

from functools import cache

import numpy as np
from numpy.typing import NDArray

from ._numba_moead_steady_state import clip_row
from ._numba_variation import numpy_power_paths, polynomial_mutation_apply
from .numba_ops import njit

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]
BoolArray = NDArray[np.bool_]

# Beyond this many bits a cell has no int64 key, and the members are counted by comparing rows.
_KEY_BITS = 62


@njit(cache=True, error_model="numpy")
def _mutate(
    X: FloatArray,
    draws: FloatArray,
    prob: float,
    eta: float,
    pm_lower: FloatArray,
    pm_upper: FloatArray,
    clip_lower: FloatArray,
    clip_upper: FloatArray,
    power_paths: int,
) -> None:
    polynomial_mutation_apply(X, prob, eta, pm_lower, pm_upper, draws[0:1], draws[1:2], power_paths)
    clip_row(X[0], clip_lower, clip_upper)


@njit(cache=True)
def assess(F: FloatArray, V: FloatArray, cur_f: FloatArray, cur_v: float, f: FloatArray, v: float) -> tuple[int, bool, BoolArray]:
    """``(relation, rejected, beaten)`` for the mutant ``(f, v)``.

    ``relation`` is 1 when the current solution dominates the mutant, -1 when the mutant dominates
    it and 0 otherwise. When it is 1 the archive is not consulted: ``rejected`` is False and
    ``beaten`` empty of True values. Otherwise ``rejected`` tells whether a member dominates the
    mutant or has its objective values and violation, and ``beaten`` marks the members the mutant
    dominates.
    """
    n, m = F.shape
    beaten = np.zeros(n, dtype=np.bool_)
    relation = 0
    if cur_v < v:
        return 1, False, beaten
    if v < cur_v:
        relation = -1
    else:
        current_better = False
        mutant_better = False
        for j in range(m):
            if cur_f[j] < f[j]:
                current_better = True
            if f[j] < cur_f[j]:
                mutant_better = True
        if current_better and not mutant_better:
            return 1, False, beaten
        if mutant_better and not current_better:
            relation = -1
    rejected = False
    for i in range(n):
        no_worse = True
        no_better = True
        for j in range(m):
            if not F[i, j] <= f[j]:
                no_worse = False
            if not F[i, j] >= f[j]:
                no_better = False
        same = V[i] == v
        if V[i] < v or (same and no_worse):
            rejected = True
        if V[i] > v or (same and no_better and not no_worse):
            beaten[i] = True
    return relation, rejected, beaten


@njit(cache=True)
def _bounds(F: FloatArray, extra: FloatArray, with_extra: bool) -> tuple[FloatArray, FloatArray]:
    """The smallest and largest value of each objective over ``F`` (and ``extra``), NaN propagating as ``np.min``."""
    n, m = F.shape
    lower = np.empty(m)
    upper = np.empty(m)
    for j in range(m):
        lo = F[0, j]
        hi = F[0, j]
        for i in range(1, n):
            value = F[i, j]
            if np.isnan(value) or np.isnan(lo):
                lo = np.nan
            elif value < lo:
                lo = value
            if np.isnan(value) or np.isnan(hi):
                hi = np.nan
            elif value > hi:
                hi = value
        if with_extra:
            value = extra[j]
            if np.isnan(value) or np.isnan(lo):
                lo = np.nan
            elif value < lo:
                lo = value
            if np.isnan(value) or np.isnan(hi):
                hi = np.nan
            elif value > hi:
                hi = value
        lower[j] = lo
        upper[j] = hi
    return lower, upper


@njit(cache=True)
def _cell(row: FloatArray, lower: FloatArray, upper: FloatArray, bisections: int, out: IntArray) -> bool:
    """The cell of ``row`` into ``out``; whether ``row`` lies inside the bounds (the reference ``grid_cells``)."""
    divisions = 1 << bisections
    inside = True
    for j in range(row.shape[0]):
        value = row[j]
        if not (value >= lower[j] and value <= upper[j]):
            inside = False
        span = upper[j] - lower[j]
        scaled = (value - lower[j]) / span * divisions if span > 0.0 else 0.0
        if not np.isfinite(scaled):
            scaled = 0.0
        cell = np.ceil(scaled) - 1.0
        if cell < 0.0:
            cell = 0.0
        if cell > divisions - 1:
            cell = float(divisions - 1)
        out[j] = np.int64(cell)
    return inside


@njit(cache=True)
def _same_cell(cells: IntArray, i: int, cell: IntArray) -> bool:
    for j in range(cell.shape[0]):
        if cells[i, j] != cell[j]:
            return False
    return True


@njit(cache=True)
def _member_counts(cells: IntArray, bisections: int) -> IntArray:
    """The number of members in each member's cell: sorted int64 keys, or row comparisons when keys do not fit."""
    n, m = cells.shape
    counts = np.zeros(n, dtype=np.int64)
    if bisections * m <= _KEY_BITS:
        keys = np.zeros(n, dtype=np.int64)
        for i in range(n):
            key = 0
            for j in range(m):
                key |= cells[i, j] << (bisections * j)
            keys[i] = key
        order = np.argsort(keys, kind="mergesort")
        start = 0
        while start < n:
            stop = start + 1
            while stop < n and keys[order[stop]] == keys[order[start]]:
                stop += 1
            for k in range(start, stop):
                counts[order[k]] = stop - start
            start = stop
        return counts
    for i in range(n):
        for k in range(n):
            if _same_cell(cells, k, cells[i]):
                counts[i] += 1
    return counts


@njit(cache=True)
def crowded_members(F: FloatArray, f: FloatArray, bisections: int) -> IntArray:
    """The members of the most crowded cells, when the mutant's cell holds fewer members; else none.

    The grid spans the archive and the mutant (the reference ``_replace_in_most_crowded``).
    """
    n, m = F.shape
    lower, upper = _bounds(F, f, True)
    cells = np.empty((n, m), dtype=np.int64)
    for i in range(n):
        _cell(F[i], lower, upper, bisections, cells[i])
    counts = _member_counts(cells, bisections)
    most = 0
    for i in range(n):
        if counts[i] > most:
            most = counts[i]
    m_cell = np.empty(m, dtype=np.int64)
    _cell(f, lower, upper, bisections, m_cell)
    m_count = 0
    for i in range(n):
        if _same_cell(cells, i, m_cell):
            m_count += 1
    if m_count >= most:
        return np.empty(0, dtype=np.int64)
    total = 0
    for i in range(n):
        if counts[i] == most:
            total += 1
    crowded = np.empty(total, dtype=np.int64)
    k = 0
    for i in range(n):
        if counts[i] == most:
            crowded[k] = i
            k += 1
    return crowded


@njit(cache=True)
def less_crowded(F: FloatArray, f: FloatArray, cur_f: FloatArray, bisections: int) -> bool:
    """Whether the mutant's cell holds fewer archive members than the current solution's (grid over ``F``)."""
    n, m = F.shape
    dummy = np.empty(0)
    lower, upper = _bounds(F, dummy, False)
    cells = np.empty((n, m), dtype=np.int64)
    for i in range(n):
        _cell(F[i], lower, upper, bisections, cells[i])
    point = np.empty(m, dtype=np.int64)
    counts = np.zeros(2, dtype=np.int64)
    for p in range(2):
        row = f if p == 0 else cur_f
        if _cell(row, lower, upper, bisections, point):
            for i in range(n):
                if _same_cell(cells, i, point):
                    counts[p] += 1
    return bool(counts[0] < counts[1])


class NumbaPAESKernels:
    """Compiled PAES step kernels exposed through ``KernelBackend.paes_kernels``."""

    name = "numba"
    assess = staticmethod(assess)
    crowded_members = staticmethod(crowded_members)
    less_crowded = staticmethod(less_crowded)

    def __init__(self) -> None:
        self._power_paths = numpy_power_paths()

    def mutate_polynomial_clip(
        self,
        X: FloatArray,
        draws: FloatArray,
        prob: float,
        eta: float,
        pm_lower: FloatArray,
        pm_upper: FloatArray,
        clip_lower: FloatArray,
        clip_upper: FloatArray,
    ) -> None:
        """Polynomial mutation of the row ``X`` (shape ``(1, n_var)``) from ``draws`` (mask, delta), then clipping, in place."""
        _mutate(X, draws, prob, eta, pm_lower, pm_upper, clip_lower, clip_upper, self._power_paths)


@cache
def numba_paes_kernels() -> NumbaPAESKernels:
    """Shared compiled PAES kernels (created on first use, not at import)."""
    return NumbaPAESKernels()


__all__ = ["NumbaPAESKernels", "assess", "crowded_members", "less_crowded", "numba_paes_kernels"]
