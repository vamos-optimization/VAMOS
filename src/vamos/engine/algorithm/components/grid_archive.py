"""The adaptive grid and the bounded archive of non-dominated solutions that PAES and PESA-II share.

Knowles and Corne (1999, section 3) keep track of crowding with a grid that divides the objective
space into hypercubes (PESA-II's "hyperboxes"): each objective's range is bisected ``bisections``
times, into ``2 ** bisections`` intervals, so the space holds ``2 ** (bisections * n_obj)`` cells,
and the crowding of a point is the number of archive members in its cell. The grid adapts to the
archive: its bounds are the smallest and largest value of each objective over the solutions it
places. Corne, Jerram, Knowles and Oates (2001) use the same grid for PESA-II's region-based
selection, whose unit of selection is an occupied cell.

Solutions are compared by constrained dominance: the smaller overall violation dominates, and
equal violations fall back to Pareto dominance. The overall violation is the sum of the positive
constraint values, infinite when one is NaN, and 0 without constraint handling.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]
BoolArray = NDArray[np.bool_]


def grid_cells(F: NDArray[Any], lower: FloatArray, upper: FloatArray, bisections: int) -> tuple[IntArray, BoolArray]:
    """The cell of each row of ``F`` in the grid over ``[lower, upper]``, and whether the row lies in it.

    Each objective's interval is bisected ``bisections`` times. A value on the boundary between two
    intervals belongs to the lower one, as with jMetal's ``AdaptiveGrid``, whose recursive bisection
    moves a value up only when it exceeds the middle; the lower bound belongs to the first interval.
    An objective whose bounds are equal has a single interval. A row outside the bounds has
    ``inside`` False, and its cell is meaningless.
    """
    values = np.asarray(F, dtype=np.float64).reshape(-1, lower.size)
    divisions = 1 << int(bisections)
    span = upper - lower
    inside = np.all((values >= lower) & (values <= upper), axis=1)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        scaled = np.where(span > 0.0, (values - lower) / np.where(span > 0.0, span, 1.0) * divisions, 0.0)
    scaled = np.where(np.isfinite(scaled), scaled, 0.0)
    cells = np.clip(np.ceil(scaled) - 1.0, 0.0, divisions - 1).astype(np.int64)
    return cells, inside


def bounds_of(F: NDArray[Any]) -> tuple[FloatArray, FloatArray]:
    """The smallest and the largest value of each objective over the rows of ``F``."""
    values = np.asarray(F, dtype=np.float64)
    return values.min(axis=0), values.max(axis=0)


#: Beyond this many bits a cell has no int64 key, and the members are counted by comparing rows.
_KEY_BITS = 62


def cell_groups(cells: IntArray, bisections: int | None = None) -> tuple[IntArray, IntArray]:
    """The occupied cell of each row, as an index into the occupied cells, and how many rows each holds.

    The occupied cells are numbered in increasing order of their coordinates, the last objective
    the most significant. With ``bisections``, each cell becomes one int64 key, ``bisections`` bits
    per objective, when they fit in 62 bits; counting keys is much faster than counting rows.
    """
    n_rows, n_obj = cells.shape
    if n_rows == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    if bisections is not None and bisections * n_obj <= _KEY_BITS:
        weights = np.left_shift(np.ones(n_obj, dtype=np.int64), bisections * np.arange(n_obj, dtype=np.int64))
        _, inverse, counts = np.unique(cells @ weights, return_inverse=True, return_counts=True)
    else:
        _, inverse, counts = np.unique(cells[:, ::-1], axis=0, return_inverse=True, return_counts=True)
    return np.asarray(inverse, dtype=np.int64).reshape(-1), np.asarray(counts, dtype=np.int64)


def member_crowding(cells: IntArray, bisections: int | None = None) -> IntArray:
    """For each archive member, the number of members in its cell (itself included)."""
    inverse, counts = cell_groups(cells, bisections)
    return np.asarray(counts[inverse], dtype=np.int64)


def point_crowding(member_cells: IntArray, cell: IntArray, inside: bool) -> int:
    """The number of archive members in the cell of a point; 0 for a point outside the grid."""
    if not inside or member_cells.shape[0] == 0:
        return 0
    return int(np.count_nonzero(np.all(member_cells == cell, axis=1)))


def crowding_of(archive_F: NDArray[Any], points: NDArray[Any], bisections: int) -> tuple[IntArray, IntArray]:
    """The crowding of the archive members and of ``points`` in the grid over the archive.

    Returns, for each member, the number of members in its cell, and for each row of ``points``,
    the number of members in its cell (0 when it lies outside the archive's bounds).
    """
    lower, upper = bounds_of(archive_F)
    member_cells, _ = grid_cells(archive_F, lower, upper, bisections)
    point_cells, inside = grid_cells(points, lower, upper, bisections)
    counts = np.array(
        [point_crowding(member_cells, point_cells[i], bool(inside[i])) for i in range(point_cells.shape[0])],
        dtype=np.int64,
    )
    return member_crowding(member_cells, bisections), counts


def violations(G: NDArray[Any] | None, n: int, constraint_mode: str) -> FloatArray:
    """The overall violation of each of ``n`` rows: the sum of the positive constraint values.

    A NaN constraint value makes the violation infinite; without constraint values, or with
    ``constraint_mode="none"``, every violation is 0.
    """
    if G is None or constraint_mode == "none":
        return np.zeros(n, dtype=np.float64)
    values = np.asarray(G, dtype=np.float64).reshape(n, -1)
    total = np.sum(np.maximum(values, 0.0), axis=1)
    return np.where(np.isnan(total), np.inf, total)


def compare_with_archive(F: NDArray[Any], V: FloatArray, f: NDArray[Any], v: float) -> tuple[bool, BoolArray]:
    """Whether a member dominates the point ``(f, v)`` or equals it, and which members the point dominates."""
    same = V == v
    no_worse = np.all(F <= f, axis=1)
    no_better = np.all(F >= f, axis=1)
    beats = (V < v) | (same & no_worse & ~no_better)
    equal = same & no_worse & no_better
    beaten = (V > v) | (same & no_better & ~no_worse)
    return bool(np.any(beats | equal)), beaten


def crowded_members(F: FloatArray, f: FloatArray, bisections: int) -> IntArray:
    """The members of the most crowded cells of a full archive, when the candidate's cell holds fewer members.

    The grid spans the archive and the candidate ``f``. Returns no member when the candidate's cell
    is as crowded as the most crowded one, so the candidate does not increase the archive's diversity.
    """
    lower, upper = bounds_of(np.vstack([F, f.reshape(1, -1)]))
    member_cells, _ = grid_cells(F, lower, upper, bisections)
    m_cell, _ = grid_cells(f, lower, upper, bisections)
    counts = member_crowding(member_cells, bisections)
    most = int(counts.max())
    if point_crowding(member_cells, m_cell[0], True) >= most:
        return np.empty(0, dtype=np.int64)
    return np.flatnonzero(counts == most).astype(np.int64)


def most_crowded(F: FloatArray, bisections: int) -> IntArray:
    """The rows of ``F`` in its most crowded cells, in the grid over ``F`` itself, in row order.

    These are the members with PESA's maximal "squeeze factor", the number of members in their cell.
    """
    lower, upper = bounds_of(F)
    cells, _ = grid_cells(F, lower, upper, bisections)
    counts = member_crowding(cells, bisections)
    return np.flatnonzero(counts == counts.max()).astype(np.int64)


__all__ = [
    "bounds_of",
    "cell_groups",
    "compare_with_archive",
    "crowded_members",
    "crowding_of",
    "grid_cells",
    "member_crowding",
    "most_crowded",
    "point_crowding",
    "violations",
]
