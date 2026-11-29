"""PAES's adaptive grid: the crowding of a point in the objective space of the archive.

Knowles and Corne (1999, section 3) keep track of crowding with a grid that divides the objective
space into hypercubes: each objective's range is bisected ``bisections`` times, into
``2 ** bisections`` intervals, so the space holds ``2 ** (bisections * n_obj)`` cells, and the
crowding of a point is the number of archive members in its cell. The grid adapts to the archive:
its bounds are the smallest and largest value of each objective over the solutions it places.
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


def member_crowding(cells: IntArray, bisections: int | None = None) -> IntArray:
    """For each archive member, the number of members in its cell (itself included).

    With ``bisections``, each cell becomes one int64 key, ``bisections`` bits per objective, when
    they fit in 62 bits; counting keys is much faster than counting rows.
    """
    n_rows, n_obj = cells.shape
    if n_rows == 0:
        return np.empty(0, dtype=np.int64)
    if bisections is not None and bisections * n_obj <= _KEY_BITS:
        weights = np.left_shift(np.ones(n_obj, dtype=np.int64), bisections * np.arange(n_obj, dtype=np.int64))
        _, inverse, counts = np.unique(cells @ weights, return_inverse=True, return_counts=True)
    else:
        _, inverse, counts = np.unique(cells, axis=0, return_inverse=True, return_counts=True)
    return np.asarray(counts[np.asarray(inverse).reshape(-1)], dtype=np.int64)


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


__all__ = ["bounds_of", "crowding_of", "grid_cells", "member_crowding", "point_crowding"]
