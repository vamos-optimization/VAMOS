"""GDE3's pruning of a grown population back to ``pop_size`` (Kukkonen and Lampinen, 2005, Eq. 3).

After a generation the population holds ``NP + m`` vectors, ``m`` of them added trials. Eq. 3
removes them one at a time: each removal takes a vector that constraint-dominates no other and has
the smallest crowding distance among those that do not constraint-dominate it, and the crowding
distances are measured again after each removal (the improved pruning of Kukkonen and Deb, the
paper's reference [19]). VAMOS does this with the non-dominated sorting of NSGA-II under
constraint-domination: the fronts that fit are kept whole, the vectors of the fronts after the one
that overflows are removed (none of them is kept whatever its crowding), and the front that
overflows loses, one at a time, the member with the smallest crowding distance in objective space
among the members it still has, the first in population order on a tie. The crowding distance is
NSGA-II's: infinite for the extreme members of each objective and for fronts of one or two members.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from vamos.engine.algorithm.components.subset_selection import select_top_k_crowding

from .dominance import constraint_dominance_matrix

if TYPE_CHECKING:
    from vamos.foundation.kernel.backend import SelectionKernels

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int_]


def constrained_fronts(F: FloatArray, C: FloatArray) -> list[IntArray]:
    """The fronts of the non-dominated sorting of the rows under constraint-domination, each in row order."""
    n = F.shape[0]
    dominated_by = constraint_dominance_matrix(F, C)
    counts = dominated_by.sum(axis=0)
    remaining = np.ones(n, dtype=bool)
    fronts: list[IntArray] = []
    while remaining.any():
        front = np.flatnonzero(remaining & (counts == 0))
        if front.size == 0:  # pragma: no cover - constraint-domination is a strict partial order
            fronts.append(np.flatnonzero(remaining))
            break
        fronts.append(front)
        remaining[front] = False
        counts = counts - dominated_by[front].sum(axis=0)
    return fronts


def crowding_truncation(F: FloatArray, size: int, kernels: SelectionKernels | None = None) -> IntArray:
    """The ``size`` rows of a front that removing the least crowded row one at a time keeps, in row order.

    The crowding distances are recomputed after each removal. A backend's compiled loop, when it
    has one, makes the same removals for finite objective values; others take the NumPy loop.
    """
    values = np.asarray(F, dtype=np.float64)
    if values.shape[0] <= size:
        return np.arange(values.shape[0], dtype=int)
    if kernels is not None and bool(np.isfinite(values).all()):
        return np.asarray(kernels.iterative_crowding_truncation(np.ascontiguousarray(values), int(size)), dtype=int)
    return np.asarray(select_top_k_crowding(values, int(size)), dtype=int)


def prune(F: FloatArray, C: FloatArray, size: int, kernels: SelectionKernels | None = None) -> IntArray:
    """The rows of a population of ``size`` or more that GDE3 keeps, ``size`` of them in row order."""
    n = F.shape[0]
    if n <= size:
        return np.arange(n, dtype=int)
    kept: list[IntArray] = []
    count = 0
    for front in constrained_fronts(F, C):
        if count + front.size <= size:
            kept.append(front)
            count += front.size
            if count == size:
                break
            continue
        kept.append(front[crowding_truncation(F[front], size - count, kernels)])
        break
    return np.sort(np.concatenate(kept))


def first_front(F: FloatArray, C: FloatArray) -> IntArray:
    """The rows that no other row constraint-dominates, in row order."""
    if F.shape[0] == 0:
        return np.empty(0, dtype=int)
    return np.asarray(np.flatnonzero(~constraint_dominance_matrix(F, C).any(axis=0)), dtype=int)


__all__ = ["constrained_fronts", "crowding_truncation", "first_front", "prune"]
