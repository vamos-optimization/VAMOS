"""The compiled permutation operators: the changes that the crossovers and the mutations make once their numbers are drawn.

The random numbers come drawn from the run's generator, so the engines take the same ones. The references are the functions
of ``vamos.engine.operators.impl.permutation``. Development after 1.6.0: new.
"""

from __future__ import annotations

from functools import cache
from typing import Any

import numpy as np
from numpy.typing import NDArray

from .numba_ops import njit

PermArray = NDArray[np.integer[Any]]
IntArray = NDArray[np.int64]
BoolArray = NDArray[np.bool_]


@njit(cache=True)
def invalid_row(X: PermArray) -> int:
    """The first row that is not a permutation of ``0..n-1``, or -1."""
    rows, n = X.shape
    seen = np.full(n, -1, dtype=np.int64)
    for i in range(rows):
        for j in range(n):
            item = X[i, j]
            if item < 0 or item >= n or seen[item] == i:
                return i
            seen[item] = i
    return -1


@njit(cache=True)
def order_crossover(pairs: PermArray, active: IntArray, first: IntArray, last: IntArray) -> None:
    """OX of the pairs ``active``, in place, with the segments from ``first`` to ``last``, both included."""
    n = pairs.shape[2]
    parents = np.empty((2, n), dtype=pairs.dtype)
    used = np.empty(n, dtype=np.bool_)
    for row in range(active.shape[0]):
        parents[:] = pairs[active[row]]
        for child in range(2):
            donor, filler = parents[child], parents[1 - child]
            used[:] = False
            for j in range(first[row], last[row] + 1):
                used[donor[j]] = True
            # After the segment and around the end, both in the other parent and in the child.
            place = source = last[row]
            for _ in range(n):
                source = source + 1 if source + 1 < n else 0
                item = filler[source]
                if not used[item]:
                    place = place + 1 if place + 1 < n else 0
                    pairs[active[row], child, place] = item


@njit(cache=True)
def partially_mapped_crossover(pairs: PermArray, active: IntArray, first: IntArray, last: IntArray) -> None:
    """PMX of the pairs ``active``, in place, with the segments from ``first`` to ``last``, both included."""
    n = pairs.shape[2]
    parents = np.empty((2, n), dtype=pairs.dtype)
    mapping = np.empty(n, dtype=np.int64)
    for row in range(active.shape[0]):
        parents[:] = pairs[active[row]]
        for child in range(2):
            own, other = parents[child], parents[1 - child]
            mapping[:] = -1
            for j in range(first[row], last[row] + 1):
                mapping[other[j]] = own[j]
            for j in range(n):
                if first[row] <= j <= last[row]:
                    item = np.int64(other[j])
                else:
                    item = np.int64(own[j])
                    while mapping[item] >= 0:
                        item = mapping[item]
                pairs[active[row], child, j] = item


@njit(cache=True)
def cycle_crossover(pairs: PermArray, active: IntArray, start: IntArray) -> None:
    """The cycle crossover of the pairs ``active``, in place: the parents swap every item but those of the cycle of ``start``."""
    n = pairs.shape[2]
    parents = np.empty((2, n), dtype=pairs.dtype)
    place = np.empty(n, dtype=np.int64)
    for row in range(active.shape[0]):
        parents[:] = pairs[active[row]]
        for j in range(n):
            place[parents[0, j]] = j
        pairs[active[row], 0] = parents[1]
        pairs[active[row], 1] = parents[0]
        j = start[row]
        while True:
            pairs[active[row], 0, j] = parents[0, j]
            pairs[active[row], 1, j] = parents[1, j]
            j = place[parents[1, j]]
            if j == start[row]:
                break


@njit(cache=True)
def position_crossover(pairs: PermArray, active: IntArray, kept: BoolArray) -> None:
    """Position-based crossover of the pairs ``active``, in place; ``kept`` has the places that each pair keeps."""
    n = pairs.shape[2]
    parents = np.empty((2, n), dtype=pairs.dtype)
    used = np.empty(n, dtype=np.bool_)
    for row in range(active.shape[0]):
        parents[:] = pairs[active[row]]
        for child in range(2):
            used[:] = False
            for j in range(n):
                if kept[row, j]:
                    used[parents[child, j]] = True
            place = 0
            for j in range(n):
                item = parents[1 - child, j]
                if not used[item]:
                    while kept[row, place]:
                        place += 1
                    pairs[active[row], child, place] = item
                    place += 1


@njit(cache=True)
def swap_items(X: PermArray, rows: IntArray, first: IntArray, second: IntArray) -> None:
    """Swap two items of each of ``rows``, in place."""
    for k in range(rows.shape[0]):
        row = rows[k]
        X[row, first[k]], X[row, second[k]] = X[row, second[k]], X[row, first[k]]


@njit(cache=True)
def move_items(X: PermArray, rows: IntArray, origin: IntArray, target: IntArray) -> None:
    """Move an item of each of ``rows`` to another place, in place."""
    for k in range(rows.shape[0]):
        row, j = rows[k], origin[k]
        item = X[row, j]
        step = 1 if target[k] > j else -1
        while j != target[k]:
            X[row, j] = X[row, j + step]
            j += step
        X[row, j] = item


@njit(cache=True)
def reverse_segments(X: PermArray, rows: IntArray, first: IntArray, last: IntArray) -> None:
    """Reverse a segment of each of ``rows``, both ends included, in place."""
    for k in range(rows.shape[0]):
        row, low, high = rows[k], first[k], last[k]
        while low < high:
            X[row, low], X[row, high] = X[row, high], X[row, low]
            low += 1
            high -= 1


class NumbaPermutationKernels:
    """The compiled permutation operators, exposed as ``VariationKernels.permutations``."""

    def __init__(self) -> None:
        self.invalid_row = invalid_row
        self.order_crossover = order_crossover
        self.partially_mapped_crossover = partially_mapped_crossover
        self.cycle_crossover = cycle_crossover
        self.position_crossover = position_crossover
        self.swap_items = swap_items
        self.move_items = move_items
        self.reverse_segments = reverse_segments


@cache
def numba_permutation_kernels() -> NumbaPermutationKernels:
    """Shared compiled permutation operators (created on first use, not at import)."""
    return NumbaPermutationKernels()


__all__ = ["NumbaPermutationKernels", "numba_permutation_kernels"]
