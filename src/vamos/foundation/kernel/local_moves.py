"""Neighbourhoods of permutations and bit strings: their moves in order or at random, and how to make one.

A move is a pair of positions ``(i, j)``. The functions are plain Python over scalars and one array, which Numba
also compiles, so the reference search and the compiled one run the same code. Development after 1.6.0: new.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import cache
from types import MappingProxyType

import numpy as np
from numpy.typing import NDArray

IntArray = NDArray[np.int64]
# Two attributes of a solution, each a row and a column of a memory.
Attributes = tuple[int, int, int, int]


@dataclass(frozen=True)
class Neighborhood:
    """The distinct moves of a solution with ``n`` variables, in a fixed cyclic order.

    ``size(n)`` counts them, ``first`` is the first one, ``next_move(n, i, j)`` gives the one after ``(i, j)`` and
    returns to ``first`` after the last, and ``apply(x, i, j)`` makes the move in place. ``random_move(n, u, v)`` turns
    two numbers drawn uniformly from [0, 1) into a move, every one with the same probability; it is called only when
    ``size(n)`` is positive.

    A memory of what the search has seen records *attributes*: an item in a position, an edge of the tour or the value of
    a bit. ``lost(x, i, j)`` and ``gained(x, i, j)`` are the two that the move takes from ``x`` and the two that it gives
    it, or one of them twice, as rows and columns of an array of shape ``memory_shape(n)``.

    The functions with ``n`` or ``x`` must compile with Numba to be used by its engine.
    """

    name: str
    encodings: tuple[str, ...]
    size: Callable[[int], int]
    first: tuple[int, int]
    next_move: Callable[[int, int, int], tuple[int, int]]
    apply: Callable[[IntArray, int, int], None]
    random_move: Callable[[int, float, float], tuple[int, int]]
    lost: Callable[[IntArray, int, int], Attributes]
    gained: Callable[[IntArray, int, int], Attributes]
    memory_shape: Callable[[int], tuple[int, int]]


def _square(n: int) -> tuple[int, int]:
    return n, n


def _two_opt_size(n: int) -> int:
    return n * (n - 3) // 2 if n > 3 else 0


def _two_opt_next(n: int, i: int, j: int) -> tuple[int, int]:
    # Edges (i, i + 1) and (j, j + 1) must not share a city; edge n - 1 joins the last city to the first.
    last = n - 2 if i == 0 else n - 1
    if j < last:
        return i, j + 1
    if i + 3 < n:
        return i + 1, i + 3
    return 0, 2


def _two_opt_random(n: int, u: float, v: float) -> tuple[int, int]:
    # Any edge and any of the n - 3 that do not touch it: each pair of edges comes out in its two orders.
    i = int(u * n)
    j = (i + 2 + int(v * (n - 3))) % n
    return (i, j) if i < j else (j, i)


def _two_opt_apply(x: IntArray, i: int, j: int) -> None:
    a, b = i + 1, j
    while a < b:
        x[a], x[b] = x[b], x[a]
        a += 1
        b -= 1


def _two_opt_lost(x: IntArray, i: int, j: int) -> Attributes:
    # An edge is its two cities, the smaller one first.
    a, b, c, d = x[i], x[i + 1], x[j], x[0 if j + 1 == x.shape[0] else j + 1]
    return min(a, b), max(a, b), min(c, d), max(c, d)


def _two_opt_gained(x: IntArray, i: int, j: int) -> Attributes:
    a, b, c, d = x[i], x[i + 1], x[j], x[0 if j + 1 == x.shape[0] else j + 1]
    return min(a, c), max(a, c), min(b, d), max(b, d)


def _swap_size(n: int) -> int:
    return n * (n - 1) // 2


def _swap_next(n: int, i: int, j: int) -> tuple[int, int]:
    if j + 1 < n:
        return i, j + 1
    if i + 2 < n:
        return i + 1, i + 2
    return 0, 1


def _swap_random(n: int, u: float, v: float) -> tuple[int, int]:
    i = int(u * n)
    j = int(v * (n - 1))
    return (j, i) if j < i else (i, j + 1)


def _swap_apply(x: IntArray, i: int, j: int) -> None:
    x[i], x[j] = x[j], x[i]


def _swap_lost(x: IntArray, i: int, j: int) -> Attributes:
    return x[i], i, x[j], j


def _swap_gained(x: IntArray, i: int, j: int) -> Attributes:
    return x[i], j, x[j], i


def _insertion_size(n: int) -> int:
    return (n - 1) * (n - 1) if n > 1 else 0


def _insertion_next(n: int, i: int, j: int) -> tuple[int, int]:
    # Taking the item at i to i - 1 gives the same solution as taking the one at i - 1 to i, which comes first.
    j += 1
    if j == i - 1:
        j += 2
    if j < n and j != i:
        return i, j
    i += 1
    if i >= n:
        return 0, 1
    if i == 1:
        return (1, 2) if n > 2 else (0, 1)
    return i, 0


def _insertion_random(n: int, u: float, v: float) -> tuple[int, int]:
    # Item 0 goes to n - 1 places and each of the others to n - 2, all but its own and the one before it.
    move = int(u * ((n - 1) * (n - 1)))
    if move < n - 1:
        return 0, move + 1
    move -= n - 1
    i, j = 1 + move // (n - 2), move % (n - 2)
    return i, (j if j < i - 1 else j + 2)


def _insertion_apply(x: IntArray, i: int, j: int) -> None:
    item = x[i]
    step = 1 if j > i else -1
    while i != j:
        x[i] = x[i + step]
        i += step
    x[j] = item


def _insertion_lost(x: IntArray, i: int, j: int) -> Attributes:
    # Between neighbouring positions, the move is also an insertion of the other item.
    other = j if j == i + 1 else i
    return x[i], i, x[other], other


def _insertion_gained(x: IntArray, i: int, j: int) -> Attributes:
    return (x[i], j, x[j], i) if j == i + 1 else (x[i], j, x[i], j)


def _flip_size(n: int) -> int:
    return n


def _flip_next(n: int, i: int, j: int) -> tuple[int, int]:
    return (i + 1, i + 1) if i + 1 < n else (0, 0)


def _flip_random(n: int, u: float, v: float) -> tuple[int, int]:
    i = int(u * n)
    return i, i


def _flip_apply(x: IntArray, i: int, j: int) -> None:
    x[i] = 1 - x[i]


def _flip_lost(x: IntArray, i: int, j: int) -> Attributes:
    return x[i], i, x[i], i


def _flip_gained(x: IntArray, i: int, j: int) -> Attributes:
    return 1 - x[i], i, 1 - x[i], i


def _flip_memory_shape(n: int) -> tuple[int, int]:
    return 2, n


@cache
def neighborhoods() -> Mapping[str, Neighborhood]:
    """The built-in neighbourhoods by name."""
    items = (
        # Reverse the cities after position i up to position j of a closed tour, which replaces two edges.
        Neighborhood(
            "two_opt",
            ("permutation",),
            _two_opt_size,
            (0, 2),
            _two_opt_next,
            _two_opt_apply,
            _two_opt_random,
            _two_opt_lost,
            _two_opt_gained,
            _square,
        ),
        # Exchange the items at positions i < j.
        Neighborhood(
            "swap", ("permutation",), _swap_size, (0, 1), _swap_next, _swap_apply, _swap_random, _swap_lost, _swap_gained, _square
        ),
        # Take the item at position i out and put it at position j.
        Neighborhood(
            "insertion",
            ("permutation",),
            _insertion_size,
            (0, 1),
            _insertion_next,
            _insertion_apply,
            _insertion_random,
            _insertion_lost,
            _insertion_gained,
            _square,
        ),
        # Change the bit at position i; j repeats i.
        Neighborhood(
            "bit_flip", ("binary",), _flip_size, (0, 0), _flip_next, _flip_apply, _flip_random, _flip_lost, _flip_gained, _flip_memory_shape
        ),
    )
    return MappingProxyType({item.name: item for item in items})


__all__ = ["Neighborhood", "neighborhoods"]
