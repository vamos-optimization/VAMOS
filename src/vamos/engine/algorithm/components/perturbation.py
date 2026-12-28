"""Random changes of a solution, from which a search goes on. Each one returns a changed copy. Development after 1.6.0: new."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from vamos.foundation.kernel.local_moves import neighborhoods

IntArray = NDArray[np.int64]

# How many times to look for a tour without the edges cut. Each time succeeds with probability 0.1 or more, except with
# a handful of cities, where there may be none.
_TRIES = 100


def double_bridge(x: IntArray, rng: np.random.Generator) -> IntArray:
    """Cut four random edges of the closed tour ``x`` and join its parts A, B, C and D as A, D, C, B, none reversed.

    It is the move of O. Martin, S. W. Otto and E. W. Felten, "Large-step Markov chains for the traveling salesman
    problem," Complex Systems, vol. 5, no. 3, pp. 299-326, 1991, with every choice of four edges equally likely. The
    order A, C, B, D, often given for it, keeps the edge from D to A, so it changes only three. A tour of fewer than four
    cities, which has no four edges to cut, stays as it is.
    """
    if x.shape[0] < 4:
        return x.copy()
    # Cut k is the edge after position k; A is what remains outside the cuts, around the end of the array.
    first, second, third, fourth = np.sort(rng.choice(x.shape[0], size=4, replace=False)) + 1
    return np.concatenate([x[:first], x[third:fourth], x[second:third], x[first:second], x[fourth:]])


def k_opt(x: IntArray, strength: int, rng: np.random.Generator) -> IntArray:
    """Replace ``strength`` random edges of the closed tour ``x``: a random tour that shares all its other edges.

    It cuts the edges and joins the parts in a random order, each in a random direction, until no edge cut comes back.
    """
    n = x.shape[0]
    size = min(strength, n)
    if n < 4 or size < 2:
        return x.copy()
    after, before = np.empty(n, dtype=np.int64), np.empty(n, dtype=np.int64)
    after[x], before[x] = np.roll(x, -1), np.roll(x, 1)
    y = x
    for _ in range(_TRIES):
        # Cut k is the edge after position k. The part outside the cuts, around the end of the array, stays where it is.
        cuts = np.sort(rng.choice(n, size=size, replace=False)) + 1
        outer, *parts, last = np.split(x, cuts)
        order, backwards = rng.permutation(size - 1), rng.random(size - 1) < 0.5
        moved = [parts[k][::-1] if back else parts[k] for k, back in zip(order, backwards, strict=True)]
        y = np.concatenate([outer, *moved, last])
        ends = np.array([outer[-1], *(part[-1] for part in moved)])
        starts = np.array([*(part[0] for part in moved), x[cuts[-1] % n]])
        if not np.any((after[ends] == starts) | (before[ends] == starts)):
            break
    return y


def swaps(x: IntArray, strength: int, rng: np.random.Generator) -> IntArray:
    """Exchange the items at two different random positions, ``strength`` times."""
    y = x.copy()
    if y.shape[0] > 1:
        for _ in range(strength):
            i, j = rng.choice(y.shape[0], size=2, replace=False)
            y[i], y[j] = y[j], y[i]
    return y


def insertions(x: IntArray, strength: int, rng: np.random.Generator) -> IntArray:
    """Take a random item out and put it at another random position, ``strength`` times."""
    y, moves = x.copy(), neighborhoods()["insertion"]
    if y.shape[0] > 1:
        for u, v in rng.random((strength, 2)).tolist():
            moves.apply(y, *moves.random_move(y.shape[0], u, v))
    return y


def bit_flips(x: IntArray, strength: int, rng: np.random.Generator) -> IntArray:
    """Change ``strength`` different random bits, or all of them when there are fewer."""
    y = x.copy()
    bits = rng.choice(y.shape[0], size=min(strength, y.shape[0]), replace=False)
    y[bits] = 1 - y[bits]
    return y


def perturb(x: IntArray, name: str, strength: int, rng: np.random.Generator) -> IntArray:
    """``x`` after the change called ``name``; ``"double_bridge"`` has no ``strength``."""
    if name == "double_bridge":
        return double_bridge(x, rng)
    if name not in _CHANGES:
        raise ValueError(f"Unknown perturbation '{name}'.")
    return _CHANGES[name](x, strength, rng)


_CHANGES = {"k_opt": k_opt, "swap": swaps, "insertion": insertions, "bit_flip": bit_flips}

__all__ = ["bit_flips", "double_bridge", "insertions", "k_opt", "perturb", "swaps"]
