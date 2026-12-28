"""The perturbations of ILS. Each one returns a changed copy of a solution. Development after 1.6.0: new."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
from numpy.typing import NDArray

IntArray = NDArray[np.int64]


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


def swaps(x: IntArray, strength: int, rng: np.random.Generator) -> IntArray:
    """Exchange the items at two different random positions, ``strength`` times."""
    y = x.copy()
    if y.shape[0] > 1:
        for _ in range(strength):
            i, j = rng.choice(y.shape[0], size=2, replace=False)
            y[i], y[j] = y[j], y[i]
    return y


def bit_flips(x: IntArray, strength: int, rng: np.random.Generator) -> IntArray:
    """Change ``strength`` different random bits, or all of them when there are fewer."""
    y = x.copy()
    bits = rng.choice(y.shape[0], size=min(strength, y.shape[0]), replace=False)
    y[bits] = 1 - y[bits]
    return y


def perturb(x: IntArray, perturbation: tuple[str, Mapping[str, Any]], rng: np.random.Generator) -> IntArray:
    """``x`` changed by the ``(name, parameters)`` of an :class:`~vamos.engine.algorithm.config.ILSConfig`."""
    name, params = perturbation
    if name == "double_bridge":
        return double_bridge(x, rng)
    if name == "swap":
        return swaps(x, int(params["strength"]), rng)
    if name == "bit_flip":
        return bit_flips(x, int(params["strength"]), rng)
    raise ValueError(f"Unknown perturbation '{name}'.")


__all__ = ["bit_flips", "double_bridge", "perturb", "swaps"]
