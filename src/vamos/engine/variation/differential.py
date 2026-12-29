"""The draws of differential evolution, which its variants share: the donors of each target vector and the crossover mask."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

IntArray = NDArray[np.int64]


def donor_places(n: int, rng: np.random.Generator, count: int = 3, size: int | None = None) -> list[IntArray]:
    """The random numbers of :func:`draw_donors`: the place of the ``k``-th index among the ``n - 1 - k`` not yet taken.

    One for each of the ``n`` target vectors, or for ``size`` of them.
    """
    if n <= count:
        raise ValueError(f"Differential evolution with {count} donors needs at least {count + 1} vectors, got {n}.")
    return [rng.integers(0, n - 1 - k, size=n if size is None else size, dtype=np.int64) for k in range(count)]


def draw_donors(n: int, rng: np.random.Generator, count: int = 3, targets: IntArray | None = None) -> tuple[IntArray, ...]:
    """``count`` indices for each of ``n > count`` target vectors, or only for ``targets``: mutually different and different from the target.

    Each ordered choice of the other ``n - 1`` indices is equally likely. The ``k``-th index is
    drawn among the ``n - 1 - k`` indices not yet taken by its row and mapped past the taken ones.
    """
    taken = (np.arange(n, dtype=np.int64) if targets is None else targets).reshape(-1, 1)
    donors: list[IntArray] = []
    for index in donor_places(n, rng, count, taken.shape[0]):
        for column in np.sort(taken, axis=1).T:
            index = index + (index >= column)
        donors.append(index)
        taken = np.column_stack([taken, index])
    return tuple(donors)


def binomial_mask(n: int, n_var: int, cr: float | NDArray[np.float64], rng: np.random.Generator) -> NDArray[np.bool_]:
    """The components of ``n`` trial vectors that the binomial crossover takes from the mutant.

    Each one with probability ``cr``, and one drawn uniformly per vector always (``j_rand``). ``j_rand`` is drawn first.
    A column of ``n`` values gives each vector its own ``cr``.
    """
    j_rand = rng.integers(0, n_var, size=n, dtype=np.int64)
    mask = rng.random((n, n_var)) < cr
    mask[np.arange(n), j_rand] = True
    return mask


__all__ = ["binomial_mask", "donor_places", "draw_donors"]
