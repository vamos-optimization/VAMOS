"""The trial vectors of SHADE and L-SHADE: the current-to-pbest/1/bin strategy of JADE, with its archive.

``v_i = x_i + F_i (x_pbest - x_i) + F_i (x_r1 - x_r2)``, crossed with ``x_i`` by the binomial crossover with ``CR_i``.
``x_pbest`` is one of the best vectors of the population, ``x_r1`` a vector of the population and ``x_r2`` one of the
population or the archive, both different from each other and from ``x_i`` (Tanabe and Fukunaga, 2013, Eq. 7).
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from vamos.engine.variation.differential import binomial_mask

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]


def draw_vectors(
    n: int, archived: int, ranking: NDArray[Any], top: NDArray[np.int64], rng: np.random.Generator
) -> tuple[IntArray, IntArray, IntArray]:
    """The rows of ``x_pbest``, ``x_r1`` and ``x_r2`` for each of ``n`` target vectors; those of the archive go after ``n``."""
    target = np.arange(n, dtype=np.int64)
    pbest = np.asarray(ranking[rng.integers(0, top)], dtype=np.int64)
    # Among the others, and mapped past the vectors already taken.
    r1 = rng.integers(0, n - 1, size=n)
    r1 = r1 + (r1 >= target)
    r2 = rng.integers(0, n + archived - 2, size=n)
    r2 = r2 + (r2 >= np.minimum(target, r1))
    r2 = r2 + (r2 >= np.maximum(target, r1))
    return pbest, r1, r2


def current_to_pbest_1_bin(
    X: FloatArray,
    archive: FloatArray,
    ranking: NDArray[Any],
    top: NDArray[np.int64],
    cr: FloatArray,
    f: FloatArray,
    rng: np.random.Generator,
) -> FloatArray:
    """One trial vector per row of ``X``, before any repair.

    ``ranking`` has the rows from the best to the worst, and ``x_pbest`` of the target ``i`` is uniform among the first
    ``top[i]``. It may be the target, ``x_r1`` or ``x_r2``. The draws come for the whole population at once: ``x_pbest``,
    ``r1``, ``r2``, the variable that always crosses and the uniforms of the crossover.
    """
    n, n_var = X.shape
    pbest, r1, r2 = draw_vectors(n, archive.shape[0], ranking, top, rng)
    pool = np.concatenate([X, archive]) if archive.shape[0] else X
    step = f[:, None]
    mutant = X + step * (X[pbest] - X) + step * (X[r1] - pool[r2])
    return np.asarray(np.where(binomial_mask(n, n_var, cr[:, None], rng), mutant, X), dtype=np.float64)


__all__ = ["current_to_pbest_1_bin", "draw_vectors"]
