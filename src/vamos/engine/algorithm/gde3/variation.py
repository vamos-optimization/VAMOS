"""GDE3's variation: DE/rand/1/bin (Kukkonen and Lampinen, 2005, Eq. 2), then the repair of the bounds.

For each target vector ``x_i``, three indices ``r1``, ``r2`` and ``r3`` are drawn uniformly, mutually
different and different from ``i``, and a variable ``j_rand`` uniformly; the trial vector takes
``x_r3 + F (x_r1 - x_r2)`` in each variable ``j`` with ``rand_j < CR`` or ``j = j_rand``, and ``x_i``
in the others. The base vector ``x_r3`` is not the target ``x_i``. VAMOS's ``de`` operator, which
MOEA/D, PPS, CCMO and CMOEA-MS use, crosses ``x_i + F (a - b)`` with ``x_i`` itself, and ToP's
DE/rand/1/bin crosses the mutant with its base vector and forces no ``j_rand``, so GDE3 draws and
crosses its own vectors here.

The draws come from the run's generator in this order, for the whole population at once: ``r1``,
``r2`` and ``r3`` (``n`` integers each), ``j_rand`` (``n`` integers), then the ``n x D`` uniforms
``rand_j``; the repair draws after them, when it draws at all.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

from vamos.engine.operators.policies.real_repair import resolve_policy_repair

if TYPE_CHECKING:
    from vamos.engine.variation.protocol import RepairConfigValue, RepairOperator

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]


def draw_donors(n: int, rng: np.random.Generator) -> tuple[IntArray, IntArray, IntArray]:
    """``r1``, ``r2`` and ``r3`` for each of ``n >= 4`` target vectors: mutually different and different from the target.

    Each ordered triple of the other ``n - 1`` indices is equally likely. The ``k``-th index is
    drawn among the ``n - 1 - k`` indices not yet taken by its row and mapped past the taken ones.
    """
    if n < 4:
        raise ValueError(f"DE/rand/1/bin needs at least 4 vectors, got {n}.")
    taken = np.arange(n, dtype=np.int64).reshape(n, 1)
    donors: list[IntArray] = []
    for k in range(3):
        index = rng.integers(0, n - 1 - k, size=n, dtype=np.int64)
        for column in np.sort(taken, axis=1).T:
            index = index + (index >= column)
        donors.append(index)
        taken = np.column_stack([taken, index])
    return donors[0], donors[1], donors[2]


def de_rand_1_bin(X: FloatArray, cr: float, f: float, rng: np.random.Generator) -> FloatArray:
    """The trial vectors of DE/rand/1/bin for every row of ``X`` (Eq. 2), before any repair."""
    population = np.asarray(X, dtype=np.float64)
    n, n_var = population.shape
    r1, r2, r3 = draw_donors(n, rng)
    j_rand = rng.integers(0, n_var, size=n, dtype=np.int64)
    crossed = rng.random((n, n_var)) < cr
    crossed[np.arange(n), j_rand] = True
    mutant = population[r3] + f * (population[r1] - population[r2])
    return np.asarray(np.where(crossed, mutant, population), dtype=np.float64)


class GDE3Variation:
    """DE/rand/1/bin with GDE3's ``cr`` and ``f``, followed by the configured real repair (clipping by default)."""

    def __init__(self, cr: float, f: float, xl: NDArray[Any], xu: NDArray[Any], repair: RepairConfigValue = "auto") -> None:
        self.cr = float(cr)
        self.f = float(f)
        self.xl = np.asarray(xl, dtype=np.float64)
        self.xu = np.asarray(xu, dtype=np.float64)
        repair_op = resolve_policy_repair("real", repair)
        if repair_op is None:  # pragma: no cover - the real encoding always resolves a repair
            raise ValueError("GDE3 needs a repair operator for real variables.")
        self.repair_op: RepairOperator = repair_op

    def trials(self, X: FloatArray, rng: np.random.Generator) -> FloatArray:
        """One trial vector per row of ``X``, in the bounds."""
        trial = de_rand_1_bin(X, self.cr, self.f, rng)
        return np.asarray(self.repair_op(trial, self.xl, self.xu, rng), dtype=np.float64)


__all__ = ["GDE3Variation", "de_rand_1_bin", "draw_donors"]
