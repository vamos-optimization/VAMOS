"""The compiled integer operators: SBX and polynomial mutation, which change one variable after another.

The references are the functions of ``vamos.engine.operators.impl.integer``. Development after 1.6.0: new.
"""

from __future__ import annotations

from functools import cache
from typing import Any

import numpy as np
from numpy.typing import NDArray

from .numba_ops import njit

Integers = NDArray[np.integer[Any]]
FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]


@njit(cache=True)
def _spread(draw: float, distance: float, difference: float, eta: float) -> float:
    """How far a child goes, as a share of the difference between its parents, with a bound at ``distance``."""
    beta = 1.0 + (2.0 * distance / difference)
    alpha = 2.0 - beta ** (-(eta + 1.0))
    if draw <= 1.0 / alpha:
        return float((draw * alpha) ** (1.0 / (eta + 1.0)))
    return float((1.0 / (2.0 - draw * alpha)) ** (1.0 / (eta + 1.0)))


@njit(cache=True)
def sbx_crossover(pairs: Integers, active: IntArray, eta: float, lower: FloatArray, upper: FloatArray, rng: np.random.Generator) -> None:
    """SBX of the pairs ``active``, in place. How many numbers it draws depends on the parents, so it takes the generator."""
    for row in active:
        for j in range(pairs.shape[2]):
            if rng.random() > 0.5:
                continue
            first, second = float(pairs[row, 0, j]), float(pairs[row, 1, j])
            if abs(first - second) <= 1.0e-14:
                continue
            low, high = min(first, second), max(first, second)
            draw = rng.random()
            below = 0.5 * (low + high - _spread(draw, low - lower[j], high - low, eta) * (high - low))
            above = 0.5 * (low + high + _spread(draw, upper[j] - high, high - low, eta) * (high - low))
            below = np.rint(min(max(below, lower[j]), upper[j]))
            above = np.rint(min(max(above, lower[j]), upper[j]))
            swapped = rng.random() <= 0.5
            pairs[row, 0, j] = above if swapped else below
            pairs[row, 1, j] = below if swapped else above


@njit(cache=True)
def polynomial_mutation(
    X: Integers, rows: IntArray, columns: IntArray, draws: FloatArray, eta: float, lower: FloatArray, upper: FloatArray, min_step: int
) -> None:
    """The polynomial mutation of the variables at ``rows`` and ``columns``, in place, each with its number of ``draws``."""
    power = 1.0 / (eta + 1.0)
    for k in range(rows.shape[0]):
        i, j, draw = rows[k], columns[k], draws[k]
        old, low, high = float(X[i, j]), lower[j], upper[j]
        if high <= low:
            X[i, j] = int(low)
            continue
        if draw <= 0.5:
            inside = 1.0 - (old - low) / (high - low)
            move = (2.0 * draw + (1.0 - 2.0 * draw) * inside ** (eta + 1.0)) ** power - 1.0
        else:
            inside = 1.0 - (high - old) / (high - low)
            move = 1.0 - (2.0 * (1.0 - draw) + 2.0 * (draw - 0.5) * inside ** (eta + 1.0)) ** power
        moved = np.rint(min(max(old + move * (high - low), low), high))
        if abs(moved - old) < min_step:
            step = -min_step if draw <= 0.5 else min_step
            if (old <= low and step < 0) or (old >= high and step > 0):
                step = -step
            moved = min(max(old + step, low), high)
        X[i, j] = int(moved)


class NumbaIntegerKernels:
    """The compiled integer operators, exposed as ``VariationKernels.integers``."""

    def __init__(self) -> None:
        self.sbx_crossover = sbx_crossover
        self.polynomial_mutation = polynomial_mutation


@cache
def numba_integer_kernels() -> NumbaIntegerKernels:
    """Shared compiled integer operators (created on first use, not at import)."""
    return NumbaIntegerKernels()


__all__ = ["NumbaIntegerKernels", "numba_integer_kernels"]
