"""When CMA-ES has converged or stalled, so that a restart is worth more than another generation.

They are the criteria of Hansen's tutorial (2016), appendix B.3, most of them from Auger and Hansen (2005).
"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray

from .distribution import SearchDistribution
from .quantiles import median

FloatArray = NDArray[np.float64]

TOL_FUN = 1e-12
TOL_X = 1e-12
TOL_X_UP = 1e4
LARGEST_CONDITION = 1e14
LONGEST_HISTORY = 20_000


class StoppingCriteria:
    """The criteria for one start of CMA-ES with ``n`` variables, ``pop_size`` and a first step size ``sigma``."""

    def __init__(self, n: int, pop_size: int, sigma: float) -> None:
        self.sigma = float(sigma)
        self._recent = 10 + math.ceil(30 * n / pop_size)
        self._shortest = 120 + math.ceil(30 * n / pop_size)
        self._best: list[float] = []
        self._median: list[float] = []

    def __call__(self, fitness: FloatArray, distribution: SearchDistribution) -> str | None:
        """The name of the criterion that the adapted distribution meets, or ``None``.

        ``fitness`` is that of the generation it adapted to.
        """
        self._best.append(float(fitness.min()))
        self._median.append(median(fitness.tolist()))
        return self._by_fitness(fitness) or self._by_distribution(distribution)

    def _by_fitness(self, fitness: FloatArray) -> str | None:
        if len(self._best) >= self._recent:
            recent = self._best[-self._recent :]
            lowest, highest = min(recent), max(recent)
            if lowest == highest:
                return "EqualFunValues"
            if max(highest, float(fitness.max())) - min(lowest, float(fitness.min())) < TOL_FUN:
                return "TolFun"
        generations = len(self._best)
        if generations >= self._shortest:
            length = min(max(generations // 5, self._shortest), LONGEST_HISTORY)
            if _stagnates(self._best[-length:]) and _stagnates(self._median[-length:]):
                return "Stagnation"
        return None

    def _by_distribution(self, d: SearchDistribution) -> str | None:
        smallest, largest = float(d.D.min()), float(d.D.max())
        if not smallest > 0 or (largest / smallest) ** 2 > LARGEST_CONDITION:
            return "ConditionCov"
        if d.sigma * largest > TOL_X_UP * self.sigma:
            return "TolXUp"
        deviations = d.deviations
        limit = TOL_X * self.sigma
        if (deviations < limit).all() and (d.sigma * np.abs(d.path_c) < limit).all():
            return "TolX"
        axis = d.generation % d.mean.shape[0]
        if (d.mean == d.mean + 0.1 * d.sigma * d.D[axis] * d.B[:, axis]).all():
            return "NoEffectAxis"
        if (d.mean == d.mean + 0.2 * deviations).any():
            return "NoEffectCoord"
        return None


def _stagnates(history: list[float]) -> bool:
    """Whether the median of the last 30 % of the values is not better than that of the first 30 %."""
    part = max(1, math.ceil(0.3 * len(history)))
    return median(history[-part:]) >= median(history[:part])


__all__ = ["StoppingCriteria"]
