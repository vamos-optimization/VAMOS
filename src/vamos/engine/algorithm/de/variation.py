"""The trial vectors of DE: a strategy, the binomial crossover and the repair of the bounds.

``x_b`` is the best vector of the population, and ``r1``, ``r2`` and ``r0`` are drawn uniformly, mutually different and
different from the target ``i`` (Zhang and Sanderson, 2009, Eqs. 1 to 4):

- ``rand/1``: ``x_r0 + F (x_r1 - x_r2)``
- ``best/1``: ``x_b + F (x_r1 - x_r2)``
- ``current-to-best/1``: ``x_i + F (x_b - x_i) + F (x_r1 - x_r2)``

The draws come from the run's generator for the whole population at once: ``r1``, ``r2`` and, for ``rand/1``, ``r0``;
``j_rand``; then the uniforms of the crossover. GDE3 draws the same vectors in the same order.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

from vamos.engine.algorithm.components.trial_repair import TrialRepair
from vamos.engine.variation.differential import binomial_mask, donor_places, draw_donors

if TYPE_CHECKING:
    from vamos.foundation.kernel.single_objective_kernels import SingleObjectiveKernels

FloatArray = NDArray[np.float64]


def trial_vectors(X: FloatArray, best: int, strategy: str, cr: float, f: float, rng: np.random.Generator) -> FloatArray:
    """One trial vector per row of ``X``, before any repair; ``best`` is the row of the best vector."""
    n, n_var = X.shape
    if strategy == "rand/1/bin":
        r1, r2, r0 = draw_donors(n, rng, 3)
        base = X[r0]
    else:
        r1, r2 = draw_donors(n, rng, 2)
        base = X[best] if strategy == "best/1/bin" else X + f * (X[best] - X)
    mutant = base + f * (X[r1] - X[r2])
    return np.asarray(np.where(binomial_mask(n, n_var, cr, rng), mutant, X), dtype=np.float64)


class DEVariation:
    """The trial vectors of a DE configuration, inside the bounds. ``kernels`` computes the same ones, compiled."""

    def __init__(self, config: dict[str, Any], xl: NDArray[Any], xu: NDArray[Any], kernels: SingleObjectiveKernels | None = None) -> None:
        self.cr = float(config["cr"])
        self.f = float(config["f"])
        self.strategy = str(config["strategy"])
        self._repair = TrialRepair(config.get("repair"), xl, xu)
        self._kernels = kernels

    def trials(self, X: FloatArray, best: int, rng: np.random.Generator) -> FloatArray:
        """One trial vector per row of ``X``."""
        if self._kernels is None:
            return self._repair(trial_vectors(X, best, self.strategy, self.cr, self.f, rng), X, rng)
        n, n_var = X.shape
        places = np.stack(donor_places(n, rng, 3 if self.strategy == "rand/1/bin" else 2))
        plus, minus, *random_base = self._kernels.distinct_donors(places)
        best_row = np.full(n, best, dtype=np.int64)
        itself = np.arange(n, dtype=np.int64)
        nowhere = np.full(n, -1, dtype=np.int64)
        base = random_base[0] if random_base else best_row if self.strategy == "best/1/bin" else itself
        goal = best_row if self.strategy == "current-to-best/1/bin" else nowhere
        f, cr = np.full(n, self.f), np.full(n, self.cr)
        return self._repair.compiled_trials(self._kernels, X, np.empty((0, n_var)), (base, goal, plus, minus), f, cr, rng)


__all__ = ["DEVariation", "trial_vectors"]
