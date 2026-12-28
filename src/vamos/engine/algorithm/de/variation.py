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

from vamos.engine.config.variation import ensure_operator_tuple
from vamos.engine.operators.policies.real_repair import resolve_policy_repair
from vamos.engine.variation.differential import binomial_mask, draw_donors
from vamos.engine.variation.helpers import ensure_supported_repair_name

if TYPE_CHECKING:
    from vamos.engine.variation.protocol import RepairOperator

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
    """The trial vectors of a DE configuration, inside the bounds."""

    def __init__(self, config: dict[str, Any], xl: NDArray[Any], xu: NDArray[Any]) -> None:
        self.cr = float(config["cr"])
        self.f = float(config["f"])
        self.strategy = str(config["strategy"])
        self.xl = np.asarray(xl, dtype=np.float64)
        self.xu = np.asarray(xu, dtype=np.float64)
        repair = config.get("repair") or "auto"
        self._repair: RepairOperator | None = None
        if repair != "auto":
            name, params = ensure_operator_tuple(repair, key="repair")
            self._repair = resolve_policy_repair("real", (ensure_supported_repair_name("real", name), dict(params)))

    def trials(self, X: FloatArray, best: int, rng: np.random.Generator) -> FloatArray:
        """One trial vector per row of ``X``."""
        trial = trial_vectors(X, best, self.strategy, self.cr, self.f, rng)
        if self._repair is not None:
            return np.asarray(self._repair(trial, self.xl, self.xu, rng), dtype=np.float64)
        # Halfway between the violated bound and the target vector.
        trial = np.where(trial < self.xl, (self.xl + X) / 2.0, trial)
        return np.asarray(np.where(trial > self.xu, (self.xu + X) / 2.0, trial), dtype=np.float64)


__all__ = ["DEVariation", "trial_vectors"]
