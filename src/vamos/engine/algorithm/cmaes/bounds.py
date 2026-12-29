"""The bounds of CMA-ES: a solution outside them is evaluated at the closest one inside, with a penalty for the distance.

References:
    N. Hansen, A. S. P. Niederberger, L. Guzzella, and P. Koumoutsakos, "A Method for Handling Uncertainty in Evolutionary
    Optimization With an Application to Feedback Control of Combustion," IEEE Transactions on Evolutionary Computation,
    vol. 13, no. 1, pp. 180-197, 2009, doi:10.1109/TEVC.2008.924423, section IV-B.

    N. Hansen, "Errata/Addenda" for that paper, November 23, 2011, which correct the growth of the weights and also
    let them decrease: https://www.cmap.polytechnique.fr/~nikolaus.hansen/TEC2009online.pdf.
"""

from __future__ import annotations

import math
from collections import deque

import numpy as np
from numpy.typing import NDArray

from .distribution import SearchDistribution
from .quantiles import median, quartiles

FloatArray = NDArray[np.float64]


class BoundaryPenalty:
    """The penalty of the addendum of 2011, for bounds of 0 and 1.

    The penalty of a point is the mean of the squares of its distances to the bounds, each with a weight. The weights are
    set when the mean of the distribution leaves the bounds for the first time, from the spread of the fitness for a step
    of the distribution. That of a variable grows while the mean is far outside, and falls when it is much larger than the
    recent spreads.
    """

    def __init__(self, n: int, pop_size: int) -> None:
        self.weights = np.zeros(n)
        self.generation = 0
        self._spreads: deque[float] = deque(maxlen=20 + math.ceil(3 * n / pop_size))

    def __call__(self, U: FloatArray, fitness: FloatArray, distribution: SearchDistribution) -> FloatArray:
        """The fitness of the points ``U`` of one generation with their penalties; ``fitness`` is that of the repaired ones."""
        self.generation += 1
        n, mean, mu_eff = U.shape[1], distribution.mean, distribution.parameters.mu_eff
        low, high = quartiles(fitness.tolist())
        spread = (high - low) / (distribution.sigma**2 * float(np.diag(distribution.C).mean()))
        if math.isfinite(spread):
            self._spreads.append(spread)
        outside = np.abs(mean - np.clip(mean, 0.0, 1.0))
        # A flat fitness gives no scale: the weights wait for one.
        if outside.any() and 0.0 < spread < math.inf and (self.generation == 2 or not self.weights.any()):
            self.weights = np.full(n, 2 * spread)
        if not self.weights.any():
            return fitness

        rate = min(1.0, mu_eff / (10 * n)) / 2
        excess = outside / distribution.deviations - 3 * max(1.0, math.sqrt(n) / mu_eff)
        self.weights = self.weights * np.exp(rate * np.tanh(np.maximum(0.0, excess) / 3))
        heavy = self.weights > 5 * median(self._spreads)
        self.weights = np.where(heavy, self.weights * math.exp(-2 / 3 * rate), self.weights)
        return np.asarray(fitness + ((U - np.clip(U, 0.0, 1.0)) ** 2 * self.weights).mean(axis=1), dtype=np.float64)


__all__ = ["BoundaryPenalty"]
