"""The normal distribution that CMA-ES samples and adapts: Figure 6 and Table 1 of Hansen's tutorial (2016)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class StrategyParameters:
    """The parameters of the adaptation for ``n`` variables and a population of lambda, by equations 49 to 58.

    ``weights`` has one weight per rank: the first ``mu`` are positive and add up to one, and the others are not positive.
    """

    weights: FloatArray
    mu: int
    mu_eff: float
    c_sigma: float
    d_sigma: float
    c_c: float
    c_1: float
    c_mu: float

    @classmethod
    def default(cls, n: int, pop_size: int) -> StrategyParameters:
        raw = math.log((pop_size + 1) / 2) - np.log(np.arange(1, pop_size + 1))
        mu = pop_size // 2
        positive, negative = raw[:mu], raw[mu:]
        mu_eff = float(positive.sum() ** 2 / (positive**2).sum())
        c_1 = 2 / ((n + 1.3) ** 2 + mu_eff)
        c_mu = min(1 - c_1, 2 * (1 / 4 + mu_eff + 1 / mu_eff - 2) / ((n + 2) ** 2 + mu_eff))
        # The sum of the negative weights: no decay of the covariance matrix, unless it risks being indefinite.
        mu_eff_negative = float(negative.sum() ** 2 / (negative**2).sum())
        limits = (1 + c_1 / c_mu, 1 + 2 * mu_eff_negative / (mu_eff + 2), (1 - c_1 - c_mu) / (n * c_mu))
        c_sigma = (mu_eff + 2) / (n + mu_eff + 5)
        return cls(
            weights=np.concatenate([positive / positive.sum(), min(limits) * negative / -negative.sum()]),
            mu=mu,
            mu_eff=mu_eff,
            c_sigma=c_sigma,
            d_sigma=1 + 2 * max(0.0, math.sqrt((mu_eff - 1) / (n + 1)) - 1) + c_sigma,
            c_c=(4 + mu_eff / n) / (n + 4 + 2 * mu_eff / n),
            c_1=c_1,
            c_mu=c_mu,
        )


class SearchDistribution:
    """The normal distribution ``N(mean, sigma**2 * C)`` with its two evolution paths.

    :meth:`sample` draws steps, and :meth:`adapt` moves and reshapes the distribution with those of a whole population, the
    best first. ``B`` has the principal axes of ``C`` in its columns, and ``D`` the standard deviation along each. They are
    computed again only when ``C`` has changed enough, after ``max(1, floor(1 / (10 n (c_1 + c_mu))))`` generations.
    """

    def __init__(self, mean: FloatArray, sigma: float, pop_size: int) -> None:
        n = mean.shape[0]
        self.parameters = StrategyParameters.default(n, pop_size)
        self.mean = np.array(mean, dtype=np.float64)
        self.sigma = float(sigma)
        self.C = np.eye(n)
        self.B = np.eye(n)
        self.D = np.ones(n)
        self.path_sigma = np.zeros(n)
        self.path_c = np.zeros(n)
        self.generation = 0
        self._length = math.sqrt(n) * (1 - 1 / (4 * n) + 1 / (21 * n**2))  # The expected length of a vector of N(0, I).
        self._lazy = max(1, math.floor(1 / (10 * n * (self.parameters.c_1 + self.parameters.c_mu))))

    @property
    def deviations(self) -> FloatArray:
        """The standard deviation of each variable, ``sigma`` included."""
        return np.asarray(self.sigma * np.sqrt(np.diag(self.C)), dtype=np.float64)

    def sample(self, size: int, rng: np.random.Generator) -> tuple[FloatArray, FloatArray]:
        """``size`` rows ``z`` of ``N(0, I)`` and their steps ``y = B D z``; the points are ``mean + sigma * y``."""
        Z = rng.standard_normal((size, self.mean.shape[0]))
        return Z, (Z * self.D) @ self.B.T

    def adapt(self, Z: FloatArray, Y: FloatArray) -> None:
        """Adapt to a population: its steps, as :meth:`sample` gave them, from the best to the worst."""
        p, n = self.parameters, self.mean.shape[0]
        self.generation += 1
        step = p.weights[: p.mu] @ Y[: p.mu]
        self.mean = self.mean + self.sigma * step

        # C^(-1/2) y = B z.
        whitened = self.B @ (p.weights[: p.mu] @ Z[: p.mu])
        self.path_sigma = (1 - p.c_sigma) * self.path_sigma + math.sqrt(p.c_sigma * (2 - p.c_sigma) * p.mu_eff) * whitened
        length = float(np.linalg.norm(self.path_sigma)) / self._length
        # The path of C stalls while that of sigma is long, so that C does not grow too fast when sigma is too small.
        advance = length < (1.4 + 2 / (n + 1)) * math.sqrt(1 - (1 - p.c_sigma) ** (2 * self.generation))
        self.path_c = (1 - p.c_c) * self.path_c
        if advance:
            self.path_c += math.sqrt(p.c_c * (2 - p.c_c) * p.mu_eff) * step

        # A negative weight takes away the same variance whatever the length of its step.
        weights = np.where(p.weights >= 0, p.weights, p.weights * n / np.maximum((Z**2).sum(axis=1), np.finfo(float).tiny))
        decay = 1 - p.c_1 - p.c_mu * p.weights.sum() + (0.0 if advance else p.c_1 * p.c_c * (2 - p.c_c))
        self.C = decay * self.C + p.c_1 * np.outer(self.path_c, self.path_c) + p.c_mu * (Y.T * weights) @ Y
        self.sigma *= math.exp(p.c_sigma / p.d_sigma * (length - 1))
        if self.generation % self._lazy == 0:
            self._decompose()

    def _decompose(self) -> None:
        self.C = (self.C + self.C.T) / 2
        variances, self.B = np.linalg.eigh(self.C)
        # The rounding of an ill-conditioned matrix may leave a variance at zero or below; the run stops at that condition.
        self.D = np.sqrt(np.maximum(variances, 0.0))


__all__ = ["SearchDistribution", "StrategyParameters"]
