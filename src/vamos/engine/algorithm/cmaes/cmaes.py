"""CMA-ES, the evolution strategy with covariance matrix adaptation, with restarts, for one objective.

References:
    N. Hansen, "The CMA Evolution Strategy: A Tutorial," arXiv:1604.00772, 2016.

    A. Auger and N. Hansen, "A Restart CMA Evolution Strategy With Increasing Population Size," in 2005 IEEE Congress on
    Evolutionary Computation, pp. 1769-1776, 2005, doi:10.1109/CEC.2005.1554902.

    N. Hansen, A. S. P. Niederberger, L. Guzzella, and P. Koumoutsakos, "A Method for Handling Uncertainty in Evolutionary
    Optimization With an Application to Feedback Control of Combustion," IEEE Transactions on Evolutionary Computation,
    vol. 13, no. 1, pp. 180-197, 2009, doi:10.1109/TEVC.2008.924423 (the bounds, with their errata of 2011; see ``bounds``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
from numpy.typing import NDArray

from vamos.engine.algorithm.components.single_objective import SingleObjectiveAlgorithm, SingleObjectiveState, best_row, better
from vamos.engine.algorithm.config.base import normalize_constraint_mode
from vamos.engine.algorithm.config.cmaes import CMAESConfig
from vamos.foundation.constraints.utils import compute_violation

from .bounds import BoundaryPenalty
from .distribution import SearchDistribution
from .stopping import StoppingCriteria

if TYPE_CHECKING:
    from vamos.foundation.kernel.backend import KernelBackend
    from vamos.foundation.problem.types import ProblemProtocol

FloatArray = NDArray[np.float64]


@dataclass
class CMAESState(SingleObjectiveState):
    """A CMA-ES run. ``X``, ``F``, ``G`` and ``V`` are the solutions of its last generation, and ``best`` its best one.

    The distribution lives in coordinates where the bounds of every variable are 0 and 1. ``U``, ``Z`` and ``Y`` are the
    points being evaluated, before the repair, with their draws and steps. ``stops`` names the criterion of each restart.
    """

    xl: FloatArray = field(default_factory=lambda: np.zeros(0))
    xu: FloatArray = field(default_factory=lambda: np.zeros(0))
    distribution: SearchDistribution | None = None
    penalty: BoundaryPenalty | None = None
    stopping: StoppingCriteria | None = None
    best: dict[str, Any] = field(default_factory=dict)
    U: FloatArray = field(default_factory=lambda: np.zeros((0, 0)))
    Z: FloatArray = field(default_factory=lambda: np.zeros((0, 0)))
    Y: FloatArray = field(default_factory=lambda: np.zeros((0, 0)))
    stops: list[str] = field(default_factory=list)


class CMAES(SingleObjectiveAlgorithm[CMAESState]):
    """The (mu/mu_w, lambda)-CMA-ES (Hansen, 2016) with the restarts of IPOP-CMA-ES (Auger and Hansen, 2005).

    Each generation samples ``pop_size`` solutions of a normal distribution, evaluates them as one batch and adapts the
    mean, the step size and the covariance matrix of the distribution to their ranking. When it converges or stalls, the
    algorithm starts again from a random point, with a population ``restart_growth`` times larger. The result is the best
    solution of the run.

    A solution outside the bounds is evaluated at the closest one inside, and its fitness gets a penalty for the distance
    (Hansen et al., 2009). With constraints, the fitness of an infeasible solution is that of the worst feasible one of its
    generation plus its violation (Deb, 2000).

    ``config`` is what ``CMAESConfig.to_dict()`` builds.

    Examples
    --------
    >>> cmaes = CMAES(CMAESConfig.default(n_var=30).to_dict(), kernel)
    >>> result = cmaes.run(problem, ("max_evaluations", 100000), seed=1)
    """

    name: ClassVar[str] = "cmaes"

    def __init__(self, config: dict[str, Any], kernel: KernelBackend | None = None) -> None:
        super().__init__(CMAESConfig.from_dict(dict(config)).to_dict(), kernel)

    def _generation_size(self) -> int | None:
        return None

    def _first_state(self, problem: ProblemProtocol, rng: np.random.Generator, budget: int) -> CMAESState:
        constraint_mode = normalize_constraint_mode(self.cfg["constraint_mode"])
        rows = self._initial_rows(problem, rng, 1, budget, constraint_mode)
        st = CMAESState(
            X=np.asarray(rows.X, dtype=np.float64),
            F=rows.F,
            G=rows.G,
            V=rows.V,
            rng=rng,
            constraint_mode=constraint_mode,
            n_constraints=0 if rows.G is None else rows.G.shape[1],
            n_eval=rows.evaluations,
            max_evals=budget,
            xl=np.asarray(rows.xl, dtype=np.float64),
            xu=np.asarray(rows.xu, dtype=np.float64),
        )
        self._remember(st)
        width = st.xu - st.xl
        self._begin(st, np.divide(st.X[0] - st.xl, width, out=np.full(width.shape, 0.5), where=width > 0))
        return st

    def _begin(self, st: CMAESState, mean: FloatArray) -> None:
        """Start from a mean, with the population of this restart."""
        n, sigma = mean.shape[0], float(self.cfg["sigma"])
        size = math.floor(int(self.cfg["pop_size"]) * float(self.cfg["restart_growth"]) ** len(st.stops) + 0.5)
        st.pop_size = st.offspring_size = size
        st.distribution = SearchDistribution(mean, sigma, size)
        st.penalty = BoundaryPenalty(n, size)
        st.stopping = StoppingCriteria(n, size, sigma)

    def _propose(self, st: CMAESState) -> NDArray[Any]:
        assert st.distribution is not None
        st.Z, st.Y = st.distribution.sample(st.pop_size, st.rng)
        st.U = st.distribution.mean + st.distribution.sigma * st.Y
        return np.asarray(np.clip(st.xl + (st.xu - st.xl) * np.clip(st.U, 0.0, 1.0), st.xl, st.xu), dtype=np.float64)

    def _receive(self, st: CMAESState, X: NDArray[Any], F: FloatArray, G: FloatArray | None) -> bool:
        assert st.distribution is not None and st.penalty is not None and st.stopping is not None
        st.X, st.F, st.G, st.V = X, F, G, compute_violation(G, n=X.shape[0])
        self._remember(st)
        if X.shape[0] < st.pop_size:  # The end of the budget: the distribution adapts to whole populations only.
            return True
        fitness = st.penalty(st.U, _fitness(F[:, 0], st.V), st.distribution)
        order = np.argsort(fitness, kind="stable")
        st.distribution.adapt(st.Z[order], st.Y[order])
        stop = st.stopping(fitness, st.distribution)
        if stop is not None:
            st.stops.append(stop)
            self._begin(st, st.rng.random(len(st.xl)))
        return True

    @staticmethod
    def _remember(st: CMAESState) -> None:
        """Keep the best solution of the last generation when it is the best of the run."""
        row = best_row(st.F, st.V)
        if not st.best or better(st.V[row], st.F[row, 0], st.best["V"], st.best["F"][0, 0]):
            rows = slice(row, row + 1)
            st.best = {
                "X": st.X[rows].copy(),
                "F": st.F[rows].copy(),
                "G": None if st.G is None else st.G[rows].copy(),
                "V": float(st.V[row]),
            }

    def _result_rows(self, st: CMAESState) -> dict[str, Any]:
        """The best solution, the solutions of the last generation and the number of restarts."""
        return {
            **{key: None if st.best[key] is None else st.best[key].copy() for key in ("X", "F", "G")},
            "population": {"X": st.X.copy(), "F": st.F.copy(), "G": None if st.G is None else st.G.copy()},
            "restarts": len(st.stops),
        }


def _fitness(f: FloatArray, violation: FloatArray) -> FloatArray:
    """One value that sorts a population by the feasibility rule: K. Deb, 2000, equation 4."""
    feasible = violation <= 0
    if feasible.all():
        return f
    worst = float(f[feasible].max()) if feasible.any() else 0.0
    return np.where(feasible, f, worst + violation)


__all__ = ["CMAES", "CMAESState"]
