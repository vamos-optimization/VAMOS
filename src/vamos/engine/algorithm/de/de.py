"""DE, differential evolution for one objective.

References:
    R. Storn and K. Price, "Differential Evolution - A simple and efficient adaptive scheme for global optimization over
    continuous spaces," Technical Report TR-95-012, International Computer Science Institute, Berkeley, 1995.

    J. Zhang and A. C. Sanderson, "JADE: Adaptive Differential Evolution With Optional External Archive," IEEE
    Transactions on Evolutionary Computation, vol. 13, no. 5, pp. 945-958, 2009, doi:10.1109/TEVC.2009.2014613: the
    binomial crossover (the report's is exponential), the strategies, the repair of the bounds and the default parameters.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
from numpy.typing import NDArray

from vamos.engine.algorithm.components.results import wants_population_result
from vamos.engine.algorithm.components.single_objective import SingleObjectiveAlgorithm, SingleObjectiveState, best_row, better
from vamos.engine.algorithm.components.termination import validate_initial_budget
from vamos.engine.algorithm.config.base import normalize_constraint_mode
from vamos.engine.algorithm.config.de import DEConfig
from vamos.foundation.constraints.utils import compute_violation

from .variation import DEVariation

if TYPE_CHECKING:
    from vamos.foundation.kernel.backend import KernelBackend
    from vamos.foundation.problem.types import ProblemProtocol

FloatArray = NDArray[np.float64]


@dataclass
class DEState(SingleObjectiveState):
    """The population of a DE run, ``pop_size`` vectors."""

    variation: DEVariation | None = None


class DE(SingleObjectiveAlgorithm[DEState]):
    """Differential evolution for one objective, DE/rand/1/bin by default.

    Each generation makes one trial vector per target vector from the current population (see
    :mod:`vamos.engine.algorithm.de.variation`) and evaluates them as one batch; a trial vector replaces its target when
    it is better. Constraints follow the feasibility rule. When the budget ends inside a generation, only the trial
    vectors of the first targets are evaluated.

    ``config`` is what ``DEConfig.to_dict()`` builds.

    Examples
    --------
    >>> de = DE(DEConfig.default().to_dict(), kernel)
    >>> result = de.run(problem, ("max_evaluations", 150000), seed=1)
    """

    name: ClassVar[str] = "de"

    def __init__(self, config: dict[str, Any], kernel: KernelBackend | None = None) -> None:
        # A partial configuration takes the defaults, and a wrong value is rejected before any evaluation.
        super().__init__(DEConfig.from_dict({"pop_size": DEConfig.default().pop_size, **config}).to_dict(), kernel)

    def _generation_size(self) -> int:
        return int(self.cfg["pop_size"])

    def _first_state(self, problem: ProblemProtocol, rng: np.random.Generator, budget: int) -> DEState:
        size = self._generation_size()
        validate_initial_budget(budget, size, self.label)
        constraint_mode = normalize_constraint_mode(self.cfg["constraint_mode"])
        rows = self._initial_rows(problem, rng, size, budget, constraint_mode)
        return DEState(
            X=np.asarray(rows.X, dtype=np.float64),
            F=rows.F,
            G=rows.G,
            V=rows.V,
            rng=rng,
            pop_size=size,
            offspring_size=size,
            constraint_mode=constraint_mode,
            n_constraints=0 if rows.G is None else rows.G.shape[1],
            n_eval=rows.evaluations,
            max_evals=budget,
            result_mode=str(self.cfg["result_mode"]),
            variation=DEVariation(self.cfg, rows.xl, rows.xu, self.kernel.single_objective_kernels()),
        )

    def _propose(self, st: DEState) -> NDArray[Any]:
        assert st.variation is not None
        return st.variation.trials(st.X, best_row(st.F, st.V), st.rng)

    def _receive(self, st: DEState, X: NDArray[Any], F: FloatArray, G: FloatArray | None) -> bool:
        k = X.shape[0]
        V = compute_violation(G, n=k)
        won = np.flatnonzero(better(V, F[:, 0], st.V[:k], st.F[:k, 0]))
        # New arrays: a live callback may keep the rows of an earlier generation.
        st.X, st.F, st.V = st.X.copy(), st.F.copy(), st.V.copy()
        st.X[won], st.F[won], st.V[won] = X[won], F[won], V[won]
        if st.G is not None and G is not None:
            st.G = st.G.copy()
            st.G[won] = G[won]
        return True

    def _result_rows(self, st: DEState) -> dict[str, Any]:
        """The best vector or, with ``result_mode="population"``, the whole population; ``population`` is always there."""
        population = {"X": st.X.copy(), "F": st.F.copy(), "G": None if st.G is None else st.G.copy()}
        if wants_population_result(st):
            return {**population, "population": population}
        row = [best_row(st.F, st.V)]
        return {**{key: None if rows is None else rows[row] for key, rows in population.items()}, "population": population}


__all__ = ["DE", "DEState"]
