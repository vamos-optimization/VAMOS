"""CRO, coral reefs optimization, for one objective and every encoding.

Reference:
    S. Salcedo-Sanz, J. Del Ser, I. Landa-Torres, S. Gil-Lopez and J. A. Portilla-Figueras, "The Coral Reefs Optimization
    Algorithm: A Novel Metaheuristic for Efficiently Solving Optimization Problems," The Scientific World Journal,
    vol. 2014, art. 739768, 2014, doi:10.1155/2014/739768. Section 3 and Figure 3.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
from numpy.typing import NDArray

from vamos.engine.algorithm.components.operator_variation import build_operator_variation
from vamos.engine.algorithm.components.results import wants_population_result
from vamos.engine.algorithm.components.single_objective import SingleObjectiveAlgorithm, SingleObjectiveState, best_row
from vamos.engine.algorithm.config.base import normalize_constraint_mode
from vamos.engine.algorithm.config.cro import CROConfig, initial_corals
from vamos.foundation.constraints.utils import compute_violation

from .reef import Corals, Reef, share

if TYPE_CHECKING:
    from vamos.engine.variation.pipeline import VariationPipeline
    from vamos.foundation.kernel.backend import KernelBackend
    from vamos.foundation.problem.types import ProblemProtocol

FloatArray = NDArray[np.float64]


@dataclass
class CROState(SingleObjectiveState):
    """A CRO run: its reef, and the crossover, the mutation and the repair that make its larvae.

    ``X``, ``F``, ``G`` and ``V`` are the living corals, in the order of their squares.
    """

    reef: Reef | None = None
    variation: VariationPipeline | None = None


class CRO(SingleObjectiveAlgorithm[CROState]):
    """Coral reefs optimization: larvae that fight for the squares of a reef with some of them empty.

    Each step evaluates the larvae of all the corals as one batch: one of each couple of the corals that spawn, by
    crossover, and one of each other coral, by mutation. The larvae settle one after another; then the best corals copy
    themselves, and some of the worst ones may die. The number of corals changes, and with it the evaluations of a step.

    ``config`` is what ``CROConfig.to_dict()`` builds.

    Examples
    --------
    >>> cro = CRO(CROConfig.default(n_var=30).to_dict(), kernel)
    >>> result = cro.run(problem, ("max_evaluations", 25000), seed=1)
    """

    name: ClassVar[str] = "cro"

    def __init__(self, config: dict[str, Any], kernel: KernelBackend | None = None) -> None:
        super().__init__(CROConfig.from_dict(config).to_dict(), kernel)

    def _generation_size(self) -> None:
        return None

    def _first_state(self, problem: ProblemProtocol, rng: np.random.Generator, budget: int) -> CROState:
        squares = int(self.cfg["pop_size"])
        corals = initial_corals(float(self.cfg["occupancy"]), squares)
        if budget < corals:
            raise ValueError(
                f"{self.label} needs max_evaluations >= {corals}, the corals that a reef of {squares} squares starts with; got {budget}."
            )
        constraint_mode = normalize_constraint_mode(self.cfg["constraint_mode"])
        variation = build_operator_variation(self.cfg, problem, self.kernel.variation_kernels())
        rows = self._initial_rows(problem, rng, corals, budget, constraint_mode)
        reef = Reef(squares, Corals(rows.X, rows.F, rows.G, rows.V), rng, self.kernel.single_objective_kernels())
        living = reef.corals()
        return CROState(
            X=living.X,
            F=living.F,
            G=living.G,
            V=living.V,
            rng=rng,
            pop_size=squares,
            offspring_size=corals,
            constraint_mode=constraint_mode,
            n_constraints=0 if rows.G is None else rows.G.shape[1],
            n_eval=rows.evaluations,
            max_evals=budget,
            result_mode=str(self.cfg["result_mode"]),
            reef=reef,
            variation=variation,
        )

    def _propose(self, st: CROState) -> NDArray[Any]:
        """The larvae of the corals: those of the couples, then those of the corals on their own."""
        variation = st.variation
        assert variation is not None
        corals = st.X.shape[0]
        order = st.rng.permutation(corals)
        mates = variation.parents_per_group
        spawners = share(float(self.cfg["spawning_fraction"]), corals) // mates * mates
        larvae = []
        if spawners:
            # A crossover that makes several children gives the first one.
            larvae.append(variation.recombine(st.X[order[:spawners]], st.rng)[:: variation.children_per_group])
        if spawners < corals:
            larvae.append(variation.mutate(st.X[order[spawners:]], st.rng))
        return np.concatenate(larvae)

    def _receive(self, st: CROState, X: NDArray[Any], F: FloatArray, G: FloatArray | None) -> bool:
        reef = st.reef
        assert reef is not None
        attempts = int(self.cfg["attempts"])
        reef.settle(Corals(X, F, G, compute_violation(G, n=X.shape[0])), attempts, st.rng)
        reef.bud(float(self.cfg["budding_fraction"]), attempts, st.rng)
        if st.rng.random() < self._depredation_probability(st):
            reef.depredate(float(self.cfg["depredation_fraction"]))
        living = reef.corals()
        st.X, st.F, st.G, st.V = living.X, living.F, living.G, living.V
        return True

    def _depredation_probability(self, st: CROState) -> float:
        probability = float(self.cfg["depredation_probability"])
        return probability if self.cfg["depredation_schedule"] == "constant" else probability * (st.n_eval / st.max_evals)

    def _result_rows(self, st: CROState) -> dict[str, Any]:
        """The best coral or, with ``result_mode="population"``, the whole reef; ``population`` is always there."""
        population = {"X": st.X.copy(), "F": st.F.copy(), "G": None if st.G is None else st.G.copy()}
        if wants_population_result(st):
            return {**population, "population": population}
        row = [best_row(st.F, st.V)]
        return {**{key: None if rows is None else rows[row] for key, rows in population.items()}, "population": population}


__all__ = ["CRO", "CROState"]
