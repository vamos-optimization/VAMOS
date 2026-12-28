"""What the coral reefs algorithms share: the reef they start with, how a step ends and their result."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, TypeVar

import numpy as np
from numpy.typing import NDArray

from vamos.engine.algorithm.components.operator_variation import build_operator_variation
from vamos.engine.algorithm.components.results import wants_population_result
from vamos.engine.algorithm.components.single_objective import SingleObjectiveAlgorithm, SingleObjectiveState
from vamos.engine.algorithm.config.base import normalize_constraint_mode
from vamos.engine.algorithm.config.cro import initial_corals

from .reef import Corals, Reef, best_coral

if TYPE_CHECKING:
    from vamos.engine.variation.pipeline import VariationPipeline
    from vamos.foundation.problem.types import ProblemProtocol

FloatArray = NDArray[np.float64]


@dataclass
class ReefState(SingleObjectiveState):
    """A run with a reef, and the crossover, the mutation and the repair that make its larvae.

    ``X``, ``F``, ``G`` and ``V`` are the living corals, in the order of their squares.
    """

    reef: Reef | None = None
    variation: VariationPipeline | None = None


ReefStateT = TypeVar("ReefStateT", bound=ReefState)


class ReefAlgorithm(SingleObjectiveAlgorithm[ReefStateT]):
    """An algorithm whose solutions are the corals of a reef. The number of corals changes, and with it the evaluations of a step."""

    def _generation_size(self) -> None:
        return None

    def _reef_fields(self, problem: ProblemProtocol, rng: np.random.Generator, budget: int) -> dict[str, Any]:
        """The fields of the first state: a reef with some random corals, already evaluated, and its operators."""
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
        return {
            "X": living.X,
            "F": living.F,
            "G": living.G,
            "V": living.V,
            "rng": rng,
            "pop_size": squares,
            "offspring_size": corals,
            "constraint_mode": constraint_mode,
            "n_constraints": 0 if rows.G is None else rows.G.shape[1],
            "n_eval": rows.evaluations,
            "max_evals": budget,
            "result_mode": str(self.cfg["result_mode"]),
            "reef": reef,
            "variation": variation,
        }

    def _end_step(self, st: ReefStateT, larvae: Corals) -> None:
        """Let the larvae settle, the best corals copy themselves and, sometimes, the worst ones die."""
        reef = st.reef
        assert reef is not None
        attempts = int(self.cfg["attempts"])
        reef.settle(larvae, attempts, st.rng)
        reef.bud(float(self.cfg["budding_fraction"]), attempts, st.rng)
        if st.rng.random() < self._depredation_probability(st):
            reef.depredate(float(self.cfg["depredation_fraction"]))
        self._show_reef(st)

    def _show_reef(self, st: ReefStateT) -> None:
        """Copy the living corals to the rows of the state."""
        assert st.reef is not None
        living = st.reef.corals()
        st.X, st.F, st.G, st.V = living.X, living.F, living.G, living.V

    def _depredation_probability(self, st: ReefStateT) -> float:
        probability = float(self.cfg["depredation_probability"])
        return probability if self.cfg["depredation_schedule"] == "constant" else probability * (st.n_eval / st.max_evals)

    def _best(self, st: ReefStateT) -> Corals:
        """The best solution, as one row."""
        return best_coral(Corals(st.X, st.F, st.G, st.V))

    def _result_rows(self, st: ReefStateT) -> dict[str, Any]:
        """The best solution or, with ``result_mode="population"``, the whole reef; ``population`` is always there."""
        population = {"X": st.X.copy(), "F": st.F.copy(), "G": None if st.G is None else st.G.copy()}
        if wants_population_result(st):
            return {**population, "population": population}
        best = self._best(st)
        return {"X": best.X, "F": best.F, "G": best.G, "population": population}


__all__ = ["ReefAlgorithm", "ReefState"]
