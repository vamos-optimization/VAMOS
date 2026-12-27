"""What the algorithms that follow one solution share: no population, one row of result and its best solution.

Development after 1.6.0: new.
"""

from __future__ import annotations

from abc import abstractmethod
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, TypeVar

import numpy as np

from vamos.foundation.encoding import normalize_encoding

from .move_search import Solution
from .population import initialize_population, resolve_bounds
from .single_objective import SingleObjectiveAlgorithm, SingleObjectiveState

if TYPE_CHECKING:
    from vamos.foundation.problem.types import ProblemProtocol

# Evaluations between two checks of the stop conditions inside a search by moves.
SLICE = 65536


@dataclass
class TrajectoryState(SingleObjectiveState):
    """A run that follows one solution. ``X``, ``F``, ``G`` and ``V`` are its best solution, one row."""

    pop_size: int = 1
    offspring_size: int = 1
    constraint_mode: str = field(default="feasibility")


TrajectoryStateT = TypeVar("TrajectoryStateT", bound=TrajectoryState)


class TrajectoryAlgorithm(SingleObjectiveAlgorithm[TrajectoryStateT]):
    """An algorithm that follows one solution, whose generations take different numbers of evaluations."""

    def _generation_size(self) -> int | None:
        return None

    def _start(self, problem: ProblemProtocol, rng: np.random.Generator, budget: int) -> tuple[Solution, dict[str, Any]]:
        """The evaluated first solution of a run, and the fields of :class:`TrajectoryState` that come from it."""
        rows = self._initial_rows(problem, rng, 1, budget)
        first = Solution(np.array(rows.X[0], dtype=np.int64), float(rows.F[0, 0]), None if rows.G is None else rows.G[0], float(rows.V[0]))
        return first, {
            "X": first.x[None, :].copy(),
            "F": rows.F,
            "G": rows.G,
            "V": rows.V,
            "rng": rng,
            "n_constraints": 0 if rows.G is None else rows.G.shape[1],
            "n_eval": rows.evaluations,
            "max_evals": budget,
        }

    def _new_solution(self, problem: ProblemProtocol, rng: np.random.Generator) -> np.ndarray[Any, Any]:
        """Another initial solution, one row, not evaluated."""
        encoding = normalize_encoding(getattr(problem, "encoding", "real"))
        xl, xu = resolve_bounds(problem, encoding)
        X = initialize_population(1, int(problem.n_var), xl, xu, encoding, rng, problem, self.cfg.get("initializer"))
        return np.asarray(X, dtype=np.int64)

    @staticmethod
    def _remember(st: TrajectoryState, found: Solution) -> None:
        """Take a solution as the best of the run when it is."""
        if (found.violation, found.objective) < (float(st.V[0]), float(st.F[0, 0])):
            st.X, st.F, st.V = found.x[None, :].copy(), np.array([[found.objective]]), np.array([found.violation])
            st.G = None if found.constraints is None else found.constraints[None, :].copy()

    @abstractmethod
    def _current(self, st: TrajectoryStateT) -> Solution:
        """The solution that the run would go on from, after giving its best one to :meth:`_remember`."""

    def _result_rows(self, st: TrajectoryStateT) -> dict[str, Any]:
        """The best solution and, in ``current``, the one that the run would go on from."""
        current = self._current(st)
        return {
            "X": st.X.copy(),
            "F": st.F.copy(),
            "G": None if st.G is None else st.G.copy(),
            "current": {"X": current.x[None, :].copy(), "F": np.array([[current.objective]])},
        }


__all__ = ["SLICE", "TrajectoryAlgorithm", "TrajectoryState"]
