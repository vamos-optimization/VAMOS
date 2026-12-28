"""Tabu search for one objective.

References:
    F. Glover, "Tabu Search - Part I," ORSA Journal on Computing, vol. 1, no. 3, pp. 190-206, 1989,
    doi:10.1287/ijoc.1.3.190.

    E. Taillard, "Robust Taboo Search for the Quadratic Assignment Problem," Parallel Computing, vol. 17, no. 4-5,
    pp. 443-455, 1991, doi:10.1016/S0167-8191(05)80147-4.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
from numpy.typing import NDArray

from vamos.engine.algorithm.components.hooks import live_should_stop
from vamos.engine.algorithm.components.move_search import FloatArray, Solution
from vamos.engine.algorithm.components.trajectory import TrajectoryAlgorithm, TrajectoryState
from vamos.engine.algorithm.config.tabu import TabuConfig, default_tenures

from .memory import TabuSearch

if TYPE_CHECKING:
    from vamos.foundation.kernel.backend import KernelBackend
    from vamos.foundation.problem.types import ProblemProtocol


@dataclass
class TabuState(TrajectoryState):
    """A tabu search run. ``X``, ``F``, ``G`` and ``V`` are its best solution, one row.

    A generation is the moves made with one tenure, twice the largest one.
    """

    search: TabuSearch | None = None


class Tabu(TrajectoryAlgorithm[TabuState]):
    """Tabu search (Glover, 1989) with random list sizes, the robust tabu search of Taillard (1991).

    It starts with a random solution. Each iteration evaluates the whole neighbourhood of the current solution and makes
    its best move, even when it worsens the solution, among those that the memory allows: a move is tabu when both
    attributes that it brings back left the solution within the last moves, as many as the tenure. A tabu move is made
    when it gives the best solution so far. One evaluation is one solution or one move whose objective is computed, made
    or not.

    ``run`` evaluates the moves of a problem with an incremental objective in the kernel. :meth:`ask` gives what is left
    of the neighbourhood, up to 1024 whole solutions; with the same evaluations, it makes the same moves. ``config`` is
    what ``TabuConfig.to_dict()`` builds.

    Examples
    --------
    >>> tabu = Tabu(TabuConfig.default().to_dict(), kernel)
    >>> result = tabu.run(problem, ("max_evaluations", 10_000_000), seed=1)
    """

    name: ClassVar[str] = "tabu"

    def __init__(self, config: dict[str, Any], kernel: KernelBackend | None = None) -> None:
        self._config = TabuConfig.from_dict(dict(config))
        super().__init__(self._config.to_dict(), kernel)

    def _first_state(self, problem: ProblemProtocol, rng: np.random.Generator, budget: int) -> TabuState:
        config: dict[str, Any] = self._config.for_problem(problem).to_dict()
        self.cfg = config
        neighborhood, shortest, longest = config["neighborhood"], config["tenure_min"], config["tenure_max"]
        if shortest is None:
            shortest, longest = default_tenures(neighborhood, int(problem.n_var))
        search = TabuSearch(
            problem,
            neighborhood,
            (shortest, longest),
            age=config["aspiration_age"],
            kernel=self.kernel,
            eval_strategy=self._strategy,
        )
        first, fields = self._start(problem, rng, budget)
        search.start(first.x, first.objective, first.constraints)
        return TabuState(**fields, search=search)

    def _step(self, problem: ProblemProtocol) -> bool:
        st, search = self._running()
        if search.size == 0:
            return super()._step(problem)
        left = search.left_in_period
        used = search.run(min(search.stop_interval, left, st.max_evals - st.n_eval), st.rng)
        st.n_eval += used
        return self._end_period(st) if used == left else live_should_stop(self._live_cb)

    def _end_period(self, st: TabuState) -> bool:
        self._current(st)
        return self._end_generation(st)

    def _propose(self, st: TabuState) -> NDArray[Any]:
        st, search = self._running()
        if search.size == 0:  # A solution without neighbours: every evaluation takes another one.
            return self._new_solution(search.problem, st.rng)
        return search.ask(st.rng, st.max_evals - st.n_eval)

    def _receive(self, st: TabuState, X: NDArray[Any], F: FloatArray, G: FloatArray | None) -> bool:
        st, search = self._running()
        if search.size == 0:
            search.start(X[0], float(F[0, 0]), None if G is None else G[0])
        else:
            left = search.left_in_period
            search.tell({"F": F, "G": G})
            if X.shape[0] < left:
                return False
        self._current(st)
        return True

    def _current(self, st: TabuState) -> Solution:
        st, search = self._running()
        search.settle()
        self._remember(st, search.best)
        return search.solution

    def _result_rows(self, st: TabuState) -> dict[str, Any]:
        """The best solution, the current one and the number of moves made."""
        st, search = self._running()
        return {**super()._result_rows(st), "moves": search.moves}

    def _running(self) -> tuple[TabuState, TabuSearch]:
        st = self._require_state()
        assert st.search is not None
        return st, st.search


__all__ = ["Tabu", "TabuState"]
