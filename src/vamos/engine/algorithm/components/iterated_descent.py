"""What ILS and VNS share: change a local optimum, descend from there and decide which one goes on.

Development after 1.6.0: new.
"""

from __future__ import annotations

from abc import abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, TypeVar

import numpy as np
from numpy.typing import NDArray

from .hooks import live_should_stop
from .local_search import LocalSearch
from .move_search import FloatArray, IntArray, Solution
from .trajectory import TrajectoryAlgorithm, TrajectoryState

if TYPE_CHECKING:
    from vamos.foundation.problem.types import ProblemProtocol


@dataclass
class IteratedDescentState(TrajectoryState):
    """A run of descents. ``X``, ``F``, ``G`` and ``V`` are its best solution, one row.

    ``current`` is the local optimum that the next iteration changes, ``search`` the descent under way, and
    ``restarting`` whether the solution being evaluated is a changed one, where a descent begins. A generation is an
    iteration: one descent to a local optimum and the decision to keep it.
    """

    search: LocalSearch | None = None
    current: Solution | None = None
    restarting: bool = False


StateT = TypeVar("StateT", bound=IteratedDescentState)


class IteratedDescent(TrajectoryAlgorithm[StateT]):
    """Descend from a random solution, and then, again and again, change the current local optimum and descend from there.

    A subclass says how to change it (:meth:`_change`) and whether the new local optimum replaces it (:meth:`_decide`).
    Its configuration has the ``neighborhood`` and the ``improvement`` of the descent.
    """

    #: The configuration as it was given; ``cfg`` has what it leaves to the problem too.
    _config: Any

    def _first_descent(self, problem: ProblemProtocol, rng: np.random.Generator, budget: int) -> dict[str, Any]:
        """The fields of the state of a run that is about to descend from its first solution."""
        config: dict[str, Any] = self._config.for_problem(problem).to_dict()
        self.cfg = config
        search = LocalSearch(
            problem,
            self.cfg["neighborhood"],
            improvement=self.cfg["improvement"],
            kernel=self.kernel,
            eval_strategy=self._strategy,
        )
        first, fields = self._start(problem, rng, budget)
        search.start(first.x, first.objective, first.constraints)
        return {**fields, "search": search, "current": first}

    @abstractmethod
    def _change(self, st: StateT, x: IntArray) -> IntArray:
        """A changed copy of the current local optimum ``x``, where the next descent begins."""

    @abstractmethod
    def _decide(self, st: StateT, current: Solution, found: Solution) -> Solution:
        """The local optimum to go on from: the ``current`` one or the one just ``found``."""

    def _step(self, problem: ProblemProtocol) -> bool:
        st, search = self._running()
        if search.at_optimum:
            return super()._step(problem)
        st.n_eval += search.run(min(search.stop_interval, st.max_evals - st.n_eval))
        if not search.at_optimum:
            return live_should_stop(self._live_cb)
        self._accept(st)
        return self._end_generation(st)

    def _propose(self, st: StateT) -> NDArray[Any]:
        st, search = self._running()
        st.restarting = search.at_optimum
        if not st.restarting:
            return search.ask(1)
        assert st.current is not None
        return self._change(st, st.current.x)[None, :]

    def _receive(self, st: StateT, X: NDArray[Any], F: FloatArray, G: FloatArray | None) -> bool:
        st, search = self._running()
        if st.restarting:
            search.start(X[0], float(F[0, 0]), None if G is None else G[0])
        else:
            search.tell({"F": F, "G": G})
        if search.at_optimum:
            self._accept(st)
        return search.at_optimum

    def _accept(self, st: StateT) -> None:
        """Decide which local optimum goes on, once a descent ends."""
        st, search = self._running()
        assert st.current is not None
        search.settle()
        self._remember(st, search.best)
        st.current = self._decide(st, st.current, search.solution)

    def _current(self, st: StateT) -> Solution:
        """The local optimum that the next iteration would change."""
        st, search = self._running()
        search.settle()
        self._remember(st, search.best)
        assert st.current is not None
        return st.current

    def _running(self) -> tuple[StateT, LocalSearch]:
        st = self._require_state()
        assert st.search is not None
        return st, st.search


__all__ = ["IteratedDescent", "IteratedDescentState"]
