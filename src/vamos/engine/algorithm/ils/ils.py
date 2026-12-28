"""ILS, iterated local search for one objective.

Reference:
    H. R. Lourenço, O. C. Martin and T. Stützle, "Iterated Local Search," in F. Glover and G. A. Kochenberger (eds.),
    Handbook of Metaheuristics, pp. 321-353, Kluwer, 2003, doi:10.1007/0-306-48056-5_11.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
from numpy.typing import NDArray

from vamos.engine.algorithm.components.hooks import live_should_stop
from vamos.engine.algorithm.components.local_search import LocalSearch
from vamos.engine.algorithm.components.move_search import Solution
from vamos.engine.algorithm.components.trajectory import TrajectoryAlgorithm, TrajectoryState
from vamos.engine.algorithm.config.ils import ILSConfig

from .perturbation import perturb

if TYPE_CHECKING:
    from vamos.foundation.kernel.backend import KernelBackend
    from vamos.foundation.problem.types import ProblemProtocol

FloatArray = NDArray[np.float64]


@dataclass
class ILSState(TrajectoryState):
    """An ILS run. ``X``, ``F``, ``G`` and ``V`` are its best solution, one row.

    ``current`` is the local optimum that the next iteration changes, ``search`` the descent under way, and
    ``restarting`` whether the solution being evaluated is a perturbed one, where a descent begins. A generation is an
    iteration: one descent to a local optimum and the decision to keep it.
    """

    search: LocalSearch | None = None
    current: Solution | None = None
    restarting: bool = False
    perturbation: tuple[str, dict[str, Any]] = field(default=("double_bridge", {}))


class ILS(TrajectoryAlgorithm[ILSState]):
    """Iterated local search (Lourenço, Martin and Stützle, 2003).

    It starts with a random solution and descends to a local optimum. Each iteration then changes the current local
    optimum (see :mod:`vamos.engine.algorithm.ils.perturbation`), descends from there and decides whether the new local
    optimum becomes the current one. One evaluation is one solution or one move whose objective is computed, made or not.

    ``run`` evaluates the moves of a problem with an incremental objective in the kernel. :meth:`ask` gives one whole
    solution at a time; with the same evaluations, it makes the same moves. ``config`` is what ``ILSConfig.to_dict()``
    builds.

    Examples
    --------
    >>> ils = ILS(ILSConfig.default().to_dict(), kernel)
    >>> result = ils.run(problem, ("max_evaluations", 10_000_000), seed=1)
    """

    name: ClassVar[str] = "ils"

    def __init__(self, config: dict[str, Any], kernel: KernelBackend | None = None) -> None:
        self._config = ILSConfig.from_dict(dict(config))
        super().__init__(self._config.to_dict(), kernel)

    def _first_state(self, problem: ProblemProtocol, rng: np.random.Generator, budget: int) -> ILSState:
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
        return ILSState(**fields, search=search, current=first, perturbation=self.cfg["perturbation"])

    def _step(self, problem: ProblemProtocol) -> bool:
        st, search = self._running()
        if search.at_optimum:
            return super()._step(problem)
        st.n_eval += search.run(min(search.stop_interval, st.max_evals - st.n_eval))
        return self._finish_iteration(st) if search.at_optimum else live_should_stop(self._live_cb)

    def _propose(self, st: ILSState) -> NDArray[Any]:
        st, search = self._running()
        st.restarting = search.at_optimum
        if not st.restarting:
            return search.ask(1)
        assert st.current is not None
        return perturb(st.current.x, st.perturbation, st.rng)[None, :]

    def _receive(self, st: ILSState, X: NDArray[Any], F: FloatArray, G: FloatArray | None) -> bool:
        st, search = self._running()
        if st.restarting:
            search.start(X[0], float(F[0, 0]), None if G is None else G[0])
        else:
            search.tell({"F": F, "G": G})
        if search.at_optimum:
            self._accept(st)
        return search.at_optimum

    def _finish_iteration(self, st: ILSState) -> bool:
        self._accept(st)
        return self._end_generation(st)

    def _accept(self, st: ILSState) -> None:
        """Decide whether the local optimum just found becomes the current one."""
        st, search = self._running()
        assert st.current is not None
        search.settle()
        self._remember(st, search.best)
        if self.cfg["acceptance"] == "random_walk" or search.solution.better_than(st.current):
            st.current = search.solution

    def _current(self, st: ILSState) -> Solution:
        """The local optimum that the next iteration would change."""
        st, search = self._running()
        search.settle()
        self._remember(st, search.best)
        assert st.current is not None
        return st.current

    def _running(self) -> tuple[ILSState, LocalSearch]:
        st = self._require_state()
        assert st.search is not None
        return st, st.search


__all__ = ["ILS", "ILSState"]
