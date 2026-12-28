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
from vamos.engine.algorithm.components.single_objective import SingleObjectiveAlgorithm, SingleObjectiveState, better
from vamos.engine.algorithm.config.ils import ILSConfig
from vamos.foundation.constraints.utils import compute_violation

from .perturbation import perturb

if TYPE_CHECKING:
    from vamos.foundation.kernel.backend import KernelBackend
    from vamos.foundation.problem.types import ProblemProtocol

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class Solution:
    """A solution with its objective, its constraint values and its violation."""

    x: NDArray[np.int64]
    objective: float
    constraints: FloatArray | None
    violation: float

    def better_than(self, other: Solution) -> bool:
        """By the feasibility rule; a tie is not better."""
        return bool(better(self.violation, self.objective, other.violation, other.objective))


@dataclass
class ILSState(SingleObjectiveState):
    """An ILS run. ``X``, ``F``, ``G`` and ``V`` are its best solution, one row.

    ``current`` is the local optimum that the next iteration changes, ``search`` the descent under way, and
    ``restarting`` whether the solution being evaluated is a perturbed one, where a descent begins. A generation is an
    iteration: one descent to a local optimum and the decision to keep it.
    """

    search: LocalSearch | None = None
    current: Solution | None = None
    restarting: bool = False
    perturbation: tuple[str, dict[str, Any]] = field(default=("double_bridge", {}))


class ILS(SingleObjectiveAlgorithm[ILSState]):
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

    def _generation_size(self) -> None:
        return None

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
        rows = self._initial_rows(problem, rng, 1, budget)
        search.start(rows.X[0], float(rows.F[0, 0]), None if rows.G is None else rows.G[0])
        return ILSState(
            X=np.asarray(rows.X, dtype=np.int64),
            F=rows.F,
            G=rows.G,
            V=rows.V,
            rng=rng,
            pop_size=1,
            offspring_size=1,
            constraint_mode="feasibility",
            n_constraints=0 if rows.G is None else rows.G.shape[1],
            n_eval=rows.evaluations,
            max_evals=budget,
            search=search,
            current=_solution(search),
            perturbation=self.cfg["perturbation"],
        )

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
        assert st.current is not None
        found = self._remember_best(st)
        if self.cfg["acceptance"] == "random_walk" or found.better_than(st.current):
            st.current = found

    def _remember_best(self, st: ILSState) -> Solution:
        """Take the current solution of the descent as the best of the run when it is; return it."""
        search = st.search
        assert search is not None
        search.settle()
        found = _solution(search)
        self._remember(st, found)
        return found

    def _remember(self, st: ILSState, found: Solution) -> None:
        if better(found.violation, found.objective, float(st.V[0]), float(st.F[0, 0])):
            st.X, st.F, st.V = found.x[None, :], np.array([[found.objective]]), np.array([found.violation])
            st.G = None if found.constraints is None else found.constraints[None, :]

    def _result_rows(self, st: ILSState) -> dict[str, Any]:
        """The best solution and, in ``current``, the local optimum that the next iteration would change."""
        self._remember_best(st)
        assert st.current is not None and st.search is not None
        pick = st.search.pick
        if pick is not None:  # A steepest descent that the end of the run leaves before its next move.
            x, objective, G = pick
            violation = compute_violation(None if G is None else G[None, :], n=1)
            self._remember(st, Solution(x, objective, G, float(violation[0])))
        return {
            "X": st.X.copy(),
            "F": st.F.copy(),
            "G": None if st.G is None else st.G.copy(),
            "current": {"X": st.current.x[None, :].copy(), "F": np.array([[st.current.objective]])},
        }

    def _running(self) -> tuple[ILSState, LocalSearch]:
        st = self._require_state()
        assert st.search is not None
        return st, st.search


def _solution(search: LocalSearch) -> Solution:
    return Solution(search.x, search.objective, search.constraints, search.violation)


__all__ = ["ILS", "ILSState", "Solution"]
