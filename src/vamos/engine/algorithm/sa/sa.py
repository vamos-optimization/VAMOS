"""SA, simulated annealing for one objective.

References:
    S. Kirkpatrick, C. D. Gelatt and M. P. Vecchi, "Optimization by Simulated Annealing," Science, vol. 220, no. 4598,
    pp. 671-680, 1983, doi:10.1126/science.220.4598.671.

    D. S. Johnson, C. R. Aragon, L. A. McGeoch and C. Schevon, "Optimization by Simulated Annealing: An Experimental
    Evaluation; Part I, Graph Partitioning," Operations Research, vol. 37, no. 6, pp. 865-892, 1989,
    doi:10.1287/opre.37.6.865.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
from numpy.typing import NDArray

from vamos.engine.algorithm.components.hooks import live_should_stop
from vamos.engine.algorithm.components.move_search import FloatArray, Solution
from vamos.engine.algorithm.components.trajectory import TrajectoryAlgorithm, TrajectoryState
from vamos.engine.algorithm.config.sa import SAConfig

from .walk import MetropolisWalk

if TYPE_CHECKING:
    from vamos.foundation.kernel.backend import KernelBackend
    from vamos.foundation.problem.types import ProblemProtocol

# Temperatures without progress after which a solution is frozen (Johnson et al., Figure 7).
_FROZEN = 5
# The lowest temperature, at which only moves that do not worsen the solution are made.
_COLDEST = 1e-300


@dataclass
class SAState(TrajectoryState):
    """An SA run. ``X``, ``F``, ``G`` and ``V`` are its best solution, one row.

    ``first`` is the solution that the trial and the first annealing start from. ``stage`` is ``"melt"`` and then
    ``"trial"`` while the run looks for its starting temperature, and ``"anneal"`` afterwards. ``frozen`` counts the
    temperatures without progress, ``annealings`` the solutions that froze, and ``restarting`` says that the solution
    being evaluated is a new one to anneal. A generation is one temperature.
    """

    walk: MetropolisWalk | None = None
    first: Solution | None = None
    stage: str = "melt"
    trial_temperature: float = _COLDEST
    initial_temperature: float | None = None
    frozen: int = 0
    annealings: int = 0
    restarting: bool = False


class SA(TrajectoryAlgorithm[SAState]):
    """Simulated annealing (Kirkpatrick et al., 1983) with the schedule of Johnson et al. (1989, Figures 3 and 7).

    An annealing starts with a random solution. At each temperature T it evaluates ``size_factor`` times the size of the
    neighbourhood in random moves and makes each one with the Metropolis rule: always when it does not raise the
    objective, and with probability exp(-d / T) when it raises it by d. T is then multiplied by ``cooling``. The solution
    is frozen after five temperatures that made at most ``min_acceptance`` of their moves and did not improve the best
    solution of the annealing, and another annealing starts, at the same temperature as the first.

    The paper finds the starting temperature with "an abbreviated trial annealing run" that it does not describe. Here
    the trial makes one neighbourhood of random moves to measure the mean increase d of those that worsen the solution,
    starts at the T that would accept d with probability ``initial_acceptance``, and evaluates one neighbourhood of moves
    at each temperature until it makes at most that fraction of them. Its evaluations count.

    ``run`` evaluates the moves of a problem with an incremental objective in the kernel. :meth:`ask` gives one whole
    solution at a time; with the same evaluations, it makes the same moves. ``config`` is what ``SAConfig.to_dict()``
    builds.

    Examples
    --------
    >>> sa = SA(SAConfig.default().to_dict(), kernel)
    >>> result = sa.run(problem, ("max_evaluations", 10_000_000), seed=1)
    """

    name: ClassVar[str] = "sa"

    def __init__(self, config: dict[str, Any], kernel: KernelBackend | None = None) -> None:
        self._config = SAConfig.from_dict(dict(config))
        super().__init__(self._config.to_dict(), kernel)

    def run(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        """Run until the budget, a hypervolume target or a stop request of the live callback ends it."""
        result = super().run(*args, **kwargs)
        st = self._require_state()
        if st.annealings == 0 and st.n_eval >= st.max_evals:
            where = (
                f"at temperature {self._running()[1].temperature:.3g}" if st.stage == "anneal" else "looking for its starting temperature"
            )
            warnings.warn(
                f"SA spent its {st.n_eval} evaluations before the solution froze, {where}. Raise max_evaluations or lower size_factor.",
                RuntimeWarning,
                stacklevel=2,
            )
        return result

    def _first_state(self, problem: ProblemProtocol, rng: np.random.Generator, budget: int) -> SAState:
        config: dict[str, Any] = self._config.for_problem(problem).to_dict()
        self.cfg = config
        walk = MetropolisWalk(problem, config["neighborhood"], kernel=self.kernel, eval_strategy=self._strategy)
        first, fields = self._start(problem, rng, budget)
        walk.start(first.x, first.objective, first.constraints)
        st = SAState(**fields, walk=walk, first=first)
        if walk.size == 0:  # A solution without neighbours: every evaluation takes another one.
            st.restarting = True
        elif config["initial_temperature"] is not None:
            self._anneal(st, config["initial_temperature"])
        return st

    def _step(self, problem: ProblemProtocol) -> bool:
        st, walk = self._running()
        if st.restarting:
            return super()._step(problem)
        st.n_eval += walk.run(min(walk.stop_interval, self._length(st) - walk.tried, st.max_evals - st.n_eval), st.rng)
        return self._end_generation(st) if self._cooled(st) else live_should_stop(self._live_cb)

    def _propose(self, st: SAState) -> NDArray[Any]:
        st, walk = self._running()
        return self._new_solution(walk.problem, st.rng) if st.restarting else walk.ask(st.rng)

    def _receive(self, st: SAState, X: NDArray[Any], F: FloatArray, G: FloatArray | None) -> bool:
        st, walk = self._running()
        if not st.restarting:
            walk.tell({"F": F, "G": G})
            return self._cooled(st)
        walk.start(X[0], float(F[0, 0]), None if G is None else G[0])
        self._remember(st, walk.best)
        if walk.size == 0:
            return True
        assert st.initial_temperature is not None
        self._anneal(st, st.initial_temperature)
        return False

    def _length(self, st: SAState) -> int:
        """The moves to evaluate at the current temperature."""
        st, walk = self._running()
        return max(1, round(self.cfg["size_factor"] * walk.size)) if st.stage == "anneal" else walk.size

    def _cooled(self, st: SAState) -> bool:
        """At the end of a temperature, choose the next one and return true."""
        st, walk = self._running()
        if walk.tried < self._length(st):
            return False
        walk.settle()
        self._remember(st, walk.best)
        if st.stage == "anneal":
            st.frozen = (0 if walk.improved else st.frozen) + (walk.acceptance <= self.cfg["min_acceptance"])
            if st.frozen >= _FROZEN:
                st.annealings += 1
                st.restarting = True
            else:
                walk.set_temperature(max(_COLDEST, walk.temperature * self.cfg["cooling"]))
        elif st.stage == "melt":
            st.stage = "trial"
            st.trial_temperature = max(_COLDEST, -walk.mean_rise / math.log(self.cfg["initial_acceptance"]))
            walk.set_temperature(st.trial_temperature)
        elif walk.acceptance <= self.cfg["initial_acceptance"]:
            self._anneal_first(st, walk.temperature)
        elif not walk.climbed:
            # So many moves are neutral that the fraction never falls so low: the temperature does not change it.
            self._anneal_first(st, st.trial_temperature)
        else:
            walk.set_temperature(max(_COLDEST, walk.temperature * self.cfg["cooling"]))
        return True

    def _anneal_first(self, st: SAState, temperature: float) -> None:
        """Go back to the first solution, already evaluated, and anneal it."""
        st, walk = self._running()
        assert st.first is not None
        walk.start(st.first.x, st.first.objective, st.first.constraints)
        self._anneal(st, temperature)

    @staticmethod
    def _anneal(st: SAState, temperature: float) -> None:
        """Anneal the current solution of the walk from ``temperature``."""
        assert st.walk is not None
        st.stage, st.initial_temperature = "anneal", float(temperature)
        st.frozen, st.restarting = 0, False
        st.walk.set_temperature(st.initial_temperature)

    def _current(self, st: SAState) -> Solution:
        st, walk = self._running()
        walk.settle()
        self._remember(st, walk.best)
        return walk.solution

    def _result_rows(self, st: SAState) -> dict[str, Any]:
        """The best solution, the current one, and where the schedule stands."""
        st, walk = self._running()
        return {
            **super()._result_rows(st),
            "annealings": st.annealings,
            "temperature": walk.temperature,
            "initial_temperature": st.initial_temperature,
        }

    def _running(self) -> tuple[SAState, MetropolisWalk]:
        st = self._require_state()
        assert st.walk is not None
        return st, st.walk


__all__ = ["SA", "SAState"]
