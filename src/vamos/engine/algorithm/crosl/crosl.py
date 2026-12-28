"""CRO-SL, coral reefs optimization with substrate layers, for one objective of real variables.

Reference:
    S. Salcedo-Sanz, C. Camacho-Gomez, D. Molina and F. Herrera, "A Coral Reefs Optimization Algorithm with Substrate Layers
    and Local Search for Large Scale Global Optimization," 2016 IEEE Congress on Evolutionary Computation (CEC),
    pp. 3574-3581, 2016, doi:10.1109/CEC.2016.7744242.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
from numpy.typing import NDArray

from vamos.engine.algorithm.components.coordinate_search import CoordinateSearch
from vamos.engine.algorithm.components.single_objective import best_row, better
from vamos.engine.algorithm.config.cro import initial_corals
from vamos.engine.algorithm.config.crosl import CROSLConfig
from vamos.engine.algorithm.cro.base import ReefAlgorithm, ReefState
from vamos.engine.algorithm.cro.reef import Corals, Reef, best_coral, share, together
from vamos.foundation.constraints.utils import compute_violation

from .substrates import Layer, build_layer, real_bounds

if TYPE_CHECKING:
    from vamos.foundation.kernel.backend import KernelBackend
    from vamos.foundation.problem.types import ProblemProtocol

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]


@dataclass
class CROSLState(ReefState):
    """A CRO-SL run: its reef and substrates, the local search of each one, and what the current step is doing."""

    layers: tuple[Layer, ...] = ()
    xl: FloatArray = field(default_factory=lambda: np.zeros(0))
    xu: FloatArray = field(default_factory=lambda: np.zeros(0))
    # The substrate of each larva (-1 for those of the corals on their own) and the coral that it comes from.
    origins: IntArray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))
    parents: IntArray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))
    # The larva of each substrate that has improved its parent the most since the last local search, and by how much.
    promising: dict[int, tuple[tuple[float, float], Corals]] = field(default_factory=dict)
    searches: tuple[CoordinateSearch[Corals], ...] = ()
    # The larva where each search of this step started, and the evaluations that those under way have left.
    searched: dict[int, Corals] = field(default_factory=dict)
    searching: dict[int, int] = field(default_factory=dict)
    # The larvae of the step, which wait for the searches to settle.
    waiting: Corals | None = None
    steps: int = 0
    # The best solutions, as (violation, objective), at the end of the last steps.
    bests: deque[tuple[float, float]] = field(default_factory=deque)
    restarting: bool = False


class CROSL(ReefAlgorithm[CROSLState]):
    """Coral reefs optimization with substrate layers: the square where a coral lives says how it makes its larva.

    A step evaluates the larvae as one batch. In the steps with a local search, the searches of the substrates advance
    together, one solution of each in every batch. A restart evaluates the new corals as one batch.

    ``config`` is what ``CROSLConfig.to_dict()`` builds.

    Examples
    --------
    >>> crosl = CROSL(CROSLConfig.default(n_var=30).to_dict(), kernel)
    >>> result = crosl.run(problem, ("max_evaluations", 25000), seed=1)
    """

    name: ClassVar[str] = "crosl"

    def __init__(self, config: dict[str, Any], kernel: KernelBackend | None = None) -> None:
        super().__init__(CROSLConfig.from_dict(config).to_dict(), kernel)

    def _first_state(self, problem: ProblemProtocol, rng: np.random.Generator, budget: int) -> CROSLState:
        bounds = real_bounds(problem)
        kernels = self.kernel.variation_kernels()
        layers = tuple(build_layer(substrate, self.cfg, problem, kernels) for substrate in self.cfg["substrates"])
        step = float(self.cfg["local_search_step"])
        st = CROSLState(
            **self._reef_fields(problem, rng, budget),
            layers=layers,
            xl=bounds[0],
            xu=bounds[1],
            searches=tuple(CoordinateSearch(*bounds, step) for _ in layers),
        )
        st.bests.append(_best_values(st))
        return st

    # The solutions to evaluate.

    def _propose(self, st: CROSLState) -> NDArray[Any]:
        if st.restarting:
            return st.xl + st.rng.random((self._new_corals(st), st.xl.shape[0])) * (st.xu - st.xl)
        if st.searching:
            return np.concatenate([candidate for layer in st.searching if (candidate := st.searches[layer].candidate()) is not None])
        return self._larvae(st)

    def _larvae(self, st: CROSLState) -> FloatArray:
        """The larvae of the corals that spawn, substrate by substrate, and then those of the corals on their own."""
        variation, reef, rng = st.variation, st.reef, st.rng
        assert variation is not None and reef is not None
        # The squares belong to the substrates in turn; the larvae settle at random, so how they are arranged does not matter.
        home = np.flatnonzero(reef.occupied) % len(st.layers)
        corals = st.X.shape[0]
        order = rng.permutation(corals)
        spawners = share(float(self.cfg["spawning_fraction"]), corals)
        larvae: list[FloatArray] = []
        alone, origins, parents = [], [], []
        for layer, substrate in enumerate(st.layers):
            here = order[:spawners][home[order[:spawners]] == layer]
            grouped = here.shape[0] // substrate.group * substrate.group
            alone.append(here[grouped:])
            if grouped:
                larvae.append(substrate.larvae(st.X, here[:grouped], st.n_eval / st.max_evals, rng))
                parents.append(here[: grouped : substrate.group])
                origins.append(np.full(parents[-1].shape[0], layer, dtype=np.int64))
        alone.append(order[spawners:])
        brooding = np.concatenate(alone)
        if brooding.shape[0]:
            larvae.append(np.asarray(variation.mutate(st.X[brooding], rng), dtype=np.float64))
            parents.append(brooding)
            origins.append(np.full(brooding.shape[0], -1, dtype=np.int64))
        st.origins, st.parents = np.concatenate(origins), np.concatenate(parents)
        return np.concatenate(larvae)

    # Their evaluation.

    def _receive(self, st: CROSLState, X: NDArray[Any], F: FloatArray, G: FloatArray | None) -> bool:
        rows = Corals(X, F, G, compute_violation(G, n=X.shape[0]))
        if st.restarting:
            self._restart(st, rows)
            return True
        if st.searching:
            self._advance_searches(st, rows)
        else:
            st.waiting = rows
            self._note_promising(st, rows)
            st.steps += 1
            interval = self.cfg["local_search_interval"]
            if interval is not None and st.steps % int(interval) == 0:
                self._start_searches(st)
        # A run that ends in the middle of a local search takes what it has found.
        if st.searching and st.n_eval < st.max_evals:
            return False
        self._end_searches(st)
        assert st.waiting is not None
        self._end_step(st, st.waiting)
        st.waiting = None
        st.bests.append(_best_values(st))
        st.restarting = self._must_restart(st)
        return not st.restarting

    def _note_promising(self, st: CROSLState, larvae: Corals) -> None:
        """Keep the larva of each substrate that improves its parent the most, in violation and then in objective."""
        origins, parents = st.origins[: larvae.V.shape[0]], st.parents[: larvae.V.shape[0]]
        gains = np.column_stack([st.V[parents] - larvae.V, st.F[parents, 0] - larvae.F[:, 0]])
        for layer in range(len(st.layers)):
            here = np.flatnonzero(origins == layer)
            if not here.shape[0]:
                continue
            row = here[np.lexsort((gains[here, 1], gains[here, 0]))[-1]]
            gain = (float(gains[row, 0]), float(gains[row, 1]))
            if layer not in st.promising or gain > st.promising[layer][0]:
                st.promising[layer] = (gain, larvae.rows(np.array([row])))

    # The local search.

    def _start_searches(self, st: CROSLState) -> None:
        """Search from the larvae kept since the last time, but for those that are not better than the worst coral."""
        limit = self.cfg["local_search_evaluations"]
        evaluations = 2 * st.xl.shape[0] if limit is None else int(limit)
        worst = np.lexsort((st.F[:, 0], st.V))[-1]
        for layer, (_, larva) in sorted(st.promising.items()):
            if better(larva.V[0], larva.F[0, 0], st.V[worst], st.F[worst, 0]):
                search = st.searches[layer]
                search.start(larva)
                st.searched[layer] = larva
                if search.candidate() is not None:
                    st.searching[layer] = evaluations
        st.promising.clear()

    def _advance_searches(self, st: CROSLState, rows: Corals) -> None:
        for row, layer in enumerate(list(st.searching)[: rows.V.shape[0]]):
            search = st.searches[layer]
            search.receive(rows.rows(np.array([row])))
            st.searching[layer] -= 1
            if st.searching[layer] == 0 or search.candidate() is None:
                del st.searching[layer]

    def _end_searches(self, st: CROSLState) -> None:
        """Put each solution found in the square of its larva or, if the larva is not in the reef, in that of the worst coral."""
        reef = st.reef
        assert reef is not None
        for layer, larva in st.searched.items():
            reef.replace(larva.X[0], st.searches[layer].solution)
        st.searched.clear()
        st.searching.clear()

    # The restart.

    def _must_restart(self, st: CROSLState) -> bool:
        """Whether the best coral has stopped improving and the others are like it."""
        steps = self.cfg["restart_steps"]
        if steps is None or len(st.bests) <= int(steps) or st.n_eval >= st.max_evals:
            return False
        while len(st.bests) > int(steps) + 1:
            st.bests.popleft()
        (old_violation, old_objective), (violation, objective) = st.bests[0], st.bests[-1]
        feasible = violation == 0.0
        if feasible != (old_violation == 0.0) or (feasible and st.V.max() > 0.0):
            return False
        # Without a feasible coral, the violation takes the place of the objective.
        improvement = old_objective - objective if feasible else old_violation - violation
        if improvement >= float(self.cfg["restart_improvement"]) or self._new_corals(st) == 0:
            return False
        values = st.F[:, 0] if feasible else st.V
        return bool(values.max() - values.min() <= float(self.cfg["restart_diversity"]) * abs(values.max()))

    def _new_corals(self, st: CROSLState) -> int:
        """The random corals of a restart: with the best one, as many as at the start."""
        return initial_corals(float(self.cfg["occupancy"]), st.pop_size) - 1

    def _restart(self, st: CROSLState, rows: Corals) -> None:
        """Start a new reef with the best coral and the new ones."""
        st.reef = Reef(st.pop_size, together([self._best(st), rows]), st.rng, self.kernel.single_objective_kernels())
        self._show_reef(st)
        st.restarting = False
        st.promising.clear()
        for search in st.searches:
            search.reset()
        st.bests.clear()
        st.bests.append(_best_values(st))

    def _best(self, st: CROSLState) -> Corals:
        """The best solution, also in the middle of a step: a coral, a larva that waits or the solution of a local search."""
        held = [Corals(st.X, st.F, st.G, st.V)]
        if st.waiting is not None:
            held.append(st.waiting)
        held.extend(st.searches[layer].solution for layer in st.searched)
        return best_coral(together(held))


def _best_values(st: CROSLState) -> tuple[float, float]:
    """The violation and the objective of the best coral."""
    row = best_row(st.F, st.V)
    return float(st.V[row]), float(st.F[row, 0])


__all__ = ["CROSL", "CROSLState"]
