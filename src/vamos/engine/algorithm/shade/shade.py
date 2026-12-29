"""SHADE and L-SHADE, success-history based adaptive differential evolution for one objective.

References:
    R. Tanabe and A. Fukunaga, "Success-history based parameter adaptation for Differential Evolution," in 2013 IEEE
    Congress on Evolutionary Computation, pp. 71-78, 2013, doi:10.1109/CEC.2013.6557555 (SHADE).

    R. Tanabe and A. S. Fukunaga, "Improving the search performance of SHADE using linear population size reduction," in
    2014 IEEE Congress on Evolutionary Computation, pp. 1658-1665, 2014, doi:10.1109/CEC.2014.6900380 (L-SHADE).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
from numpy.typing import NDArray

from vamos.engine.algorithm.components.results import wants_population_result
from vamos.engine.algorithm.components.single_objective import SingleObjectiveAlgorithm, SingleObjectiveState, best_row, better
from vamos.engine.algorithm.components.termination import validate_initial_budget
from vamos.engine.algorithm.components.trial_repair import TrialRepair
from vamos.engine.algorithm.config.base import normalize_constraint_mode
from vamos.engine.algorithm.config.shade import LSHADEConfig, SHADEConfig
from vamos.foundation.constraints.utils import compute_violation

from .history import SuccessHistory
from .variation import current_to_pbest_1_bin, draw_vectors

if TYPE_CHECKING:
    from vamos.foundation.kernel.backend import KernelBackend
    from vamos.foundation.problem.types import ProblemProtocol

FloatArray = NDArray[np.float64]

# The best vectors that SHADE's x_pbest comes from: at least two, at most this fraction of the population.
_LEAST_PBEST = 2
_LARGEST_P = 0.2


@dataclass
class SHADEState(SingleObjectiveState):
    """The population of a run, its archive of replaced vectors and its memory of successful parameters.

    ``cr`` and ``f`` are the parameters of the trial vectors being evaluated, and ``archive_size`` the most vectors that
    the archive holds.
    """

    history: SuccessHistory = field(default_factory=lambda: SuccessHistory(1, terminal=False))
    archive: FloatArray = field(default_factory=lambda: np.zeros((0, 0)))
    archive_size: int = 0
    cr: FloatArray = field(default_factory=lambda: np.zeros(0))
    f: FloatArray = field(default_factory=lambda: np.zeros(0))
    repair: TrialRepair | None = None


class SHADE(SingleObjectiveAlgorithm[SHADEState]):
    """Success-history based adaptive differential evolution (Tanabe and Fukunaga, 2013).

    Each generation makes one trial vector per target vector with the current-to-pbest/1/bin strategy, whose CR and F come
    from a memory of the values that succeeded before (see :mod:`vamos.engine.algorithm.shade.history`), and evaluates them
    as one batch. A trial vector replaces its target when it is not worse; when it is better, the target goes to an archive
    that the strategy also draws from. Constraints follow the feasibility rule.

    The authors' L-SHADE program archives the trial vector instead of the target, and the results that the SHADE paper
    publishes are those of that version: ``archive_stores="trial"`` runs it.

    ``config`` is what ``SHADEConfig.to_dict()`` builds.

    Examples
    --------
    >>> shade = SHADE(SHADEConfig.default().to_dict(), kernel)
    >>> result = shade.run(problem, ("max_evaluations", 150000), seed=1)
    """

    name: ClassVar[str] = "shade"
    #: Whether the memory follows SHADE 1.1 (2014), with a terminal value for CR.
    terminal: ClassVar[bool] = False

    def __init__(self, config: dict[str, Any], kernel: KernelBackend | None = None) -> None:
        # A partial configuration takes the defaults, and a wrong value is rejected before any evaluation.
        super().__init__(self._complete(config), kernel)

    @staticmethod
    def _complete(config: dict[str, Any]) -> dict[str, Any]:
        return SHADEConfig.from_dict({"pop_size": SHADEConfig.default().pop_size, **config}).to_dict()

    def _generation_size(self) -> int | None:
        return int(self.cfg["pop_size"])

    def _first_state(self, problem: ProblemProtocol, rng: np.random.Generator, budget: int) -> SHADEState:
        size = int(self.cfg["pop_size"])
        validate_initial_budget(budget, size, self.label)
        constraint_mode = normalize_constraint_mode(self.cfg["constraint_mode"])
        rows = self._initial_rows(problem, rng, size, budget, constraint_mode)
        return SHADEState(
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
            history=SuccessHistory(int(self.cfg["memory_size"]), terminal=self.terminal),
            archive=np.zeros((0, int(problem.n_var))),
            archive_size=self._archive_size(size),
            repair=TrialRepair(self.cfg["repair"], rows.xl, rows.xu),
        )

    def _archive_size(self, pop_size: int) -> int:
        return _round(float(self.cfg["archive_rate"]) * pop_size)

    def _pbest_counts(self, st: SHADEState) -> NDArray[np.int64]:
        """How many of the best vectors ``x_pbest`` of each target comes from: a random fraction of the population."""
        n = st.X.shape[0]
        smallest = _LEAST_PBEST / n
        p = st.rng.uniform(smallest, max(smallest, _LARGEST_P), size=n)
        return np.maximum(np.asarray(np.floor(p * n + 0.5), dtype=np.int64), _LEAST_PBEST)

    def _propose(self, st: SHADEState) -> NDArray[Any]:
        assert st.repair is not None
        st.cr, st.f = st.history.draw(st.X.shape[0], st.rng)
        top = self._pbest_counts(st)
        ranking = np.lexsort((st.F[:, 0], st.V))
        kernels = self.kernel.single_objective_kernels()
        if kernels is not None:
            pbest, r1, r2 = draw_vectors(st.X.shape[0], st.archive.shape[0], ranking, top, st.rng)
            itself = np.arange(st.X.shape[0], dtype=np.int64)
            return st.repair.compiled_trials(kernels, st.X, st.archive, (itself, pbest, r1, r2), st.f, st.cr, st.rng)
        trial = current_to_pbest_1_bin(st.X, st.archive, ranking, top, st.cr, st.f, st.rng)
        return st.repair(trial, st.X, st.rng)

    def _receive(self, st: SHADEState, X: NDArray[Any], F: FloatArray, G: FloatArray | None) -> bool:
        k = X.shape[0]
        V = compute_violation(G, n=k)
        old_f, old_v = st.F[:k, 0], st.V[:k]
        improved = better(V, F[:, 0], old_v, old_f)
        won = np.flatnonzero(improved)
        # The improvement is in the objective or, when the violation changes, in the violation.
        same = V[won] == old_v[won]
        gain = np.where(same, old_f[won] - F[won, 0], old_v[won] - V[won])
        st.history.learn(st.cr[won], st.f[won], gain)
        archive = np.concatenate([st.archive, (st.X if self.cfg["archive_stores"] == "target" else X)[won]])

        # A tie also replaces the target.
        kept = np.flatnonzero(improved | ((V == old_v) & (F[:, 0] == old_f)))
        # New arrays: a live callback may keep the rows of an earlier generation.
        st.X, st.F, st.V = st.X.copy(), st.F.copy(), st.V.copy()
        st.X[kept], st.F[kept], st.V[kept] = X[kept], F[kept], V[kept]
        if st.G is not None and G is not None:
            st.G = st.G.copy()
            st.G[kept] = G[kept]

        self._resize(st)
        if archive.shape[0] > st.archive_size:
            archive = archive[st.rng.permutation(archive.shape[0])[: st.archive_size]]
        st.archive = archive
        return True

    def _resize(self, st: SHADEState) -> None:
        """Change the size of the population and of the archive for the next generation; SHADE keeps both."""

    def _result_rows(self, st: SHADEState) -> dict[str, Any]:
        """The best vector or, with ``result_mode="population"``, the whole population; ``population`` is always there."""
        population = {"X": st.X.copy(), "F": st.F.copy(), "G": None if st.G is None else st.G.copy()}
        if wants_population_result(st):
            return {**population, "population": population}
        row = [best_row(st.F, st.V)]
        return {**{key: None if rows is None else rows[row] for key, rows in population.items()}, "population": population}


class LSHADE(SHADE):
    """SHADE with linear population size reduction (Tanabe and Fukunaga, 2014).

    It is SHADE 1.1, whose memory of CR has a terminal value and whose fraction ``p`` of best vectors is fixed, with a
    population that shrinks linearly with the evaluations, from ``pop_size`` to ``min_pop_size`` at the end of the budget:
    after each generation, the worst vectors leave. The size of the archive follows that of the population.

    ``config`` is what ``LSHADEConfig.to_dict()`` builds.

    Examples
    --------
    >>> lshade = LSHADE(LSHADEConfig.default(n_var=30).to_dict(), kernel)
    >>> result = lshade.run(problem, ("max_evaluations", 300000), seed=1)
    """

    name: ClassVar[str] = "lshade"
    terminal: ClassVar[bool] = True

    @staticmethod
    def _complete(config: dict[str, Any]) -> dict[str, Any]:
        return LSHADEConfig.from_dict(dict(config)).to_dict()

    def _generation_size(self) -> int | None:
        return None

    def _pbest_counts(self, st: SHADEState) -> NDArray[np.int64]:
        n = st.X.shape[0]
        return np.full(n, max(_round(float(self.cfg["p"]) * n), _LEAST_PBEST), dtype=np.int64)

    def _resize(self, st: SHADEState) -> None:
        largest, smallest = int(self.cfg["pop_size"]), int(self.cfg["min_pop_size"])
        size = max(_round(largest + (smallest - largest) * (st.n_eval / st.max_evals)), smallest)
        if size >= st.X.shape[0]:
            return
        # The best ones, in the order they had.
        rows = np.sort(np.lexsort((st.F[:, 0], st.V))[:size])
        st.X, st.F, st.V = st.X[rows], st.F[rows], st.V[rows]
        st.G = None if st.G is None else st.G[rows]
        st.pop_size = st.offspring_size = size
        st.archive_size = self._archive_size(size)


def _round(value: float) -> int:
    """The nearest integer, a half upwards, as the papers' formulas are computed."""
    return math.floor(value + 0.5)


__all__ = ["LSHADE", "SHADE", "SHADEState"]
