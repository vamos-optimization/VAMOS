"""PESA-II, region-based selection in the Pareto Envelope-based Selection Algorithm.

References:
    D. W. Corne, N. R. Jerram, J. D. Knowles and M. J. Oates, "PESA-II: Region-based Selection in
    Evolutionary Multiobjective Optimization," Proceedings of the Genetic and Evolutionary
    Computation Conference (GECCO 2001), pp. 283-290, Morgan Kaufmann, 2001.

    D. W. Corne, J. D. Knowles and M. J. Oates, "The Pareto Envelope-based Selection Algorithm for
    Multiobjective Optimisation," Parallel Problem Solving from Nature (PPSN VI), LNCS 1917,
    pp. 839-848, Springer, 2000.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

from vamos.engine.algorithm.components.evaluation import extract_evaluation_arrays
from vamos.engine.algorithm.components.hooks import live_should_stop, send_live_generation
from vamos.engine.algorithm.components.state import record_archive_rows
from vamos.engine.algorithm.components.termination import capped_offspring_size, hv_target_reached
from vamos.foundation.kernel import default_kernel
from vamos.foundation.observer import RunContext

from .archive import incorporate
from .selection import region_based_selection
from .setup import as_variation, initialize_pesa2_run
from .state import PESA2State, build_pesa2_result

if TYPE_CHECKING:
    from vamos.engine.hooks.live_viz import LiveVisualization
    from vamos.foundation.eval.backends import EvaluationBackend
    from vamos.foundation.kernel.backend import KernelBackend
    from vamos.foundation.problem.types import ProblemProtocol

__all__ = ["PESA2", "make_candidates"]


def make_candidates(st: PESA2State, n: int) -> NDArray[Any]:
    """``n`` candidates of an internal population, made from parents of the archive chosen by region-based selection.

    PESA's step 3: "With probability p_C, select two parents from EP, produce a single child via
    crossover, and mutate the child. With probability (1 - p_C), select one parent and mutate it to
    produce a child." The crossover's probability is ``p_C``: each candidate is the first child of a
    crossover of ``parents_per_group`` parents, then mutated, and a group that the crossover does
    not recombine gives a copy of its first parent, so its candidate is a mutated parent, as the
    paper's second case (its other parents are drawn and unused). The paper does not say which child
    of a crossover with two children is kept: VAMOS keeps the first, as jMetal; Platypus keeps both.
    The parents are drawn independently, so two of them may be the same member.
    """
    variation = as_variation(st.variation)
    parents = region_based_selection(st.F, st.bisections, n * variation.parents_per_group, st.rng)
    children = variation.recombine(st.X[parents], st.rng)
    first_children = np.ascontiguousarray(np.asarray(children)[:: variation.children_per_group])
    return np.asarray(variation.mutate(first_children, st.rng))


class PESA2:
    """PESA-II: the Pareto Envelope-based Selection Algorithm with region-based selection (Corne et al., 2001).

    PESA-II keeps an archive of non-dominated solutions, the external population, and makes an
    internal population of candidates at each generation. An adaptive grid divides the objective
    space over the archive into hyperboxes; region-based selection picks each parent from the
    archive by a binary tournament between two occupied hyperboxes, the one with fewer members
    winning, and then a member of the winner at random (see
    :mod:`vamos.engine.algorithm.pesa2.selection`). The candidates are evaluated and offered to the
    archive as PESA's (see :mod:`vamos.engine.algorithm.pesa2.archive`), and the result is the archive.

    Parameters
    ----------
    config : dict
        Algorithm configuration, as ``PESA2Config.to_dict()`` builds it, with keys:
        - pop_size (int): the archive's size, the most solutions the result holds
        - internal_population_size (int): the candidates each generation makes
        - bisections (int): how many times the grid bisects each objective's range
        - crossover, mutation (tuple): the variation, e.g. ("sbx", {"prob": 0.9, "eta": 20})
        - repair, initializer, constraint_mode, result_mode, external_archive, live_callback_mode
        An HV target is a termination criterion, ``("hv", {...})``, not a configuration key.
    kernel : KernelBackend
        Backend whose variation kernels the crossover and the mutation use.

    Examples
    --------
    >>> pesa2 = PESA2(PESA2Config.default(n_var=30).to_dict(), kernel)
    >>> result = pesa2.run(problem, ("max_evaluations", 25000), seed=1)

    Ask/tell interface, one internal population per ``ask``:

    >>> pesa2.initialize(problem, ("max_evaluations", 25000), seed=1)
    >>> while not pesa2.should_terminate():
    ...     X = pesa2.ask()
    ...     pesa2.tell(evaluate(X))
    >>> result = pesa2.result()
    """

    def __init__(self, config: dict[str, Any], kernel: KernelBackend | None = None) -> None:
        self.cfg = config
        self.kernel = kernel or default_kernel()
        self._st: PESA2State | None = None
        self._live_cb: LiveVisualization | None = None
        self._strategy: EvaluationBackend | None = None

    def run(
        self,
        problem: ProblemProtocol,
        termination: tuple[str, Any] = ("max_evaluations", 25000),
        seed: int = 0,
        eval_strategy: EvaluationBackend | None = None,
        live_viz: LiveVisualization | None = None,
    ) -> dict[str, Any]:
        """Run PESA-II until the budget, an HV target or a stop request of the live callback ends it."""
        self.initialize(problem, termination, seed, eval_strategy, live_viz)
        assert self._live_cb is not None and self._strategy is not None
        stop_requested = live_should_stop(self._live_cb)
        while not stop_requested and not self.should_terminate():
            X = self.ask()
            self.tell(self._strategy.evaluate(X, problem))
            stop_requested = live_should_stop(self._live_cb)
        return self.result()

    # -------------------------------------------------------------------------
    # Ask/tell interface
    # -------------------------------------------------------------------------

    def initialize(
        self,
        problem: ProblemProtocol,
        termination: tuple[str, Any] = ("max_evaluations", 25000),
        seed: int = 0,
        eval_strategy: EvaluationBackend | None = None,
        live_viz: LiveVisualization | None = None,
    ) -> None:
        """Evaluate the initial internal population and incorporate it into the empty archive."""
        st, live_cb, strategy, _ = initialize_pesa2_run(self.cfg, self.kernel, problem, termination, seed, eval_strategy, live_viz)
        self._st, self._live_cb, self._strategy = st, live_cb, strategy
        st.hv_reached = hv_target_reached(st)
        ctx = RunContext(problem=problem, algorithm=self, config=self.cfg, algorithm_name="pesa2", engine_name=str(self.kernel.name))
        live_cb.on_start(ctx)
        # Generation 0 is the archive of the evaluated initial internal population.
        send_live_generation(live_cb, 0, st)

    def ask(self) -> NDArray[Any]:
        """The next internal population, capped to the remaining budget: the rows to evaluate."""
        if self._st is None:
            raise RuntimeError("Algorithm not initialized. Call initialize() first.")
        if self._st.pending_offspring is not None:
            raise RuntimeError("Previous offspring not yet consumed by tell().")
        st = self._st
        n = capped_offspring_size(st.n_eval, st.max_evals, st.offspring_size, "PESA-II")
        X = make_candidates(st, n)
        st.pending_offspring = X
        return X.copy()

    def tell(self, eval_result: Any, problem: ProblemProtocol | None = None) -> bool:
        """Incorporate the evaluated internal population into the archive; return whether the HV target is reached.

        ``eval_result`` is an array of objective values, an object with ``F`` (and ``G``) or a mapping
        with ``"F"`` (and ``"G"``), one row per row that ``ask`` returned. A problem with constraints
        needs its ``G``.
        """
        if self._st is None:
            raise RuntimeError("Algorithm not initialized. Call initialize() first.")
        st = self._st
        if st.pending_offspring is None:
            raise RuntimeError("No pending offspring. Call ask() first.")
        X = st.pending_offspring
        n_constraints = st.G.shape[1] if st.G is not None and st.constraint_mode != "none" else 0
        F, G = extract_evaluation_arrays(
            eval_result, st.constraint_mode, n_constraints, algorithm="PESA-II", n_rows=X.shape[0], n_obj=st.F.shape[1]
        )
        st.pending_offspring = None
        st.n_eval += X.shape[0]
        if st.archive_manager is not None:
            # The external archive receives every evaluated candidate, whether it joins PESA-II's archive or not.
            record_archive_rows(st, X, F, G)
        incorporate(st, X, F, G)
        st.internal_X, st.internal_F, st.internal_G = X, F, G
        st.generation += 1
        if self._live_cb is not None:
            send_live_generation(self._live_cb, st.generation, st)
        st.hv_reached = hv_target_reached(st)
        return st.hv_reached

    def should_terminate(self) -> bool:
        """Whether the budget is spent or the HV target was reached at the last generation."""
        if self._st is None:
            return True
        return self._st.n_eval >= self._st.max_evals or self._st.hv_reached

    def result(self) -> dict[str, Any]:
        """The result so far, as ``run`` returns it."""
        if self._st is None:
            raise RuntimeError("Algorithm not initialized.")
        if self._live_cb is not None:
            self._live_cb.on_end(final_F=self._st.F)
        return build_pesa2_result(self._st)

    @property
    def state(self) -> PESA2State | None:
        """The current state of the run."""
        return self._st
