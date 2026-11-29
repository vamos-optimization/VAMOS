"""GDE3, the third evolution step of Generalized Differential Evolution.

Reference:
    S. Kukkonen and J. Lampinen, "GDE3: The third Evolution Step of Generalized Differential
    Evolution", 2005 IEEE Congress on Evolutionary Computation, vol. 1, pp. 443-450, 2005,
    doi:10.1109/CEC.2005.1554717.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from vamos.engine.algorithm.components.evaluation import extract_evaluation_arrays
from vamos.engine.algorithm.components.hooks import live_should_stop, send_live_generation
from vamos.engine.algorithm.components.state import record_archive_rows
from vamos.engine.algorithm.components.termination import capped_offspring_size
from vamos.foundation.kernel import default_kernel
from vamos.foundation.observer import RunContext

from .dominance import constraint_violations, gde3_selection
from .pruning import prune
from .setup import initialize_gde3_run
from .state import GDE3State, build_gde3_result, result_objectives

if TYPE_CHECKING:
    from vamos.engine.hooks.live_viz import LiveVisualization
    from vamos.foundation.eval.backends import EvaluationBackend
    from vamos.foundation.kernel.backend import KernelBackend
    from vamos.foundation.problem.types import ProblemProtocol

__all__ = ["GDE3", "next_generation"]


def next_generation(
    st: GDE3State, X_trial: np.ndarray[Any, Any], F_trial: np.ndarray[Any, Any], G_trial: np.ndarray[Any, Any] | None
) -> None:
    """Apply Eq. 3 to the population with the evaluated trial vectors of its first ``len(X_trial)`` targets.

    Each trial replaces its target when it weakly constraint-dominates it; a feasible trial that its
    feasible target does not dominate joins the population as well, after the ``pop_size`` targets
    and in their order. A population that grew is pruned back to ``pop_size`` (see
    :func:`~vamos.engine.algorithm.gde3.pruning.prune`). Targets without a trial, those after the
    last one the budget allowed, stay as they are.
    """
    k = X_trial.shape[0]
    C_trial = constraint_violations(G_trial, k, st.constraint_mode)
    replaced, added = gde3_selection(st.F[:k], st.C[:k], F_trial, C_trial)
    X, F, C = st.X.copy(), st.F.copy(), st.C.copy()
    G = None if st.G is None else st.G.copy()
    winners = np.flatnonzero(replaced)
    X[winners], F[winners], C[winners] = X_trial[winners], F_trial[winners], C_trial[winners]
    if G is not None and G_trial is not None:
        G[winners] = G_trial[winners]
    if added.any():
        X = np.vstack([X, X_trial[added]])
        F = np.vstack([F, F_trial[added]])
        C = np.vstack([C, C_trial[added]])
        if G is not None and G_trial is not None:
            G = np.vstack([G, G_trial[added]])
        keep = prune(F, C, st.pop_size, st.selection_kernels)
        X, F, C = X[keep], F[keep], C[keep]
        G = None if G is None else G[keep]
    st.X, st.F, st.C, st.G = X, F, C, G
    st.added = int(added.sum())
    st.growth += st.added


class GDE3:
    """GDE3: Generalized Differential Evolution, its third version (Kukkonen and Lampinen, 2005).

    A population of ``pop_size`` real vectors (NP) evolves by DE/rand/1/bin: each generation makes one
    trial vector per target vector from the current population (see
    :mod:`vamos.engine.algorithm.gde3.variation`) and evaluates the trials as one batch. Each trial
    then competes with its target by weak constraint-domination (see
    :mod:`vamos.engine.algorithm.gde3.dominance`): it replaces a target it weakly
    constraint-dominates, and joins the population next to its target when both are feasible and
    neither dominates the other. A population that grew, to between NP and 2 NP vectors, is pruned
    back to NP by non-dominated sorting under constraint-domination and crowding distance, one
    vector at a time (see :mod:`vamos.engine.algorithm.gde3.pruning`).

    The initial population takes ``pop_size`` evaluations and each generation ``pop_size``; when the
    budget ends inside a generation, the trials of the first targets, in population order, are
    evaluated and the other targets stay. Budgets are exact.

    Parameters
    ----------
    config : dict
        Algorithm configuration, as ``GDE3Config.to_dict()`` builds it, with keys:
        - pop_size (int): NP, at least 4
        - cr (float): the crossover rate CR, in [0, 1]
        - f (float): the scale factor F, positive
        - repair, initializer, constraint_mode, result_mode, external_archive, live_callback_mode
        An HV target is a termination criterion, ``("hv", {...})``, not a configuration key.
    kernel : KernelBackend, optional
        Backend whose compiled crowding truncation the pruning uses, when it has one.

    Examples
    --------
    >>> gde3 = GDE3(GDE3Config.default().to_dict(), kernel)
    >>> result = gde3.run(problem, ("max_evaluations", 25000), seed=1)

    Ask/tell interface, one generation of trial vectors per ``ask``:

    >>> gde3.initialize(problem, ("max_evaluations", 25000), seed=1)
    >>> while not gde3.should_terminate():
    ...     X = gde3.ask()
    ...     gde3.tell(evaluate(X))
    >>> result = gde3.result()
    """

    def __init__(self, config: dict[str, Any], kernel: KernelBackend | None = None) -> None:
        self.cfg = config
        self.kernel = kernel or default_kernel()
        self._st: GDE3State | None = None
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
        """Run GDE3 until the budget, an HV target or a stop request of the live callback ends it."""
        self.initialize(problem, termination, seed, eval_strategy, live_viz)
        assert self._strategy is not None and self._live_cb is not None
        stop_requested = live_should_stop(self._live_cb)
        while not stop_requested and not self.should_terminate():
            X_trial = self.ask()
            stop_requested = self.tell(self._strategy.evaluate(X_trial, problem))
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
        """Create and evaluate the initial population (``pop_size`` evaluations)."""
        st, live_cb, strategy = initialize_gde3_run(self.cfg, self.kernel, problem, termination, seed, eval_strategy, live_viz)
        self._st, self._live_cb, self._strategy = st, live_cb, strategy
        st.hv_reached = self._hv_target_reached()
        live_cb.on_start(
            RunContext(problem=problem, algorithm=self, config=self.cfg, algorithm_name="gde3", engine_name=str(self.kernel.name))
        )
        # Generation 0 is the evaluated initial population, as in every algorithm.
        send_live_generation(live_cb, 0, st)

    def ask(self) -> np.ndarray[Any, Any]:
        """The trial vectors of the next generation, one per target, capped to the remaining budget.

        A generation always draws the trials of all ``pop_size`` targets; when fewer evaluations
        remain, the trials of the first targets are returned.

        Raises
        ------
        RuntimeError
            If called before ``initialize()``, with trials that ``tell()`` has not received, or when
            the budget is exhausted.
        """
        if self._st is None:
            raise RuntimeError("Algorithm not initialized. Call initialize() first.")
        st = self._st
        if st.pending_offspring is not None:
            raise RuntimeError("Previous offspring not yet consumed by tell().")
        request = capped_offspring_size(st.n_eval, st.max_evals, st.pop_size, "GDE3")
        assert st.variation is not None
        X_trial = st.variation.trials(st.X, st.rng)[:request]
        st.pending_offspring = X_trial
        return X_trial.copy()

    def tell(self, eval_result: Any, problem: ProblemProtocol | None = None) -> bool:
        """Receive the evaluated trial vectors and select the next generation.

        Parameters
        ----------
        eval_result : Any
            Objective values as ``np.ndarray``, or an object/dict with ``F`` and optional ``G``
            constraint values, one row per trial vector of the last ``ask()``.
        problem : ProblemProtocol | None
            Unused, kept for interface consistency.

        Returns
        -------
        bool
            ``True`` when the HV target of an ``("hv", ...)`` termination is reached or the live
            callback asks to stop.

        Raises
        ------
        RuntimeError
            If called before ``ask()``.
        """
        if self._st is None or self._st.pending_offspring is None:
            raise RuntimeError("No pending offspring. Call ask() first.")
        st = self._st
        X_trial = st.pending_offspring
        assert X_trial is not None
        F_trial, G_trial = extract_evaluation_arrays(
            eval_result, st.constraint_mode, st.n_constraints, algorithm="GDE3", n_rows=X_trial.shape[0], n_obj=st.F.shape[1]
        )
        F_trial = np.asarray(F_trial, dtype=np.float64)
        G_trial = None if G_trial is None else np.asarray(G_trial, dtype=np.float64)
        st.pending_offspring = None
        st.n_eval += X_trial.shape[0]
        # The external archive receives every evaluated trial vector.
        record_archive_rows(st, X_trial, F_trial, G_trial)
        next_generation(st, X_trial, F_trial, G_trial)
        st.generation += 1
        # The HV target is checked once per generation, on the rows the result reports.
        st.hv_reached = st.hv_reached or self._hv_target_reached()
        stop_requested = False
        if self._live_cb is not None:
            send_live_generation(self._live_cb, st.generation, st)
            stop_requested = live_should_stop(self._live_cb)
        return stop_requested or st.hv_reached

    def should_terminate(self) -> bool:
        """Whether the budget is spent or the HV target is reached."""
        if self._st is None:
            return True
        return self._st.n_eval >= self._st.max_evals or self._st.hv_reached

    def result(self) -> dict[str, Any]:
        """The result so far, as ``run`` returns it (see :func:`~vamos.engine.algorithm.gde3.state.build_gde3_result`)."""
        if self._st is None:
            raise RuntimeError("Algorithm not initialized.")
        if self._live_cb is not None:
            self._live_cb.on_end(final_F=self._st.F)
        return build_gde3_result(self._st)

    @property
    def state(self) -> GDE3State | None:
        """The current state of the run."""
        return self._st

    def _hv_target_reached(self) -> bool:
        st = self._st
        tracker = None if st is None else st.hv_tracker
        return bool(st is not None and tracker is not None and tracker.enabled and tracker.reached(result_objectives(st)))
