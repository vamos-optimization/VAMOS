"""PAES, the Pareto Archived Evolution Strategy.

References:
    J. D. Knowles and D. W. Corne, "The Pareto Archived Evolution Strategy: A New Baseline Algorithm
    for Pareto Multiobjective Optimisation," Proceedings of the 1999 Congress on Evolutionary
    Computation (CEC'99), pp. 98-105, 1999.

    J. D. Knowles and D. W. Corne, "Approximating the Nondominated Front Using the Pareto Archived
    Evolution Strategy," Evolutionary Computation, vol. 8, no. 2, pp. 149-172, 2000.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

from vamos.engine.algorithm.components.hooks import live_should_stop, send_live_generation
from vamos.engine.algorithm.components.lifecycle import evaluate_batch
from vamos.engine.algorithm.components.state import record_archive_rows
from vamos.engine.algorithm.components.termination import hv_target_reached, remaining_evaluations
from vamos.foundation.kernel import default_kernel
from vamos.foundation.observer import RunContext

from .acceptance import Outcome, paes_step
from .setup import initialize_paes_run
from .state import PAESState, build_paes_result

if TYPE_CHECKING:
    from vamos.engine.hooks.live_viz import LiveVisualization
    from vamos.foundation.eval.backends import EvaluationBackend
    from vamos.foundation.kernel.backend import KernelBackend
    from vamos.foundation.problem.types import ProblemProtocol

__all__ = ["PAES"]


def _mutant(st: PAESState) -> NDArray[Any]:
    """A mutated copy of the current solution, as one row."""
    if st.mutate is None:
        raise RuntimeError("PAES's mutation is not initialized.")
    return np.asarray(st.mutate(st.current_X, st.rng)).reshape(1, -1)


def _take(st: PAESState, X: NDArray[Any], F: NDArray[Any], G: NDArray[Any] | None) -> Outcome:
    """Count the evaluated mutant, offer it to the external archive, and let PAES decide on it."""
    st.n_eval += 1
    if st.archive_manager is not None:
        # The external archive receives every evaluated mutant, accepted or not.
        record_archive_rows(st, X, F.reshape(1, -1), None if st.G is None or G is None else G.reshape(1, -1))
    return paes_step(st, X[0], F, G)


def _advance_step(st: PAESState) -> bool:
    """Count one mutant; return whether it completes a generation of ``pop_size`` mutants."""
    st.steps += 1
    if st.steps % st.pop_size != 0:
        return False
    st.generation = st.steps // st.pop_size
    return True


def _check_hv_target(st: PAESState) -> bool:
    """Measure an ``("hv", ...)`` target at a generation boundary and remember the outcome.

    The target is measured on the rows the result reports: the external archive, or PAES's own archive
    with ``result_mode="population"``.
    """
    st.hv_reached = hv_target_reached(st)
    return st.hv_reached


def _send_final_live_generation(st: PAESState, live_cb: LiveVisualization) -> None:
    """Report the mutants after the last full generation once, as the next generation."""
    if st.steps % st.pop_size == 0 or st.live_final_steps == st.steps:
        return
    st.live_final_steps = st.steps
    send_live_generation(live_cb, st.generation + 1, st)


def _evaluated_rows(eval_result: Any, n_obj: int) -> tuple[NDArray[np.float64], NDArray[Any] | None]:
    """The objective and constraint values ``tell`` receives: an array, an object with ``F`` (and ``G``) or a mapping."""
    if hasattr(eval_result, "F"):
        F, G = eval_result.F, getattr(eval_result, "G", None)
    elif isinstance(eval_result, dict):
        F, G = eval_result["F"], eval_result.get("G")
    else:
        F, G = eval_result, None
    values = np.asarray(F, dtype=np.float64)
    if values.size != n_obj:
        raise ValueError(f"PAES evaluates one mutant at a time: tell() needs {n_obj} objective values, got shape {values.shape}.")
    return values.reshape(n_obj), None if G is None else np.asarray(G, dtype=np.float64).reshape(-1)


class PAES:
    """The Pareto Archived Evolution Strategy, (1+1)-PAES (Knowles and Corne, 1999 and 2000).

    PAES is a (1+1) evolution strategy: each step mutates a copy of the current solution and decides,
    with its archive of non-dominated solutions, whether the mutant replaces the current solution and
    whether it joins the archive. An adaptive grid measures how crowded each region of the archive
    is. See :mod:`vamos.engine.algorithm.paes.acceptance` for the rules.

    Parameters
    ----------
    config : dict
        Algorithm configuration, as ``PAESConfig.to_dict()`` builds it, with keys:
        - pop_size (int): the archive's size, the most solutions the result holds
        - bisections (int): how many times the grid bisects each objective's range
        - mutation (tuple): the mutation operator, e.g. ("pm", {"prob": "1/n", "eta": 20})
        - repair, initializer, constraint_mode, result_mode, external_archive, live_callback_mode
        An HV target is a termination criterion, ``("hv", {...})``, not a configuration key.
    kernel : KernelBackend
        Backend whose variation kernels the mutation uses.

    Examples
    --------
    >>> paes = PAES(PAESConfig.default(n_var=30).to_dict(), kernel)
    >>> result = paes.run(problem, ("max_evaluations", 25000), seed=1)

    Ask/tell interface, one mutant per ``ask``:

    >>> paes.initialize(problem, ("max_evaluations", 25000), seed=1)
    >>> while not paes.should_terminate():
    ...     X = paes.ask()
    ...     paes.tell(evaluate(X))
    >>> result = paes.result()
    """

    def __init__(self, config: dict[str, Any], kernel: KernelBackend | None = None) -> None:
        self.cfg = config
        self.kernel = kernel or default_kernel()
        self._st: PAESState | None = None
        self._live_cb: LiveVisualization | None = None
        self._max_eval = 0

    def _start(
        self,
        problem: ProblemProtocol,
        termination: tuple[str, Any],
        seed: int,
        eval_strategy: EvaluationBackend | None,
        live_viz: LiveVisualization | None,
    ) -> tuple[PAESState, LiveVisualization, EvaluationBackend]:
        st, live_cb, strategy, max_eval, _ = initialize_paes_run(self.cfg, self.kernel, problem, termination, seed, eval_strategy, live_viz)
        self._st, self._live_cb, self._max_eval = st, live_cb, max_eval
        ctx = RunContext(problem=problem, algorithm=self, config=self.cfg, algorithm_name="paes", engine_name=str(self.kernel.name))
        live_cb.on_start(ctx)
        # Generation 0 is the evaluated initial solution, as in every algorithm.
        send_live_generation(live_cb, 0, st)
        return st, live_cb, strategy

    def run(
        self,
        problem: ProblemProtocol,
        termination: tuple[str, Any] = ("max_evaluations", 25000),
        seed: int = 0,
        eval_strategy: EvaluationBackend | None = None,
        live_viz: LiveVisualization | None = None,
    ) -> dict[str, Any]:
        """Run PAES until the budget, an HV target or a stop request of the live callback ends it."""
        st, live_cb, strategy = self._start(problem, termination, seed, eval_strategy, live_viz)
        stop_requested = live_should_stop(live_cb)
        while st.n_eval < self._max_eval and not stop_requested:
            X = _mutant(st)
            F, G = evaluate_batch(problem, strategy, X, st.constraint_mode)
            _take(st, X, np.asarray(F, dtype=np.float64).reshape(-1), None if G is None else np.asarray(G).reshape(-1))
            new_generation = _advance_step(st)
            if new_generation:
                send_live_generation(live_cb, st.generation, st)
            stop_requested = live_should_stop(live_cb)
            # The HV target is checked once per generation, as in SMS-EMOA.
            if new_generation and _check_hv_target(st):
                break
        _send_final_live_generation(st, live_cb)
        live_cb.on_end(final_F=st.F)
        return build_paes_result(st)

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
        """Evaluate the initial solution for an ask/tell loop."""
        self._start(problem, termination, seed, eval_strategy, live_viz)

    def ask(self) -> NDArray[Any]:
        """The next mutant of the current solution, one row to evaluate."""
        if self._st is None:
            raise RuntimeError("Algorithm not initialized. Call initialize() first.")
        if self._st.pending_offspring is not None:
            raise RuntimeError("Previous offspring not yet consumed by tell().")
        remaining_evaluations(self._st.n_eval, self._max_eval, "PAES")
        X = _mutant(self._st)
        self._st.pending_offspring = X
        return X.copy()

    def tell(self, eval_result: Any, problem: ProblemProtocol | None = None) -> bool:
        """Take the mutant's objective (and constraint) values; return whether the HV target is reached.

        ``eval_result`` is an array of objective values, an object with ``F`` (and ``G``) or a mapping
        with ``"F"`` (and ``"G"``). A problem with constraints needs its ``G``.
        """
        if self._st is None:
            raise RuntimeError("Algorithm not initialized. Call initialize() first.")
        st = self._st
        if st.pending_offspring is None:
            raise RuntimeError("No pending offspring. Call ask() first.")
        F, G = _evaluated_rows(eval_result, st.F.shape[1])
        if st.G is not None and G is None:
            raise ValueError("PAES's problem has constraints: tell() needs the mutant's constraint values G.")
        X, st.pending_offspring = st.pending_offspring, None
        _take(st, X, F, G)
        if _advance_step(st):
            if self._live_cb is not None:
                send_live_generation(self._live_cb, st.generation, st)
            _check_hv_target(st)
        return st.hv_reached

    def should_terminate(self) -> bool:
        """Whether the budget is spent or the HV target was reached at the last generation boundary."""
        if self._st is None:
            return True
        return self._st.n_eval >= self._max_eval or self._st.hv_reached

    def result(self) -> dict[str, Any]:
        """The result so far, as ``run`` returns it."""
        if self._st is None:
            raise RuntimeError("Algorithm not initialized.")
        if self._live_cb is not None:
            _send_final_live_generation(self._st, self._live_cb)
            self._live_cb.on_end(final_F=self._st.F)
        return build_paes_result(self._st)

    @property
    def state(self) -> PAESState | None:
        """The current state of the run."""
        return self._st
