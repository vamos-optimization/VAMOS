"""What the single-objective algorithms share: their runs, their ask/tell loop and how two solutions compare.

A subclass of :class:`SingleObjectiveAlgorithm` writes four things: its initial state, the solutions it proposes, what
it does with their evaluation and its result. Development after 1.6.0: new.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, ClassVar, Generic, TypeVar

import numpy as np
from numpy.typing import NDArray

from vamos.engine.algorithm.catalog import algorithm_label, check_encoding
from vamos.engine.algorithm.components.evaluation import extract_evaluation_arrays
from vamos.engine.algorithm.components.hooks import get_live_viz, live_should_stop, notify_generation, send_live_generation
from vamos.engine.algorithm.components.lifecycle import get_eval_strategy
from vamos.engine.algorithm.components.metrics import setup_hv_tracker
from vamos.engine.algorithm.components.population import initialize_evaluated_population, resolve_bounds
from vamos.engine.algorithm.components.state import AlgorithmState
from vamos.engine.algorithm.components.termination import hv_target_reached, parse_termination, remaining_evaluations
from vamos.foundation.constraints.utils import compute_violation
from vamos.foundation.encoding import normalize_encoding
from vamos.foundation.exceptions import ConfigurationError
from vamos.foundation.kernel import default_kernel
from vamos.foundation.observer import RunContext

if TYPE_CHECKING:
    from vamos.engine.hooks.live_viz import LiveVisualization
    from vamos.foundation.eval.backends import EvaluationBackend
    from vamos.foundation.kernel.backend import KernelBackend
    from vamos.foundation.problem.types import ProblemProtocol

FloatArray = NDArray[np.float64]


@dataclass
class SingleObjectiveState(AlgorithmState):
    """The rows of a single-objective run and ``V``, the constraint violation of each (0 when it is feasible).

    ``stop_requested`` is whether the live callback has asked to stop.
    """

    V: FloatArray = field(default_factory=lambda: np.zeros(0))
    n_constraints: int = 0
    hv_reached: bool = False
    stop_requested: bool = False


StateT = TypeVar("StateT", bound=SingleObjectiveState)


@dataclass(frozen=True)
class InitialRows:
    """The evaluated initial solutions of a run, and how many evaluations they took."""

    X: NDArray[Any]
    F: FloatArray
    G: FloatArray | None
    V: FloatArray
    evaluations: int
    xl: NDArray[Any]
    xu: NDArray[Any]


def better(violation: Any, objective: Any, other_violation: Any, other_objective: Any) -> Any:
    """Whether a solution is better than another, elementwise: less violation or, at the same violation, a lower objective.

    It is the feasibility rule of K. Deb, "An efficient constraint handling method for genetic algorithms," 2000. A tie is
    not better.
    """
    return (violation < other_violation) | ((violation == other_violation) & (objective < other_objective))


def best_row(F: FloatArray, V: FloatArray) -> int:
    """The row of the best solution, the first one on a tie."""
    return int(np.lexsort((F[:, 0], V))[0])


class SingleObjectiveAlgorithm(ABC, Generic[StateT]):
    """The run and the ask/tell loop of an algorithm for one objective.

    ``run`` and a loop of :meth:`ask` and :meth:`tell` with the same evaluations give the same result. Budgets are exact.
    """

    #: The name of the algorithm in the catalogue, which gives its label and the encodings it takes.
    name: ClassVar[str]

    def __init__(self, config: dict[str, Any], kernel: KernelBackend | None = None) -> None:
        self.cfg = config
        self.kernel = kernel or default_kernel()
        self._st: StateT | None = None
        self._live_cb: LiveVisualization = get_live_viz(None)
        self._strategy: EvaluationBackend = get_eval_strategy(None)

    # What an algorithm writes.

    @abstractmethod
    def _generation_size(self) -> int | None:
        """The evaluations of a generation, or ``None`` when they vary, so that ``n_gen`` gives no budget."""

    @abstractmethod
    def _first_state(self, problem: ProblemProtocol, rng: np.random.Generator, budget: int) -> StateT:
        """The state after evaluating the initial solutions."""

    @abstractmethod
    def _propose(self, st: StateT) -> NDArray[Any]:
        """The next solutions to evaluate; those beyond the budget are left out."""

    @abstractmethod
    def _receive(self, st: StateT, X: NDArray[Any], F: FloatArray, G: FloatArray | None) -> bool:
        """Take the evaluated solutions; return whether they complete a generation."""

    @abstractmethod
    def _result_rows(self, st: StateT) -> dict[str, Any]:
        """``X``, ``F`` and ``G`` (``None`` without constraints) of the result, and what else the algorithm reports."""

    def run(
        self,
        problem: ProblemProtocol,
        termination: tuple[str, Any] = ("max_evaluations", 25000),
        seed: int = 0,
        eval_strategy: EvaluationBackend | None = None,
        live_viz: LiveVisualization | None = None,
    ) -> dict[str, Any]:
        """Run until the budget, a hypervolume target or a stop request of the live callback ends it."""
        self.initialize(problem, termination, seed, eval_strategy, live_viz)
        stop = False
        while not stop and not self.should_terminate():
            stop = self._step(problem)
        return self.result()

    def _step(self, problem: ProblemProtocol) -> bool:
        """Advance a run; return whether it must stop."""
        return self.tell(self._strategy.evaluate(self.ask(), problem))

    def initialize(
        self,
        problem: ProblemProtocol,
        termination: tuple[str, Any] = ("max_evaluations", 25000),
        seed: int = 0,
        eval_strategy: EvaluationBackend | None = None,
        live_viz: LiveVisualization | None = None,
    ) -> None:
        """Evaluate the initial solutions, for a run or for an ask/tell loop."""
        self._check_problem(problem)
        budget, hv_config = self._parse_termination(termination)
        self._live_cb = get_live_viz(live_viz)
        self._strategy = get_eval_strategy(eval_strategy)
        st = self._first_state(problem, np.random.default_rng(seed), budget)
        st.hv_tracker = setup_hv_tracker(hv_config, self.kernel)
        st.hv_reached = hv_target_reached(st)
        self._st = st
        self._live_cb.on_start(
            RunContext(problem=problem, algorithm=self, config=self.cfg, algorithm_name=self.name, engine_name=str(self.kernel.name))
        )
        # Generation 0 is the evaluated initial solutions, as in every algorithm.
        send_live_generation(self._live_cb, 0, st)
        st.stop_requested = live_should_stop(self._live_cb)

    def ask(self) -> NDArray[Any]:
        """The next solutions to evaluate, one per row, never more than the budget allows."""
        st = self._require_state()
        if st.pending_offspring is not None:
            raise RuntimeError("Previous offspring not yet consumed by tell().")
        remaining = remaining_evaluations(st.n_eval, st.max_evals, self.label)
        st.pending_offspring = self._propose(st)[:remaining]
        return np.array(st.pending_offspring, copy=True)

    def tell(self, eval_result: Any, problem: ProblemProtocol | None = None) -> bool:
        """Take the evaluation of the last :meth:`ask`: ``F``, or an object or mapping with ``F`` and ``G``.

        Returns whether the run must stop: a hypervolume target is reached or the live callback asks for it.
        """
        st = self._require_state()
        X = st.pending_offspring
        if X is None:
            raise RuntimeError("No pending offspring. Call ask() first.")
        F, G = extract_evaluation_arrays(
            eval_result, st.constraint_mode, st.n_constraints, algorithm=self.label, n_rows=X.shape[0], n_obj=1
        )
        st.pending_offspring = None
        st.n_eval += X.shape[0]
        if self._receive(st, X, F, G):
            return self._end_generation(st)
        st.stop_requested = st.stop_requested or live_should_stop(self._live_cb)
        return st.stop_requested

    def should_terminate(self) -> bool:
        """Whether the budget is spent, the hypervolume target is reached or the live callback has asked to stop."""
        st = self._st
        return st is None or st.n_eval >= st.max_evals or st.hv_reached or st.stop_requested

    def result(self) -> dict[str, Any]:
        """The result so far, as ``run`` returns it."""
        st = self._require_state()
        result = {**self._result_rows(st), "evaluations": st.n_eval, "generation": st.generation, "hv_reached": st.hv_reached}
        self._live_cb.on_end(final_F=result["F"])
        return result

    @property
    def state(self) -> StateT | None:
        """The current state of the run."""
        return self._st

    @property
    def label(self) -> str:
        """The name of the algorithm in the literature."""
        return algorithm_label(self.name)

    def _require_state(self) -> StateT:
        if self._st is None:
            raise RuntimeError("Algorithm not initialized. Call initialize() first.")
        return self._st

    def _end_generation(self, st: StateT) -> bool:
        st.generation += 1
        st.hv_reached = st.hv_reached or hv_target_reached(st)
        st.stop_requested = notify_generation(self._live_cb, st.generation, st) or st.stop_requested
        return st.stop_requested or st.hv_reached

    def _initial_rows(
        self, problem: ProblemProtocol, rng: np.random.Generator, size: int, budget: int, constraint_mode: str = "feasibility"
    ) -> InitialRows:
        """Create and evaluate ``size`` initial solutions with the configured initializer."""
        encoding = normalize_encoding(getattr(problem, "encoding", "real"))
        n_constraints = int(getattr(problem, "n_constraints", 0) or 0)
        xl, xu = resolve_bounds(problem, encoding)

        def evaluate(X: NDArray[Any]) -> tuple[FloatArray, FloatArray | None]:
            result = self._strategy.evaluate(X, problem)
            return extract_evaluation_arrays(result, constraint_mode, n_constraints, algorithm=self.label, n_rows=X.shape[0], n_obj=1)

        X, F, G, used = initialize_evaluated_population(
            size,
            int(problem.n_var),
            xl,
            xu,
            encoding,
            rng,
            problem,
            self.cfg.get("initializer"),
            evaluate=evaluate,
            max_evaluations=budget,
            algorithm=self.label,
        )
        return InitialRows(X, F, G, compute_violation(G, n=size), used, xl, xu)

    def _check_problem(self, problem: ProblemProtocol) -> None:
        if int(problem.n_obj) != 1:
            raise ConfigurationError(f"{self.label} takes problems with one objective; this one has {problem.n_obj}.")
        check_encoding(self.name, getattr(problem, "encoding", "real"), getattr(problem, "mixed_spec", None))

    def _parse_termination(self, termination: tuple[str, Any]) -> tuple[int, dict[str, Any] | None]:
        size = self._generation_size()
        kind, value = termination
        if size is None and (kind == "n_gen" or (kind == "any" and isinstance(value, Mapping) and "n_gen" in value)):
            raise ConfigurationError(
                f"{self.label} has no population, and its iterations take different numbers of evaluations, so n_gen gives no budget.",
                suggestion="Use max_evaluations or max_time.",
            )
        return parse_termination(termination, self.label, pop_size=size)


__all__ = ["InitialRows", "SingleObjectiveAlgorithm", "SingleObjectiveState", "best_row", "better"]
