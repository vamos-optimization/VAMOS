"""One run of one algorithm: the only path of the command line, ``optimize``, studies and replay.

:func:`prepare_run` checks a :class:`RunRequest` and builds its algorithm, and :meth:`PreparedRun.execute` runs it. The
callers differ in what comes before, the configuration, and after, what they do with the :class:`RunOutcome`.
"""

from __future__ import annotations

import inspect
import numbers
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, cast

from vamos.engine.algorithm.catalog import INTERNAL_POPULATION_STARTS, WEIGHT_VECTOR_POPULATIONS, initial_evaluations
from vamos.engine.algorithm.config.types import AlgorithmConfigProtocol
from vamos.engine.algorithm.registry import (
    get_algorithms_registry,
    get_builtin_algorithm_names,
    resolve_algorithm,
    resolve_builtin_algorithm,
)
from vamos.experiment.stopping import StopConditions, StopPlan, plan_stop
from vamos.experiment.time_limit import StopRecorder
from vamos.experiment.types import CheckpointPayload, LiveVisualization, TerminationSpec
from vamos.foundation.eval import EvaluationBackend
from vamos.foundation.eval.backends import resolve_eval_strategy
from vamos.foundation.eval.incumbent import IncumbentTracker, TrackingEvalBackend
from vamos.foundation.exceptions import ConfigurationError, InvalidAlgorithmError
from vamos.foundation.kernel.backend import KernelBackend
from vamos.foundation.kernel.registry import resolve_kernel
from vamos.foundation.problem.types import ProblemProtocol


@dataclass
class RunRequest:
    """What to run: a problem and an algorithm with its complete configuration."""

    problem: ProblemProtocol
    algorithm: str
    algorithm_config: AlgorithmConfigProtocol
    termination: TerminationSpec
    seed: int
    engine: str = "numpy"
    eval_strategy: EvaluationBackend | str | None = None  # name or backend instance
    live_viz: LiveVisualization | None = None
    checkpoint: CheckpointPayload | None = None
    trace: bool = False  # keep the improvements of the best solution in the result


@dataclass(frozen=True)
class RunOutcome:
    """What the algorithm returned, how long it ran and what ended it."""

    payload: dict[str, Any]
    elapsed_ms: float
    #: Whether the ``should_stop`` of the caller's callback ended the run.
    callback_stopped: bool
    #: The target, stagnation and time limits of the run, ``None`` when it has none.
    stop: StopConditions | None


@dataclass(frozen=True)
class PreparedRun:
    """A checked :class:`RunRequest` with its algorithm built."""

    request: RunRequest
    algorithm_name: str
    engine: str
    kernel: KernelBackend
    algorithm: Any
    plan: StopPlan
    tracker: IncumbentTracker | None
    #: The evaluation backend of the configuration, for a request that names none.
    default_backend: str

    def execute(self) -> RunOutcome:
        """Run the algorithm. A single-objective run gets the record of its best solution."""
        request, plan, tracker = self.request, self.plan, self.tracker
        # A backend built here from a name (such as a multiprocessing pool) belongs to this run and is closed with it;
        # a backend instance the caller passes stays open for the caller to reuse and close.
        chosen = self.default_backend if request.eval_strategy is None else request.eval_strategy
        backend = resolve_eval_strategy(chosen) if isinstance(chosen, str) else chosen
        live_viz = request.live_viz
        recorder = StopRecorder(live_viz) if live_viz is not None and callable(getattr(live_viz, "should_stop", None)) else None
        if recorder is not None:
            live_viz = recorder
        stop = StopConditions(plan, tracker, live_viz) if plan.criteria is not None or plan.seconds is not None else None
        run = cast(Callable[..., dict[str, Any]], self.algorithm.run)
        started = time.perf_counter()
        try:
            payload = run(
                problem=request.problem,
                termination=plan.termination,
                seed=request.seed,
                eval_strategy=backend if tracker is None else TrackingEvalBackend(backend, tracker),
                live_viz=live_viz if stop is None else stop,
                **({} if request.checkpoint is None else {"checkpoint": request.checkpoint}),
            )
            elapsed_ms = (time.perf_counter() - started) * 1000.0
        finally:
            if isinstance(chosen, str):
                backend.close()
        if tracker is not None:
            from .optimization_result.search import add_search_record

            payload = add_search_record(payload, tracker, trace=request.trace)
        return RunOutcome(payload, elapsed_ms, callback_stopped=recorder is not None and recorder.stopped, stop=stop)


def prepare_run(request: RunRequest, *, engine: str | None = None, built_in_only: bool = False) -> PreparedRun:
    """Check ``request`` and build its algorithm.

    Parameters
    ----------
    request : RunRequest
        The problem, the algorithm and the settings of the run.
    engine : str | None, optional
        Kernel backend that replaces the one of ``request``.
    built_in_only : bool, optional
        Look the algorithm up among the built-in ones only, never among plugins.
    """
    # A time limit runs as an evaluation budget, its cap or none, that a callback cuts short.
    plan = plan_stop(request.termination)
    tracker = _incumbent_tracker(request, follows_incumbent=plan.follows_incumbent)

    configuration = dict(request.algorithm_config.to_dict())
    for key in ("pop_size", "offspring_size", "batch_size", "neighbor_size", "replace_limit", "n_partitions"):
        if configuration.get(key) is not None:
            configuration[key] = _parse_positive_int(configuration[key], label=f"algorithm_config.{key}")
    _check_budget_covers_population(configuration, plan.termination, request.algorithm or "", getattr(request.problem, "n_obj", None))
    if "engine" in configuration:
        raise ConfigurationError("engine must be configured via optimize(engine=...) rather than algorithm_config.")
    requested = request.algorithm or ""
    name = requested.lower()
    available = list(get_builtin_algorithm_names()) if built_in_only else sorted(get_algorithms_registry().keys())
    if not name:
        raise ConfigurationError(f"algorithm must be specified. Available: {', '.join(available)}.")
    if name not in available:
        raise InvalidAlgorithmError(requested, available=available)

    effective_engine = engine or request.engine
    kernel = resolve_kernel(effective_engine)
    build = resolve_builtin_algorithm(name) if built_in_only else resolve_algorithm(name)
    algorithm = build(configuration, kernel)
    if request.checkpoint is not None and not _takes_checkpoint(algorithm.run):
        raise ConfigurationError(f"Algorithm '{name}' does not support checkpoints.")
    default_backend = str(configuration.get("eval_strategy", "serial"))
    return PreparedRun(request, name, effective_engine, kernel, algorithm, plan, tracker, default_backend)


def _takes_checkpoint(run: Callable[..., object]) -> bool:
    parameters = inspect.signature(run).parameters
    return "checkpoint" in parameters or any(item.kind == inspect.Parameter.VAR_KEYWORD for item in parameters.values())


def _parse_positive_int(value: object, *, label: str) -> int:
    if isinstance(value, bool):
        raise ConfigurationError(f"{label} must be an integer.")
    if isinstance(value, numbers.Integral):
        parsed = int(value)
    elif isinstance(value, str):
        try:
            parsed = int(value)
        except ValueError as exc:
            raise ConfigurationError(f"{label} must be an integer.") from exc
    else:
        raise ConfigurationError(f"{label} must be an integer.")
    if parsed <= 0:
        raise ConfigurationError(f"{label} must be a positive integer; got {value!r}.")
    return parsed


def _termination_budget(termination: TerminationSpec) -> int | None:
    term_type, term_value = termination
    if term_type == "max_evaluations":
        return _parse_positive_int(term_value, label="max_evaluations")
    if term_type in {"hv", "any"} and isinstance(term_value, dict) and "max_evaluations" in term_value:
        return _parse_positive_int(term_value["max_evaluations"], label="max_evaluations")
    return None


def _check_budget_covers_population(cfg: dict[str, object], termination: TerminationSpec, algorithm: str, n_obj: int | None = None) -> None:
    pop_raw = cfg.get("pop_size")
    budget = _termination_budget(termination)
    if pop_raw is None or budget is None:
        return
    pop_size = _parse_positive_int(pop_raw, label="algorithm_config.pop_size")
    initial = initial_evaluations(
        algorithm,
        pop_size,
        n_obj=n_obj,
        weight_vectors=cfg.get("weight_vectors"),
        internal_population_size=cfg.get("internal_population_size"),
        occupancy=cfg.get("occupancy"),
    )
    # PESA-II's pop_size is the size of its archive: its initial internal population has a size of its own.
    if budget < initial and algorithm.strip().lower() in INTERNAL_POPULATION_STARTS:
        raise ConfigurationError(
            f"max_evaluations must be >= {initial} because the initial internal population of {algorithm} consumes {initial} "
            f"evaluations, whatever its pop_size, the size of its archive (max_evaluations={budget}, pop_size={pop_size})."
        )
    # C-TAEA's pop_size is a requested number of weight vectors: its initial population may be smaller.
    if budget < pop_size and initial >= pop_size and algorithm.strip().lower() not in INTERNAL_POPULATION_STARTS:
        raise ConfigurationError(
            "max_evaluations must be >= pop_size because the initial population consumes pop_size evaluations "
            f"(max_evaluations={budget}, pop_size={pop_size})."
        )
    if budget < initial and algorithm.strip().lower() in WEIGHT_VECTOR_POPULATIONS:
        raise ConfigurationError(
            f"max_evaluations must be >= {initial} because the initial population of {algorithm} has one individual per "
            f"weight vector, {initial} for pop_size={pop_size} and {n_obj} objectives (max_evaluations={budget})."
        )
    if budget < initial:
        raise ConfigurationError(
            f"max_evaluations must be >= {initial} because the initial populations of {algorithm} consume {initial} evaluations "
            f"(max_evaluations={budget}, pop_size={pop_size})."
        )


def _incumbent_tracker(request: RunRequest, *, follows_incumbent: bool) -> IncumbentTracker | None:
    """The record of the best solution of a single-objective run, continued from its checkpoint; ``None`` with more objectives."""
    n_obj = getattr(request.problem, "n_obj", None)
    if n_obj != 1:
        if follows_incumbent or request.trace:
            what = "trace=True" if request.trace else "The target and stagnation criteria"
            raise ConfigurationError(
                f"{what} needs a problem with one objective, whose best solution is unique; this one has {n_obj}.",
                suggestion="With several objectives, stop at a hypervolume with the hv criterion and follow the run with live_viz.",
            )
        return None
    tracker = IncumbentTracker()
    if request.checkpoint is None:
        return tracker
    record = request.checkpoint.get("incumbent_record")
    if isinstance(record, Mapping):
        tracker.restore(record)
    elif request.trace:
        raise ConfigurationError(
            "The checkpoint does not record how the run improved before it, so trace=True would miss that part.",
            suggestion="Checkpoints of VAMOS 1.6.0 and earlier have no such record; start the run again to trace it.",
        )
    else:
        tracker.resume_from_population(request.checkpoint)
    return tracker


__all__ = ["PreparedRun", "RunOutcome", "RunRequest", "prepare_run"]
