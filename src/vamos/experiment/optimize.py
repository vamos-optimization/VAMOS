from __future__ import annotations

import dataclasses
import logging
import numbers
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

from vamos.engine.algorithm.catalog import (
    ALGORITHM_MAX_OBJECTIVES,
    INTERNAL_POPULATION_STARTS,
    WEIGHT_VECTOR_POPULATIONS,
    initial_evaluations,
)
from vamos.engine.algorithm.config.base import ResultMode
from vamos.engine.algorithm.config.types import AlgorithmConfigProtocol, EngineName
from vamos.engine.algorithm.registry import (
    get_algorithms_registry,
    get_builtin_algorithm_names,
    resolve_algorithm,
    resolve_builtin_algorithm,
)
from vamos.experiment.stopping import StopConditions, plan_stop
from vamos.experiment.time_limit import StopRecorder
from vamos.experiment.types import CheckpointPayload, LiveVisualization, TerminationSpec
from vamos.foundation.eval import EvaluationBackend
from vamos.foundation.eval.backends import resolve_eval_strategy
from vamos.foundation.eval.incumbent import IncumbentTracker, TrackingEvalBackend
from vamos.foundation.exceptions import ConfigurationError, InvalidAlgorithmError
from vamos.foundation.interruption import raise_if_interrupted
from vamos.foundation.kernel.registry import resolve_kernel
from vamos.foundation.problem.types import ProblemProtocol

if TYPE_CHECKING:
    from .optimization_result import OptimizationResult


def _logger() -> logging.Logger:
    return logging.getLogger(__name__)


@dataclass
class _OptimizeConfig:
    """
    Internal configuration container for a single optimization run.
    """

    problem: ProblemProtocol
    algorithm: str
    algorithm_config: AlgorithmConfigProtocol
    termination: TerminationSpec
    seed: int
    engine: EngineName = "numpy"
    eval_strategy: EvaluationBackend | str | None = None  # name or backend instance
    live_viz: LiveVisualization | None = None
    checkpoint: CheckpointPayload | None = None
    trace: bool = False  # keep the improvements of the best solution in the result


def _normalize_cfg(cfg: AlgorithmConfigProtocol) -> dict[str, object]:
    return dict(cfg.to_dict())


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
        raise ConfigurationError(f"{label} must be a positive integer.")
    return parsed


def _validate_positive_int_field(cfg: dict[str, object], key: str) -> None:
    value = cfg.get(key)
    if value is None:
        return
    label = f"algorithm_config.{key}"
    cfg[key] = _parse_positive_int(value, label=label)


def _validate_algorithm_config(cfg: dict[str, object]) -> None:
    for key in ("pop_size", "offspring_size", "batch_size", "neighbor_size", "replace_limit", "n_partitions"):
        _validate_positive_int_field(cfg, key)


def _termination_budget(termination: TerminationSpec) -> int | None:
    term_type, term_value = termination
    if term_type == "max_evaluations":
        return _parse_positive_int(term_value, label="max_evaluations")
    if term_type in {"hv", "any"} and isinstance(term_value, dict) and "max_evaluations" in term_value:
        return _parse_positive_int(term_value["max_evaluations"], label="max_evaluations")
    return None


def _validate_budget_covers_population(
    cfg: dict[str, object], termination: TerminationSpec, algorithm: str, n_obj: int | None = None
) -> None:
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


def _run_config(
    config: _OptimizeConfig,
    *,
    engine: EngineName | None = None,
    built_in_only: bool = False,
    keep_interrupted: bool = False,
) -> OptimizationResult:
    """
    Run a single optimization for the provided problem/config pair.

    Parameters
    ----------
    config : _OptimizeConfig
        Internal config with problem, algorithm, and settings.
    engine : EngineName | None, optional
        Override backend engine. If provided, overrides ``config.engine``.
    keep_interrupted : bool, optional
        Return the result of a run that Ctrl+C cut short instead of raising; the caller then passes it to ``_finished``.

    Returns
    -------
    OptimizationResult
        Pareto-result container with selection helpers and metadata.
    """
    if not isinstance(config, _OptimizeConfig):
        raise ConfigurationError("_run_config() expects an internal optimize config instance.")
    cfg = config
    # A time limit runs as an evaluation budget, its cap or none, that a callback cuts short.
    plan = plan_stop(cfg.termination)
    termination = plan.termination
    tracker = _incumbent_tracker(cfg, follows_incumbent=plan.follows_incumbent)

    cfg_dict = _normalize_cfg(cfg.algorithm_config)
    _validate_algorithm_config(cfg_dict)
    _validate_budget_covers_population(cfg_dict, termination, cfg.algorithm or "", getattr(cfg.problem, "n_obj", None))
    if "engine" in cfg_dict:
        raise ConfigurationError("engine must be configured via optimize(engine=...) rather than algorithm_config.")
    algorithm_raw = cfg.algorithm or ""
    algorithm_name = algorithm_raw.lower()
    available = list(get_builtin_algorithm_names()) if built_in_only else sorted(get_algorithms_registry().keys())
    if not algorithm_name:
        raise ConfigurationError(f"algorithm must be specified. Available: {', '.join(available)}.")
    if algorithm_name not in available:
        raise InvalidAlgorithmError(algorithm_raw, available=available)

    effective_engine = engine or cfg.engine
    kernel = resolve_kernel(effective_engine)

    algo_ctor = resolve_builtin_algorithm(algorithm_name) if built_in_only else resolve_algorithm(algorithm_name)
    algorithm = algo_ctor(cfg_dict, kernel)

    run_fn = cast(Callable[..., dict[str, Any]], algorithm.run)
    run_kwargs: dict[str, Any] = {}
    if cfg.checkpoint is not None:
        import inspect

        sig = inspect.signature(run_fn)
        if not ("checkpoint" in sig.parameters or any(param.kind == inspect.Parameter.VAR_KEYWORD for param in sig.parameters.values())):
            raise ConfigurationError(f"Algorithm '{algorithm_name}' does not support checkpoints.")
        run_kwargs["checkpoint"] = cfg.checkpoint

    # A backend built here from a name (such as a multiprocessing pool) belongs to this run and is closed with it;
    # a backend instance the caller passes stays open for the caller to reuse and close.
    owns_backend = cfg.eval_strategy is None or isinstance(cfg.eval_strategy, str)
    if cfg.eval_strategy is not None:
        backend = resolve_eval_strategy(cfg.eval_strategy) if isinstance(cfg.eval_strategy, str) else cfg.eval_strategy
    else:
        backend_name = str(cfg_dict.get("eval_strategy", "serial"))
        backend = resolve_eval_strategy(backend_name)
    live_viz = cfg.live_viz
    recorder = StopRecorder(live_viz) if live_viz is not None and callable(getattr(live_viz, "should_stop", None)) else None
    if recorder is not None:
        live_viz = recorder
    stop = StopConditions(plan, tracker, live_viz) if plan.criteria is not None or plan.seconds is not None else None
    try:
        result = run_fn(
            problem=cfg.problem,
            termination=termination,
            seed=cfg.seed,
            eval_strategy=backend if tracker is None else TrackingEvalBackend(backend, tracker),
            live_viz=live_viz if stop is None else stop,
            **run_kwargs,
        )
    finally:
        if owns_backend:
            backend.close()
    from .optimization_result import OptimizationResult
    from .optimization_result.search import add_search_record

    meta: dict[str, Any] = {
        "algorithm": algorithm_name,
        "engine": effective_engine,
        "kernel_backend": kernel.name,
        "seed": cfg.seed,
        "termination": cfg.termination,
    }
    if stop is not None and stop.time_limit is not None:
        meta["time_limit_reached"] = stop.time_limit.reached
    if stop is not None and plan.criteria is not None:
        meta["stopped_by"] = stop.stopped_by(bool(result.get("hv_reached")))
    # A criterion of the run that was met in the generation where the callback asked too is what stopped it.
    if recorder is not None and recorder.stopped and meta.get("stopped_by", "callback") == "callback":
        meta["early_stop"] = "callback"
    if tracker is not None:
        result = add_search_record(result, tracker, trace=cfg.trace)
    optimum = getattr(cfg.problem, "known_optimum", None)
    if optimum is not None:
        meta["known_optimum"] = dataclasses.asdict(optimum)
    outcome = OptimizationResult(result, meta=meta)
    return outcome if keep_interrupted else _finished(outcome)


def _finished(result: OptimizationResult) -> OptimizationResult:
    """``result``, unless Ctrl+C cut its run short: then the ``KeyboardInterrupt`` that carries it."""
    raise_if_interrupted(result.data, result)
    return result


def _incumbent_tracker(cfg: _OptimizeConfig, *, follows_incumbent: bool) -> IncumbentTracker | None:
    """The record of the best solution of a single-objective run, continued from its checkpoint; ``None`` with more objectives."""
    n_obj = getattr(cfg.problem, "n_obj", None)
    if n_obj != 1:
        if follows_incumbent or cfg.trace:
            what = "trace=True" if cfg.trace else "The target and stagnation criteria"
            raise ConfigurationError(
                f"{what} needs a problem with one objective, whose best solution is unique; this one has {n_obj}.",
                suggestion="With several objectives, stop at a hypervolume with the hv criterion and follow the run with live_viz.",
            )
        return None
    tracker = IncumbentTracker()
    if cfg.checkpoint is None:
        return tracker
    record = cfg.checkpoint.get("incumbent_record")
    if isinstance(record, Mapping):
        tracker.restore(record)
    elif cfg.trace:
        raise ConfigurationError(
            "The checkpoint does not record how the run improved before it, so trace=True would miss that part.",
            suggestion="Checkpoints of VAMOS 1.6.0 and earlier have no such record; start the run again to trace it.",
        )
    else:
        tracker.resume_from_population(cfg.checkpoint)
    return tracker


def _build_algorithm_config(
    algorithm: str,
    *,
    pop_size: int | None,
    n_var: int | None,
    n_obj: int | None,
    encoding: str | None,
) -> AlgorithmConfigProtocol:
    from vamos.engine.algorithm.config.defaults import build_algorithm_config

    # SMPSO's swarm is not elitist: its result is the leaders archive, as in SMPSOConfig.default(). An algorithm for one
    # objective gives its best solution; its population stays in ``result.data["population"]``.
    key = algorithm.lower()
    result_mode: ResultMode = "non_dominated" if key == "smpso" or ALGORITHM_MAX_OBJECTIVES.get(key) == 1 else "population"
    return build_algorithm_config(algorithm, pop_size=pop_size, n_var=n_var, n_obj=n_obj, encoding=encoding, result_mode=result_mode)


__all__: list[str] = []
