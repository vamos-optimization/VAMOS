from __future__ import annotations

import logging
from argparse import Namespace
from collections.abc import Callable, Iterable, Mapping
from typing import Any

import numpy as np

from vamos.engine.algorithm.catalog import ENABLED_ALGORITHMS, runs_on
from vamos.engine.algorithm.config.types import AlgorithmConfigProtocol
from vamos.engine.algorithm.registry import get_algorithms_registry
from vamos.engine.archive import ExternalArchiveConfig
from vamos.engine.config.spec import ExperimentSpec
from vamos.engine.hooks import (
    HookManager,
    HookManagerConfig,
    LiveVisualization,
)
from vamos.engine.hooks.config_parse import parse_stopping_archive
from vamos.experiment._execution_support import (
    CompositeObserver,
    LiveVizAdapter,
    VariationConfigs,
)
from vamos.experiment._optimize_inputs import with_run_inputs
from vamos.experiment.algorithm_run import RunRequest, prepare_run
from vamos.experiment.experiment_config import ExperimentConfig
from vamos.experiment.final_hypervolume import attach_hypervolume, log_method, result_front
from vamos.experiment.observers.console import ConsoleObserver
from vamos.experiment.observers.storage import StorageObserver
from vamos.experiment.run_configuration import run_configuration
from vamos.experiment.runner_abstractions import EvaluatorSpec, resolve_evaluator, resolve_termination
from vamos.experiment.runner_utils import run_output_dir
from vamos.experiment.runtime.catalog import (
    EXPERIMENT_BACKENDS,
    EXPERIMENT_TYPES,
    resolve_engine,
)
from vamos.foundation.encoding import normalize_encoding
from vamos.foundation.exceptions import ConfigurationError, OptimizationError
from vamos.foundation.interruption import interruption
from vamos.foundation.observer import Observer, RunContext
from vamos.foundation.problem.registry import ProblemSelection
from vamos.foundation.problem.validation import validate_problem
from vamos.foundation.quality_indicators.reference_points import compute_hv_reference


def _logger() -> logging.Logger:
    return logging.getLogger(__name__)


Metrics = dict[str, Any]


def build_hook_manager(config_spec: ExperimentSpec | None, problem_key: str, *, seed: int = 0) -> HookManager | None:
    """Build the stopping and archive hooks that a config file enables for one problem.

    Parameters
    ----------
    config_spec : ExperimentSpec or None
        The loaded config file, or None when the run has none.
    problem_key : str
        Registry key of the problem, which selects its ``problems.<key>`` overrides.
    seed : int
        The run seed, from which the hook archive's ``ref_dirs`` pruning and the convergence
        monitor's bootstrap derive their streams when the config gives no ``rng_seed``.

    Returns
    -------
    HookManager or None
        The hooks, or None when the config enables neither.

    Raises
    ------
    ConfigurationError
        When a ``stopping.hv_convergence`` or ``archive.external`` block cannot be built. The run
        never continues without hooks that the config asked for.
    """
    if config_spec is None:
        return None
    # Parsing builds the archive configuration; the stopping values are checked when the monitor is built.
    try:
        hook_cfg = parse_stopping_archive(config_spec, problem_key=problem_key)
    except (TypeError, ValueError) as exc:
        raise _hook_error("archive.external", problem_key, exc) from exc
    if not (hook_cfg["stopping_enabled"] or hook_cfg["archive_enabled"]):
        return None
    try:
        return HookManager(
            cfg=HookManagerConfig(
                stopping_enabled=hook_cfg["stopping_enabled"],
                stop_cfg=hook_cfg["stop_cfg"],
                archive_enabled=hook_cfg["archive_enabled"],
                archive_cfg=hook_cfg["archive_cfg"],
                hv_ref_point=hook_cfg["hv_ref_point"],
                run_seed=seed,
            ),
        )
    except (TypeError, ValueError) as exc:
        raise _hook_error("stopping.hv_convergence", problem_key, exc) from exc


def _hook_error(block: str, problem_key: str, exc: Exception) -> ConfigurationError:
    return ConfigurationError(
        f"{block} block of problem '{problem_key}': {exc}",
        suggestion=f"Fix {block} in the config file (at the top level, in defaults or under problems.{problem_key}).",
    )


def _evaluator_creates_backend(evaluator: Any | None) -> bool:
    """Whether resolving *evaluator* builds a new backend, which the run then owns and closes."""
    if evaluator is None or isinstance(evaluator, str):
        return True
    if isinstance(evaluator, EvaluatorSpec):
        return evaluator.backend is None or isinstance(evaluator.backend, str)
    return False


def run_single(
    engine_name: str,
    algorithm_name: str,
    selection: ProblemSelection,
    config: ExperimentConfig,
    *,
    algorithm_config: AlgorithmConfigProtocol | None = None,
    external_archive: ExternalArchiveConfig | None = None,
    selection_pressure: int = 2,
    variations: VariationConfigs | None = None,
    hv_stop_config: dict[str, Any] | None = None,
    evaluator: Any | None = None,
    termination: tuple[str, Any] | None = None,
    config_spec: ExperimentSpec | None = None,
    track_genealogy: bool = False,
    live_viz: LiveVisualization | None = None,
    cli_request: Mapping[str, Any] | None = None,
) -> Metrics:
    """Run one algorithm on one problem as the command line does: with its messages, its hooks and its saved artifact.

    ``algorithm_config`` replaces the configuration that the sizes of ``config``, ``variations`` and the other
    options make (:func:`~vamos.experiment.run_configuration.run_configuration`).
    """
    problem = selection.instantiate()
    validate_problem(problem)
    if algorithm_config is None:
        algorithm_config = run_configuration(
            algorithm_name,
            problem,
            config,
            block=None if variations is None else variations.block(algorithm_name),
            external_archive=external_archive,
            selection_pressure=selection_pressure,
            track_genealogy=track_genealogy,
        )
    else:
        algorithm_config = with_run_inputs(algorithm_config, config.seed, problem.n_obj)
    termination_spec = resolve_termination(termination, config, hv_stop_config=hv_stop_config, algorithm_name=algorithm_name)
    output_dir = run_output_dir(selection, algorithm_name, engine_name, config.seed, config)

    observers: list[Observer] = [
        ConsoleObserver(),
        StorageObserver(output_dir, config_spec=config_spec, cli_request=cli_request, termination=termination_spec),
    ]
    hook_mgr = build_hook_manager(config_spec, selection.spec.key, seed=config.seed)
    if hook_mgr is not None:
        observers.append(hook_mgr)
    if live_viz:
        observers.append(live_viz)
    main_observer = CompositeObserver(observers)

    eval_strategy = resolve_evaluator(evaluator, config)
    try:
        run = prepare_run(
            RunRequest(
                problem=problem,
                algorithm=algorithm_name,
                algorithm_config=algorithm_config,
                termination=termination_spec,
                seed=config.seed,
                engine=engine_name,
                eval_strategy=eval_strategy,
                live_viz=LiveVizAdapter(main_observer),
            )
        )
        main_observer.on_start(
            RunContext(
                problem=problem,
                algorithm=run.algorithm,
                config=config,
                selection=selection,
                algorithm_name=algorithm_name,
                engine_name=engine_name,
            )
        )
        outcome = run.execute()
    finally:
        # Release only what resolution built here (for example the Dask client opened for --dask-address). A backend
        # instance the caller supplies, directly, in an EvaluatorSpec or through its own resolver, stays open.
        if _evaluator_creates_backend(evaluator):
            eval_strategy.close()

    payload = outcome.payload
    total_time_ms = outcome.elapsed_ms
    F = payload.get("F")
    if F is None:
        raise RuntimeError(
            f"Algorithm '{algorithm_name}' (engine='{engine_name}') returned no objective values. The execution payload is missing key 'F'."
        )
    actual_evaluations = int(payload.get("evaluations", config.max_evaluations))

    hv_termination = termination_spec[1] if termination_spec[0] == "hv" and isinstance(termination_spec[1], dict) else None
    termination_reason = "max_evaluations"
    if hook_mgr is not None and hook_mgr.should_stop():
        termination_reason = "hv_convergence"
    elif outcome.callback_stopped:
        termination_reason = "callback"
    if hv_termination is not None and payload.get("hv_reached"):
        termination_reason = "hv_threshold"

    front = result_front(payload)
    spread = np.ptp(front[:, 0]) if front.size else None
    evals_per_sec = actual_evaluations / max(1e-9, total_time_ms / 1000.0)

    metrics = {
        "algorithm": algorithm_name,
        "engine": engine_name,
        "time_ms": total_time_ms,
        "evaluations": actual_evaluations,
        "evals_per_sec": evals_per_sec,
        "spread": spread,
        "F": F,
        "X": payload.get("X"),
        "front": front,
        "termination": termination_reason,
        "eval_strategy": getattr(config, "eval_strategy", "serial"),
        "n_workers": getattr(config, "n_workers", None),
        "config": algorithm_config,
        "_kernel_backend": run.kernel,
        "backend_device": run.kernel.device(),
        "backend_capabilities": sorted(set(run.kernel.capabilities())),
        "output_dir": output_dir,
        "payload": payload,  # StorageObserver saves its archives and the other arrays.
    }

    if hook_mgr is not None:
        metrics["hook_metadata"] = hook_mgr.metadata_payload()

    if hv_termination:
        metrics["hv_threshold_fraction"] = hv_termination.get("threshold_fraction")
        metrics["hv_reference_point"] = hv_termination.get("reference_point")
        metrics["hv_reference_front"] = hv_termination.get("reference_front_path")

    main_observer.on_end(F, metrics)

    if payload.get("interrupted") is True:
        # The partial result is saved and marked; nothing after this run may take it for a finished one.
        raise interruption(
            f"Ctrl+C stopped {algorithm_name} after {actual_evaluations} of {config.max_evaluations} evaluations. "
            f"What it had found is saved in {output_dir}, marked as interrupted.",
            metrics,
        )
    return metrics


def _print_summary(results: Iterable[Metrics], hv_ref_point: np.ndarray[Any, Any], *, hv_label: str = "HV") -> None:
    _logger().info("Experiment summary")
    _logger().info("%s", "-" * 80)
    header = f"{'Algo':<12} {'Backend':<10} {'Time (ms)':>12} {'Eval/s':>12} {hv_label:>12} {'Spread f1':>12}"
    _logger().info("%s", header)
    _logger().info("%s", "-" * len(header))
    for res in results:
        spread = res["spread"]
        spread_txt = f"{spread:.6f}" if spread is not None else "-"
        hv_txt = f"{res['hv']:.6f}" if res.get("hv") is not None else "-"
        _logger().info(
            "%s",
            f"{res['algorithm']:<12} {res['engine']:<10} {res['time_ms']:>12.2f} "
            f"{res['evals_per_sec']:>12.1f} {hv_txt:>12} {spread_txt:>12}",
        )
    ref_txt = np.array2string(hv_ref_point, precision=3, suppress_small=True)
    _logger().info("Hypervolume reference point: %s", ref_txt)


_FAILURE_TEXT_LIMIT = 500


def _record_failure(failures: list[str], problem_key: str, algorithm_name: str, engine_name: str, exc: Exception) -> None:
    # Keep every line of the message (pybind11 errors put the offending call last), on one bounded line.
    text = " ".join(line.strip() for line in str(getattr(exc, "message", None) or exc).splitlines() if line.strip())
    if len(text) > _FAILURE_TEXT_LIMIT:
        text = text[: _FAILURE_TEXT_LIMIT - 3] + "..."
    reason = f"{type(exc).__name__}: {text}" if text else type(exc).__name__
    _logger().error("Run failed: %s with %s (%s): %s", problem_key, algorithm_name, engine_name, reason)
    _logger().debug("Traceback of the failed run", exc_info=exc)
    failures.append(f"{problem_key} with {algorithm_name} ({engine_name}): {reason}")


def raise_run_failures(failures: list[str]) -> None:
    """Log the failed runs of a series and raise one error that names them.

    Parameters
    ----------
    failures : list[str]
        One description per failed run, as recorded by ``execute_problem_suite``.

    Raises
    ------
    OptimizationError
        Always, so the CLI exits with a nonzero status after the remaining runs finished.
    """
    _logger().error("%d run(s) failed:", len(failures))
    for failure in failures:
        _logger().error("  %s", failure)
    raise OptimizationError(
        f"{len(failures)} run(s) failed: " + "; ".join(failures),
        suggestion="Run a failed algorithm on its own with --traceback to see the full error.",
        details={"failures": list(failures)},
    )


def selected_algorithms(algorithm: str, problem_selection: ProblemSelection) -> list[str]:
    """The algorithms one problem runs with: for ``"both"``, the built-in ones meant for its objectives and encoding."""
    if algorithm != "both":
        return [algorithm]
    encoding = normalize_encoding(problem_selection.spec.encoding)
    return [name for name in ENABLED_ALGORITHMS if runs_on(name, n_obj=problem_selection.n_obj, encoding=encoding)]


def planned_engines_and_algorithms(args: Namespace, problem_selection: ProblemSelection) -> tuple[tuple[str | None, ...], list[str]]:
    """The engines and the algorithms that one problem runs with."""
    engines: tuple[str | None, ...] = EXPERIMENT_BACKENDS if args.experiment in EXPERIMENT_TYPES else (getattr(args, "engine", None),)
    return engines, selected_algorithms(args.algorithm, problem_selection)


def execute_problem_suite(
    args: Namespace,
    problem_selection: ProblemSelection,
    config: ExperimentConfig,
    *,
    run_single_fn: Callable[..., Metrics],
    hv_stop_config: dict[str, Any] | None = None,
    variations: VariationConfigs | None = None,
    config_spec: ExperimentSpec | None = None,
    live_viz_factory: Callable[..., LiveVisualization | None] | None = None,
    plotter: Callable[..., Any] | None = None,
    failures: list[str] | None = None,
) -> None:
    """Run every selected algorithm (and engine) on one problem and report them together.

    When more than one run is planned, or ``failures`` is given, a run that raises is
    logged and recorded, and the remaining runs continue. Recorded failures are appended
    to ``failures`` when the caller passes a list (it reports them after its own series);
    otherwise ``raise_run_failures`` raises them once the summary of the other runs is printed.
    """
    engines, algorithms = planned_engines_and_algorithms(args, problem_selection)
    registered_algorithms = set(get_algorithms_registry().keys())
    runnable_algorithms = [a for a in algorithms if a in registered_algorithms]

    _track_genealogy: bool = getattr(args, "track_genealogy", False)
    run_failures: list[str] = failures if failures is not None else []
    keep_going = failures is not None or len(engines) * len(runnable_algorithms) > 1
    problem_key = problem_selection.spec.key
    _variations = variations or VariationConfigs.from_namespace(args)
    # The strategy and worker count come from the (per-problem) config; the Dask scheduler address only from the CLI.
    evaluator = EvaluatorSpec(dask_address=getattr(args, "dask_address", None))

    results: list[Metrics] = []
    for engine in engines:
        for algorithm_name in runnable_algorithms:
            live_viz = None
            engine_name = resolve_engine(engine, algorithm=algorithm_name)
            if live_viz_factory is not None:
                live_viz = live_viz_factory(
                    problem_selection,
                    algorithm_name,
                    engine_name,
                    config,
                )
            try:
                metrics = run_single_fn(
                    engine_name,
                    algorithm_name,
                    problem_selection,
                    config,
                    external_archive=args.external_archive,
                    selection_pressure=args.selection_pressure,
                    variations=_variations,
                    hv_stop_config=hv_stop_config if algorithm_name == "nsgaii" else None,
                    evaluator=evaluator,
                    config_spec=config_spec,
                    track_genealogy=_track_genealogy,
                    live_viz=live_viz,
                    cli_request=getattr(args, "cli_request", None),
                )
            except Exception as exc:
                # Backends experiment should be resilient to missing optional deps.
                if isinstance(exc, ImportError) and args.experiment in EXPERIMENT_TYPES and f"Kernel '{engine_name}' requires" in str(exc):
                    _logger().warning("Skipping engine '%s': %s", engine_name, exc)
                    continue
                if not keep_going:
                    raise
                _record_failure(run_failures, problem_key, algorithm_name, engine_name, exc)
                continue
            results.append(metrics)

    if not results:
        if run_failures and failures is None:
            raise_run_failures(run_failures)
        if not run_failures:
            _logger().info("No runs were executed. Check algorithm selection or install missing dependencies.")
        return

    fronts = [res["front"] for res in results if res.get("front") is not None]
    hv_ref_point = compute_hv_reference(fronts)
    hv_method = attach_hypervolume(results, hv_ref_point)
    if len(results) > 1:
        _print_summary(results, hv_ref_point, hv_label="HV approx" if hv_method == "approximate" else "HV")
    elif results[0]["hv"] is not None:
        ref_txt = np.array2string(hv_ref_point, precision=3, suppress_small=True)
        label = "Hypervolume, approximate" if hv_method == "approximate" else "Hypervolume"
        _logger().info("%s (reference %s): %.6f", label, ref_txt, results[0]["hv"])
    log_method(hv_method, results)

    if plotter is not None:
        plotter(results, problem_selection, output_root=config.output_root, title=config.title)
    if run_failures and failures is None:
        raise_run_failures(run_failures)
