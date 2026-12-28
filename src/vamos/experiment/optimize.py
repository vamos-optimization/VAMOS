"""The result that a run gives to ``optimize``, studies and replay."""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, Any

from vamos.engine.algorithm.config.types import AlgorithmConfigProtocol
from vamos.experiment.algorithm_run import RunRequest, prepare_run
from vamos.foundation.interruption import raise_if_interrupted

if TYPE_CHECKING:
    from .optimization_result import OptimizationResult


def _run_config(
    request: RunRequest,
    *,
    engine: str | None = None,
    built_in_only: bool = False,
    keep_interrupted: bool = False,
) -> OptimizationResult:
    """Run ``request`` (:func:`~vamos.experiment.algorithm_run.prepare_run`) and wrap what it returned.

    Parameters
    ----------
    request : RunRequest
        The problem, the algorithm and the settings of the run.
    engine : str | None, optional
        Kernel backend that replaces the one of ``request``.
    built_in_only : bool, optional
        Look the algorithm up among the built-in ones only, never among plugins.
    keep_interrupted : bool, optional
        Return the result of a run that Ctrl+C cut short instead of raising; the caller then passes it to ``_finished``.

    Returns
    -------
    OptimizationResult
        Pareto-result container with selection helpers and metadata.
    """
    prepared = prepare_run(request, engine=engine, built_in_only=built_in_only)
    outcome = prepared.execute()
    from .optimization_result import OptimizationResult

    meta: dict[str, Any] = {
        "algorithm": prepared.algorithm_name,
        "engine": prepared.engine,
        "kernel_backend": prepared.kernel.name,
        "seed": request.seed,
        "termination": request.termination,
    }
    stop = outcome.stop
    if stop is not None and stop.time_limit is not None:
        meta["time_limit_reached"] = stop.time_limit.reached
    if stop is not None and prepared.plan.criteria is not None:
        meta["stopped_by"] = stop.stopped_by(bool(outcome.payload.get("hv_reached")))
    # A criterion of the run that was met in the generation where the callback asked too is what stopped it.
    if outcome.callback_stopped and meta.get("stopped_by", "callback") == "callback":
        meta["early_stop"] = "callback"
    optimum = getattr(request.problem, "known_optimum", None)
    if optimum is not None:
        meta["known_optimum"] = dataclasses.asdict(optimum)
    result = OptimizationResult(outcome.payload, meta=meta)
    return result if keep_interrupted else _finished(result)


def _finished(result: OptimizationResult) -> OptimizationResult:
    """``result``, unless Ctrl+C cut its run short: then the ``KeyboardInterrupt`` that carries it."""
    raise_if_interrupted(result.data, result)
    return result


def _build_algorithm_config(
    algorithm: str,
    *,
    pop_size: int | None,
    n_var: int | None,
    n_obj: int | None,
    encoding: str | None,
) -> AlgorithmConfigProtocol:
    from vamos.engine.algorithm.config.defaults import build_algorithm_config

    return build_algorithm_config(algorithm, pop_size=pop_size, n_var=n_var, n_obj=n_obj, encoding=encoding)


__all__: list[str] = []
