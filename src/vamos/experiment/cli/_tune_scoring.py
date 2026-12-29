from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, fields, replace
from typing import Any, cast

import numpy as np
from numpy.typing import NDArray

from vamos.engine.algorithm.config.types import AlgorithmConfigProtocol
from vamos.engine.algorithm.variants import canonical_algorithm_name
from vamos.engine.tuning.racing.eval_types import EvalFn, EvalResult
from vamos.engine.tuning.racing.tuning_task import EvalContext
from vamos.foundation.quality_indicators.hypervolume import hypervolume
from vamos.foundation.quality_indicators.pareto import pareto_filter

_CONSTRAINED_TUNING_UNSUPPORTED: tuple[str, ...] = ()


@dataclass
class EvaluationLedger:
    """How many CLI tuning evaluations ran and failed, and the cause of the first failure."""

    evaluations: int = 0
    failures: int = 0
    first_failure: str = ""

    def counts(self) -> tuple[int, int]:
        return self.evaluations, self.failures


class CountingEvaluator:
    """Call ``inner`` and record in ``ledger`` whether its score is a failure (non-finite)."""

    def __init__(self, inner: EvalFn, ledger: EvaluationLedger) -> None:
        self.inner = inner
        self.ledger = ledger

    def __call__(self, config: dict[str, Any], ctx: EvalContext) -> EvalResult:
        result = self.inner(config, ctx)
        score = result[0] if isinstance(result, tuple) else result
        self.ledger.evaluations += 1
        self.ledger.failures += int(not math.isfinite(float(score)))
        return result


def evaluation_ledger(eval_fn: object) -> EvaluationLedger | None:
    """The ledger of a CLI evaluator, or ``None`` for another evaluation function."""
    ledger = getattr(eval_fn, "ledger", None)
    return ledger if isinstance(ledger, EvaluationLedger) else None


class _UnsupportedConstrainedTuningError(RuntimeError):
    """Raised when maintained CLI tuning cannot score constraints safely."""


def _ensure_constrained_tuning_supported(algorithm_name: str, n_constraints: int) -> None:
    """Reject constrained CLI tuning for engines without population-aligned G."""
    algo_name = canonical_algorithm_name(algorithm_name)
    if n_constraints > 0 and algo_name in _CONSTRAINED_TUNING_UNSUPPORTED:
        raise _UnsupportedConstrainedTuningError(
            f"Maintained CLI tuning does not yet support constrained {algo_name} runs because the engine does not expose "
            "population-aligned constraint values without changing its stable constraint-mode semantics. "
            "Use an explicit controlled study for this algorithm/problem combination."
        )


def _force_population_result_mode(config: AlgorithmConfigProtocol) -> AlgorithmConfigProtocol:
    """Prefer population result mode for tuning-compatible built-in configs."""
    config_obj: Any = config
    try:
        field_names = {field.name for field in fields(config_obj)}
    except TypeError as exc:
        raise RuntimeError("CLI tuning requires dataclass algorithm configs with result_mode support.") from exc
    if "result_mode" not in field_names:
        raise RuntimeError("CLI tuning algorithm config does not expose result_mode; population-aligned scoring is unavailable.")
    updated: Any = replace(config_obj, result_mode="population")
    return cast(AlgorithmConfigProtocol, updated)


def _population_front_for_scoring(result: Any) -> NDArray[np.float64]:
    payload = getattr(result, "data", None)
    if not isinstance(payload, dict):
        raise RuntimeError("Tuning evaluator requires OptimizationResult.data with a final population payload.")
    population = payload.get("population")
    if payload.get("_tuning_score_source") == "result":
        # SMPSO is scored on its leaders archive, the result of its non_dominated mode, not its swarm.
        population = {"F": payload.get("F"), "G": payload.get("G")}
    if not isinstance(population, Mapping):
        raise RuntimeError("Tuning evaluator requires result.data['population'] for source-consistent scoring.")
    raw_f = population.get("F")
    if raw_f is None:
        raise RuntimeError("Tuning evaluator final population does not contain objective values 'F'.")

    F = np.asarray(raw_f, dtype=float)
    if F.ndim != 2:
        raise RuntimeError(f"Tuning evaluator expected population F to be 2-D, got shape {F.shape}.")

    raw_g = population.get("G")
    constraint_source = "population"
    if raw_g is None:
        try:
            n_constraints = int(payload.get("_tuning_n_constraints", 0))
        except (TypeError, ValueError) as exc:
            raise RuntimeError("Tuning evaluator received invalid constraint-count metadata.") from exc

        if n_constraints > 0:
            raw_top_f = payload.get("F")
            if raw_top_f is None:
                raise RuntimeError("Constrained tuning requires population-aligned constraint values G.")
            top_f = np.asarray(raw_top_f, dtype=float)
            if top_f.shape != F.shape or not np.array_equal(top_f, F, equal_nan=True):
                raise RuntimeError("Constrained tuning requires top-level F to align with population F when population G is unavailable.")
            raw_g = payload.get("G")
            constraint_source = "top-level"
            if raw_g is None:
                raise RuntimeError("Constrained tuning result does not contain population-aligned constraint values G.")

    if raw_g is not None:
        G = np.asarray(raw_g, dtype=float)
        if G.ndim == 1:
            G = G[:, None]
        if G.ndim != 2 or G.shape[0] != F.shape[0]:
            raise RuntimeError(f"Tuning evaluator {constraint_source} G must align row-wise with population F.")
        F = F[np.all(G <= 0.0, axis=1)]

    if len(F) == 0:
        return np.empty((0, F.shape[1]), dtype=float)
    front = pareto_filter(F, return_indices=False)
    if front is None:
        return np.empty((0, F.shape[1]), dtype=float)
    return np.asarray(front, dtype=float)


def _score_population_result(
    result: Any,
    ref_point: list[float],
    runtime_penalty: float,
    failure_score: float,
) -> float:
    """Score one tuning result while distinguishing valid empty fronts from failures."""
    payload = getattr(result, "data", None)
    failed = isinstance(payload, dict) and bool(payload.get("_tuning_failed", False))
    if failed:
        base_hv = float(failure_score)
    else:
        F = _population_front_for_scoring(result)
        ref = np.asarray(ref_point, dtype=float)
        contributing = F[np.all(F <= ref, axis=1)]
        base_hv = float(hypervolume(contributing, ref)) if len(contributing) > 0 else 0.0
    return base_hv - _runtime_cost(payload, runtime_penalty)


def _score_best_objective(result: Any, runtime_penalty: float, failure_score: float) -> float:
    """The score of a run with one objective: its best feasible objective, with the sign changed so that more is better.

    Development after 1.6.0. VAMOS 1.6.0 scored the hypervolume here too: 0 for every run whose best objective was
    above the reference point. A run without a feasible solution scores ``failure_score``.
    """
    payload = getattr(result, "data", None)
    if not isinstance(payload, dict) or payload.get("F") is None:
        raise RuntimeError("Tuning evaluator requires the objective values 'F' of the result.")
    best = np.asarray(payload["F"], dtype=float).reshape(-1)
    feasible = np.isfinite(best)
    if payload.get("G") is not None:
        G = np.asarray(payload["G"], dtype=float).reshape(best.size, -1)
        feasible &= np.all(G <= 0.0, axis=1)
    elif int(payload.get("_tuning_n_constraints", 0)) > 0:
        raise RuntimeError("Constrained tuning requires the constraint values G of the result.")
    if not feasible.any():
        return float(failure_score)
    return 0.0 - float(best[feasible].min()) - _runtime_cost(payload, runtime_penalty)


def _runtime_cost(payload: object, runtime_penalty: float) -> float:
    """What ``--runtime-penalty`` takes from the score of a run."""
    elapsed_s = 0.0
    if isinstance(payload, dict):
        elapsed_raw = payload.get("_elapsed_s", 0.0)
        try:
            elapsed_s = float(elapsed_raw)
        except Exception:
            elapsed_s = 0.0
    return float(runtime_penalty) * float(np.log1p(max(0.0, elapsed_s)))
