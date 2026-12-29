from __future__ import annotations

import argparse
import json
import logging
import math
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from vamos.engine.tuning import (
    EvalContext,
    Instance,
    ParamSpace,
    TrialResult,
    TuningTask,
    available_model_based_backends,
    filter_active_config,
    save_history_csv,
    save_history_json,
)
from vamos.engine.tuning.racing.bridge_assignments import assignment_adjustments
from vamos.engine.tuning.racing.eval_types import EvalFn
from vamos.engine.tuning.racing.stats import select_configs_by_paired_test
from vamos.foundation.statistics import friedman

from ._tune_utils import parse_csv_strings


def _logger() -> logging.Logger:
    return logging.getLogger(__name__)


def _standing(trial: TrialResult) -> tuple[int, float, float]:
    """The place of ``trial`` in the ranking of its history, higher first.

    The scores of two trials compare only when both ran on the same instances, seeds and budget.
    Backends that stop some trials early record it, so what the search did with a trial counts before
    its score: whether it kept the trial until the end, then how much of the evaluation the trial
    completed, and only then the score.
    """
    details = trial.details
    score = -math.inf if math.isnan(trial.score) else float(trial.score)  # NaN has no place in an order
    if "alive" in details:
        # Racing: the survivors by the score that chose the winner, then the eliminated by how long they lasted.
        if not details["alive"]:
            return 0, float(details.get("num_evals", 0)), score
        shared = details.get("shared_score")
        return (1, 0.0, score) if shared is None else (2, 0.0, float(shared))
    if "irace_elite_rank" in details:
        rank = details["irace_elite_rank"]
        return (0, float(details.get("evaluations", 0)), score) if rank is None else (1, -float(rank), score)
    if "budget" in details:
        return 0, float(details["budget"]), score
    if details.get("state") == "PRUNED":
        return 0, float(len(details.get("fidelity_trace", ()))), score
    return 1, 0.0, score


def rank_history_topk(history: list[TrialResult], param_space: ParamSpace, k: int) -> list[dict[str, Any]]:
    """The ``k`` first configurations of ``history``, each once, with the score of its best placed trial."""
    if not history:
        return []
    best_by_cfg: dict[str, tuple[tuple[int, float, float], dict[str, Any]]] = {}
    for tr in history:
        active_cfg = filter_active_config(dict(tr.config), param_space)
        cfg_json = json.dumps(active_cfg, sort_keys=True)
        standing = _standing(tr)
        if cfg_json not in best_by_cfg or standing > best_by_cfg[cfg_json][0]:
            best_by_cfg[cfg_json] = (standing, {"score": float(tr.score), "config": active_cfg})
    ranked = sorted(best_by_cfg.values(), key=lambda entry: entry[0], reverse=True)
    return [row for _, row in ranked[: max(1, int(k))]]


def evaluate_config_split(
    *,
    config: dict[str, Any],
    eval_fn: EvalFn,
    instances: list[Instance],
    seeds: list[int],
    budget: int,
    aggregator: Callable[[list[float]], float],
    failure_score: float,
) -> dict[str, Any]:
    """Scores of ``config`` on every instance and seed of a split.

    A failed run counts as ``failure_score`` in the score metrics when some run succeeded, so a
    candidate that rarely succeeds is not ranked by its few successes; when every run failed,
    the score metrics are NaN. ``rows_ok`` and ``fail_rate`` count the failures either way.
    """
    scores: list[float] = []
    rows_total = 0
    rows_ok = 0
    for inst in instances:
        for seed in seeds:
            rows_total += 1
            ctx = EvalContext(instance=inst, seed=int(seed), budget=int(budget))
            try:
                result = eval_fn(config, ctx)
                score = float(result[0]) if isinstance(result, tuple) else float(result)
            except Exception:
                score = float("nan")
            # A failed run scores NaN (see make_evaluator), so only finite scores are successful rows.
            rows_ok += int(np.isfinite(score))
            scores.append(score)
    valid = [s if np.isfinite(s) else float(failure_score) for s in scores] if rows_ok else []
    agg = float(aggregator(valid)) if valid else float("nan")
    return {
        "score_agg": agg,
        "score_mean": float(np.mean(valid)) if valid else float("nan"),
        "score_median": float(np.median(valid)) if valid else float("nan"),
        "score_p25": float(np.percentile(valid, 25)) if valid else float("nan"),
        "score_p10": float(np.percentile(valid, 10)) if valid else float("nan"),
        "rows_total": int(rows_total),
        "rows_ok": int(rows_ok),
        "fail_rate": float(1.0 - (rows_ok / rows_total if rows_total else 0.0)),
    }


def append_summary(
    output_dir: Path,
    *,
    summary_updates: dict[str, Any] | None = None,
    artifact_updates: dict[str, str] | None = None,
) -> None:
    summary_path = output_dir / "tuning_summary.json"
    if not summary_path.exists():
        return
    payload = json.loads(summary_path.read_text(encoding="utf-8"))
    if summary_updates:
        payload.update(summary_updates)
    if artifact_updates:
        artifacts = payload.get("artifacts", {})
        if not isinstance(artifacts, dict):
            artifacts = {}
        artifacts.update(artifact_updates)
        payload["artifacts"] = artifacts
    summary_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def run_statistical_finisher(
    *,
    candidates: list[dict[str, Any]],
    eval_fn: EvalFn,
    instances: list[Instance],
    seeds: list[int],
    budget: int,
    aggregator: Callable[[list[float]], float],
    alpha: float,
    min_blocks: int,
    failure_score: float,
    use_friedman: bool,
) -> dict[str, Any] | None:
    if not candidates:
        return None
    blocks = [(inst, int(seed)) for inst in instances for seed in seeds]
    if not blocks:
        return None

    n_cfg = len(candidates)
    n_blocks = len(blocks)
    scores = np.full((n_cfg, n_blocks), float(failure_score), dtype=float)
    block_rows: list[dict[str, Any]] = []

    for cfg_idx, row in enumerate(candidates):
        cfg = dict(row["config"])
        for block_idx, (inst, seed) in enumerate(blocks):
            ctx = EvalContext(instance=inst, seed=int(seed), budget=int(budget))
            try:
                result = eval_fn(cfg, ctx)
                score = float(result[0]) if isinstance(result, tuple) else float(result)
            except Exception:
                score = float(failure_score)
            if not np.isfinite(score):
                score = float(failure_score)
            scores[cfg_idx, block_idx] = score
            block_rows.append(
                {
                    "candidate_idx": int(cfg_idx),
                    "instance": str(inst.name),
                    "seed": int(seed),
                    "block_idx": int(block_idx),
                    "score": float(score),
                }
            )

    agg_scores = np.asarray([float(aggregator(scores[i, :].tolist())) for i in range(n_cfg)], dtype=float)
    winner_idx = int(np.argmax(agg_scores))
    keep_mask: npt.NDArray[np.bool_] = np.ones(n_cfg, dtype=bool)
    method = "aggregate_only"
    friedman_pvalue: float | None = None

    if n_cfg >= 2 and n_blocks >= int(min_blocks):
        should_run_paired = True
        if bool(use_friedman) and n_cfg >= 3 and n_blocks >= 3:
            try:
                # Blocks are the rows of the Friedman design, candidates its columns.
                _, p_val = friedman(scores.T)
                friedman_pvalue = p_val
                if p_val > float(alpha):
                    should_run_paired = False
                    method = "friedman_no_difference"
            except ValueError:
                _logger().debug("Friedman pre-check failed; continuing with paired tests.", exc_info=True)

        if should_run_paired:
            keep_mask = select_configs_by_paired_test(
                scores=scores,
                maximize=True,
                alpha=float(alpha),
                aggregator=aggregator,
            )
            if not bool(keep_mask.any()):
                keep_mask[winner_idx] = True
            alive_idx = np.flatnonzero(keep_mask)
            if alive_idx.size > 0:
                best_local = int(np.argmax(agg_scores[alive_idx]))
                winner_idx = int(alive_idx[best_local])
            method = "paired_holm"

    candidate_rows: list[dict[str, Any]] = []
    for idx, row in enumerate(candidates):
        row_scores = scores[idx, :]
        candidate_rows.append(
            {
                "candidate_idx": int(idx),
                "tune_score": float(row["score"]),
                "score_agg": float(agg_scores[idx]),
                "score_mean": float(np.mean(row_scores)),
                "score_median": float(np.median(row_scores)),
                "score_p25": float(np.percentile(row_scores, 25)),
                "score_p10": float(np.percentile(row_scores, 10)),
                "kept_by_test": bool(keep_mask[idx]),
                "selected": bool(idx == winner_idx),
                "config_json": json.dumps(row["config"], sort_keys=True),
            }
        )

    return {
        "winner_idx": int(winner_idx),
        "winner_config": dict(candidates[winner_idx]["config"]),
        "method": str(method),
        "alpha": float(alpha),
        "num_candidates": int(n_cfg),
        "num_blocks": int(n_blocks),
        "friedman_pvalue": (None if friedman_pvalue is None else float(friedman_pvalue)),
        "candidate_rows": candidate_rows,
        "block_rows": block_rows,
    }


def persist_artifacts(
    output_dir: Path,
    args: argparse.Namespace,
    task: TuningTask,
    best_config: dict[str, Any],
    history: list[TrialResult],
    elapsed_seconds: float,
    resolved_jobs: int,
    *,
    available_backends_fn: Callable[[], dict[str, bool]] | None = None,
    fixed_assignment: Mapping[str, object] | None = None,
) -> None:
    """Write the tuning artifacts of a run to ``output_dir``.

    ``fixed_assignment`` holds the settings that the evaluator added to every configuration
    (``--smoke``'s fixed parameters); without a ``pop_size`` there or in a configuration, a trial
    ran ``args.pop_size``, the population of every run since the spaces stopped sampling it.
    """
    best_active = filter_active_config(best_config, task.param_space)
    # The score of the returned configuration (racing's final choice, the finisher's winner or
    # irace's elite), which need not be the highest score in the history.
    best_score = max(
        (float(h.score) for h in history if filter_active_config(dict(h.config), task.param_space) == best_active),
        default=float("nan"),
    )
    best_history_score = max((float(h.score) for h in history), default=float("nan"))
    # Only multi-fidelity racing records them, and its budget can run out before the last level.
    levels_run = sorted({int(budget) for h in history for budget in h.details.get("fidelity_budgets", ())})
    best_levels = {
        int(budget)
        for h in history
        if filter_active_config(dict(h.config), task.param_space) == best_active
        for budget in h.details.get("fidelity_budgets", ())
    }

    # What each trial ran where the bridge replaced a given value (MOEA/D's population).
    n_obj = int(args.n_obj)
    run_population = {} if getattr(args, "pop_size", None) is None else {"pop_size": int(args.pop_size)}

    def _run_assignment(config: Mapping[str, Any]) -> dict[str, Any]:
        # The assignment that the evaluator built: the fixed settings, the configuration, the run's population.
        return {**run_population, **(fixed_assignment or {}), **config, "n_obj": n_obj}

    for trial in history:
        adjusted = assignment_adjustments(str(args.algorithm), _run_assignment(trial.config))
        if adjusted:
            trial.details["effective"] = adjusted

    best_raw_path = output_dir / "best_config_raw.json"
    best_active_path = output_dir / "best_config_active.json"
    summary_path = output_dir / "tuning_summary.json"
    history_json_path = output_dir / "tuning_history.json"
    history_csv_path = output_dir / "tuning_history.csv"

    best_raw_path.write_text(json.dumps(best_config, indent=2), encoding="utf-8")
    best_active_path.write_text(json.dumps(best_active, indent=2), encoding="utf-8")
    save_history_json(history, task.param_space, history_json_path, include_raw=True)
    save_history_csv(history, task.param_space, history_csv_path, include_raw=True)

    available_backends = available_model_based_backends() if available_backends_fn is None else dict(available_backends_fn())
    arg_payload = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}
    summary = {
        "schema_version": "vamos_tuning_v1",
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "backend": str(args.backend),
        "problem": ",".join(parse_csv_strings(getattr(args, "instances", ""))) or str(args.problem),
        "algorithm": str(args.algorithm),
        "n_var": int(args.n_var),
        "n_obj": int(args.n_obj),
        "score": "best_objective" if int(args.n_obj) == 1 else "hypervolume",
        "budget_per_run": int(task.budget_per_run),
        **({"fidelity_levels_run": levels_run, "best_config_budget": max(best_levels, default=None)} if levels_run else {}),
        "seed": int(args.seed),
        "n_jobs_resolved": int(resolved_jobs),
        "aggregate_mode": str(args.aggregate_mode),
        "runtime_penalty": float(args.runtime_penalty),
        "failure_score": float(args.failure_score),
        "trials_observed": int(len(history)),
        "best_score": float(best_score),
        "best_history_score": float(best_history_score),
        "best_config_effective": assignment_adjustments(str(args.algorithm), _run_assignment(best_config)),
        "elapsed_seconds": float(elapsed_seconds),
        "available_model_backends": available_backends,
        "args": arg_payload,
        "artifacts": {
            "best_config_raw": best_raw_path.name,
            "best_config_active": best_active_path.name,
            "tuning_summary": summary_path.name,
            "history_json": history_json_path.name,
            "history_csv": history_csv_path.name,
        },
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    _logger().info("Saved: %s", best_raw_path)
    _logger().info("Saved: %s", best_active_path)
    _logger().info("Saved: %s", summary_path)
    _logger().info("Saved: %s", history_json_path)
    _logger().info("Saved: %s", history_csv_path)
