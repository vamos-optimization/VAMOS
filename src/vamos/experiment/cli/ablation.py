from __future__ import annotations

import argparse
import logging
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from vamos.engine.config.loader import load_experiment_spec
from vamos.engine.tuning.ablation import AblationVariant, build_ablation_plan
from vamos.experiment._execution_support import VariationConfigs
from vamos.experiment.ablation import run_ablation_plan, write_ablation_csv
from vamos.foundation.core.experiment_config import ExperimentConfig
from vamos.foundation.exceptions import ConfigurationError

from .ablation_parse import as_mapping, as_sequence, normalize_variants, parse_budget_overrides
from .ablation_schema import validate_ablation_spec


def _logger() -> logging.Logger:
    return logging.getLogger(__name__)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="vamos ablation", description="Run ablation plans from a YAML/JSON config.")
    parser.add_argument(
        "--config",
        required=True,
        help="Path to ablation config (YAML/JSON).",
    )
    parser.add_argument(
        "--output-root",
        default=None,
        help="Override output root for all variants (base path).",
    )
    parser.add_argument(
        "--flat-output",
        action="store_true",
        help="Do not create per-variant output roots (advanced; may overwrite outputs).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print plan summary and exit without running experiments.",
    )
    return parser


def _coerce_output_root_by_variant(value: Mapping[str, Any]) -> dict[str, str]:
    return {str(k): str(v) for k, v in value.items()}


def _coerce_budget_mapping(value: Mapping[str, Any]) -> dict[str, int]:
    return {str(k): int(v) for k, v in value.items()}


def _normalize_variant_payloads(
    raw_variants: Sequence[Any],
    *,
    base_output_root: str | None,
    output_root_by_variant: Mapping[str, str],
    per_variant_output_root: bool,
) -> tuple[list[AblationVariant], dict[str, VariationConfigs]]:
    return normalize_variants(
        raw_variants,
        base_output_root=base_output_root,
        output_root_by_variant=output_root_by_variant,
        per_variant_output_root=per_variant_output_root,
    )


def _filter_variations_by_algorithm(
    variations_by_variant: Mapping[str, VariationConfigs],
    *,
    algorithm: str,
) -> dict[str, VariationConfigs]:
    algorithm_key = algorithm.lower()
    if algorithm_key != "nsgaii" and any(cfg.nsgaii is not None for cfg in variations_by_variant.values()):
        _logger().warning("[Ablation] variations.nsgaii provided but algorithm=%s; ignoring those overrides.", algorithm)
    if algorithm_key != "moead" and any(cfg.moead is not None for cfg in variations_by_variant.values()):
        _logger().warning("[Ablation] variations.moead provided but algorithm=%s; ignoring those overrides.", algorithm)
    if algorithm_key != "smsemoa" and any(cfg.smsemoa is not None for cfg in variations_by_variant.values()):
        _logger().warning("[Ablation] variations.smsemoa provided but algorithm=%s; ignoring those overrides.", algorithm)

    filtered: dict[str, VariationConfigs] = {}
    for name, cfg in variations_by_variant.items():
        restricted = cfg.for_algorithm(algorithm_key)
        if restricted.has_any():
            filtered[name] = restricted
    return filtered


def run_ablation(argv: Sequence[str] | None = None) -> None:
    parser = _build_parser()
    args = parser.parse_args(argv)

    try:
        raw = load_experiment_spec(args.config)
        if not isinstance(raw, Mapping):
            raise TypeError("Ablation config must be a mapping (YAML/JSON object).")
        validate_ablation_spec(raw)
    except Exception as exc:
        # As `vamos --config`: whatever is wrong with the file is an error of the command's input.
        raise ConfigurationError(str(exc)) from exc

    algorithm = str(raw.get("algorithm", "nsgaii")).lower()
    engine = raw.get("engine")
    base_config = as_mapping(raw.get("base_config"), "base_config")

    base_output_root = args.output_root or raw.get("output_root") or base_config.get("output_root")
    per_variant_output_root = bool(raw.get("per_variant_output_root", True))
    if args.flat_output:
        per_variant_output_root = False
    if per_variant_output_root and not base_output_root:
        base_output_root = ExperimentConfig().output_root

    output_root_by_variant = as_mapping(raw.get("output_root_by_variant"), "output_root_by_variant")
    output_root_by_variant = _coerce_output_root_by_variant(output_root_by_variant)
    if per_variant_output_root and "output_root" in base_config:
        base_config.pop("output_root", None)
    elif base_output_root:
        base_config["output_root"] = str(base_output_root)

    problems = [str(p) for p in as_sequence(raw.get("problems"), "problems")]
    seeds = [int(s) for s in as_sequence(raw.get("seeds"), "seeds")]
    default_max_evals = int(raw.get("default_max_evals") or raw.get("max_evaluations") or 0)
    if default_max_evals <= 0:
        raise ValueError("default_max_evals must be a positive integer.")

    raw_variants = as_sequence(raw.get("variants"), "variants")
    variants, variations_by_variant = _normalize_variant_payloads(
        raw_variants,
        base_output_root=str(base_output_root) if base_output_root else None,
        output_root_by_variant=output_root_by_variant,
        per_variant_output_root=per_variant_output_root,
    )

    budget_by_problem = _coerce_budget_mapping(as_mapping(raw.get("budget_by_problem"), "budget_by_problem"))
    budget_by_variant = _coerce_budget_mapping(as_mapping(raw.get("budget_by_variant"), "budget_by_variant"))
    budget_overrides = parse_budget_overrides(raw.get("budget_overrides"))
    metadata = as_mapping(raw.get("metadata"), "metadata")

    plan = build_ablation_plan(
        problems=problems,
        variants=variants,
        seeds=seeds,
        default_max_evals=default_max_evals,
        engine=str(engine) if engine is not None else None,
        budget_by_problem=budget_by_problem or None,
        budget_by_variant=budget_by_variant or None,
        budget_overrides=budget_overrides or None,
        metadata=metadata or None,
    )

    if args.dry_run:
        _logger().info("[Ablation] %s tasks (%s variants, %s problems, %s seeds).", plan.n_tasks, len(variants), len(problems), len(seeds))
        for task in plan.tasks[: min(5, plan.n_tasks)]:
            _logger().info("[Ablation] Task: %s", task.as_dict())
        return

    variations_by_variant = _filter_variations_by_algorithm(variations_by_variant, algorithm=algorithm)

    result = run_ablation_plan(
        plan,
        algorithm=algorithm,
        output=Path(str(base_output_root or ExperimentConfig().output_root)),
        base_config=base_config,
        variations_by_variant=variations_by_variant or None,
        engine=str(engine) if engine is not None else None,
    )

    summary_path = raw.get("summary_path")
    summary_dir = raw.get("summary_dir")
    summary_path_obj: Path | None
    if summary_path:
        summary_path_obj = Path(str(summary_path))
    elif summary_dir:
        summary_path_obj = Path(str(summary_dir)) / "ablation_metrics.csv"
    else:
        summary_root = Path(str(base_output_root or ExperimentConfig().output_root))
        summary_path_obj = summary_root / "summary" / "ablation_metrics.csv"

    if summary_path_obj is not None:
        write_ablation_csv(result, summary_path_obj)
        _logger().info("[Ablation] Summary CSV: %s", summary_path_obj)

    _logger().info("[Ablation] Completed %s tasks.", plan.n_tasks)


__all__ = ["run_ablation"]
