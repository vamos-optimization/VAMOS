from __future__ import annotations

import argparse
import logging
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from vamos.engine.algorithm.catalog import initial_evaluations, objective_range
from vamos.engine.algorithm.components.weight_vectors import largest_weighted_population
from vamos.engine.algorithm.variants import canonical_algorithm_name
from vamos.engine.tuning import ParamSpace, Scenario
from vamos.foundation.exceptions import ConfigurationError

from ._tune_irace import add_irace_arguments, validate_irace_arguments
from ._tune_runtime import WEIGHTED_POPULATIONS
from ._tune_smoke import smallest_population

# Options of racing's statistical race, which multi-fidelity racing does not use.
_RACE_OPTION_DEFAULTS: dict[str, Any] = {
    "alpha": 0.05,
    "use_statistical_tests": True,
    "elimination_fraction": 0.25,
    "min_blocks_before_elimination": 3,
}


def build_parser(
    *,
    builders: Mapping[str, Any],
    all_backends: Sequence[str],
) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="vamos tune", description="VAMOS tuning CLI (unified backends)")
    parser.add_argument("--problem", type=str, default="zdt1", help="Problem ID (e.g., zdt1).")
    parser.add_argument("--instances", type=str, default="", help="Optional comma-separated problem IDs. Overrides --problem.")
    parser.add_argument("--algorithm", type=str, default="nsgaii", choices=sorted(builders), help="Algorithm family to tune.")
    parser.add_argument("--backend", type=str, default="optuna", choices=tuple(all_backends), help="Tuning backend.")
    parser.add_argument(
        "--smoke",
        action="store_true",
        help=(
            "Apply tiny smoke-test defaults for quick CLI verification. "
            "Keeps the requested algorithm/backend, clamps budgets and workers, "
            "and disables validation/test/finisher stages."
        ),
    )
    parser.add_argument(
        "--backend-fallback",
        type=str,
        default="error",
        choices=["error", "racing", "random"],
        help="Fallback backend if requested model backend is unavailable.",
    )
    parser.add_argument("--list-backends", action="store_true", help="Print backend availability and exit.")

    parser.add_argument("--n-var", type=int, default=30, help="Number of variables.")
    parser.add_argument(
        "--n-obj", type=int, default=None, help="Number of objectives. Default: 2, or 1 for the algorithms for one objective."
    )
    parser.add_argument("--budget", type=int, default=5000, help="Max evaluations per algorithm run.")
    parser.add_argument("--tune-budget", type=int, default=200, help="Racing experiments or model trials.")
    parser.add_argument("--seed", type=int, default=1, help="Global seed.")
    parser.add_argument("--n-seeds", type=int, default=5, help="Seeds per configuration.")
    parser.add_argument("--validation-seeds", type=str, default="", help="Validation seed list or ranges (e.g., 1001:1011).")
    parser.add_argument("--test-seeds", type=str, default="", help="Test seed list or ranges (e.g., 2001:2011).")
    parser.add_argument("--pop-size", type=int, default=100, help="Population size of every tuning run; the spaces do not tune it.")
    parser.add_argument("--n-jobs", type=int, default=-1, help="Parallel workers (-1 means CPU cores - 1).")
    parser.add_argument("--ref-point", type=str, default=None, help="HV reference point: comma list, e.g. 10,10,10. Not for one objective.")
    parser.add_argument(
        "--aggregate-mode",
        type=str,
        default="mean",
        choices=["mean", "median", "p25", "p10"],
        help="Aggregation across instance/seed scores.",
    )
    parser.add_argument(
        "--runtime-penalty",
        type=float,
        default=0.0,
        help="Lambda in score = HV - lambda*log1p(runtime_seconds); with one objective, the best objective value with its sign changed instead of HV.",
    )
    parser.add_argument(
        "--failure-score",
        type=float,
        default=None,
        help="Score used when an evaluation fails. Default: 0, the worst hypervolume, or -1e30 with one objective.",
    )

    parser.add_argument(
        "--multi-fidelity",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Enable the multi-fidelity schedule. Off by default for racing, which then runs its statistical race; "
            "on by default for the other backends."
        ),
    )
    parser.add_argument("--fidelity-levels", type=str, default=None, help="Comma budgets, e.g. 500,1000,1500.")
    parser.add_argument("--fidelity-promotion-ratio", type=float, default=0.3, help="Promotion ratio for racing multi-fidelity.")
    parser.add_argument("--fidelity-min-configs", type=int, default=3, help="Minimum promoted configs per fidelity level.")
    parser.add_argument("--fidelity-warm-start", dest="fidelity_warm_start", action=argparse.BooleanOptionalAction, default=True)

    parser.add_argument("--initial-configs", type=int, default=20, help="Initial sampled configs for racing.")
    parser.add_argument(
        "--elimination-fraction", type=float, default=_RACE_OPTION_DEFAULTS["elimination_fraction"], help="Racing elimination fraction."
    )
    parser.add_argument(
        "--min-blocks-before-elimination",
        type=int,
        default=_RACE_OPTION_DEFAULTS["min_blocks_before_elimination"],
        help="Racing grace blocks before pruning.",
    )
    parser.add_argument(
        "--use-statistical-tests", action=argparse.BooleanOptionalAction, default=_RACE_OPTION_DEFAULTS["use_statistical_tests"]
    )
    parser.add_argument(
        "--alpha", type=float, default=_RACE_OPTION_DEFAULTS["alpha"], help="Significance for racing statistical elimination."
    )

    parser.add_argument("--bohb-reduction-factor", type=int, default=3, help="Reduction factor for BOHB/Hyperband-style backends.")
    parser.add_argument("--timeout-seconds", type=float, default=0.0, help="Optional wallclock timeout. 0 disables.")
    parser.add_argument("--show-progress-bar", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--fidelity-min-instance-frac",
        type=float,
        default=1.0,
        help="Minimum instance fraction at lowest budget for model backends (1.0 disables instance subsampling).",
    )
    parser.add_argument(
        "--fidelity-min-seed-count",
        type=int,
        default=0,
        help="Minimum seed count at lowest budget for model backends (0 uses all seeds).",
    )
    parser.add_argument(
        "--fidelity-max-seed-count",
        type=int,
        default=0,
        help="Maximum seed count at highest budget for model backends (0 uses all seeds).",
    )
    parser.add_argument(
        "--fidelity-selection-seed",
        type=int,
        default=-1,
        help="Seed for deterministic fidelity subsampling (-1 uses --seed).",
    )
    parser.add_argument(
        "--optuna-storage",
        type=str,
        default="",
        help="Optional Optuna storage URL for persistent/restartable studies (e.g. sqlite:///results/tune.db).",
    )
    parser.add_argument(
        "--optuna-study-name",
        type=str,
        default="",
        help="Optional Optuna study name. Used with --optuna-storage.",
    )
    parser.add_argument(
        "--optuna-load-if-exists",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="When using --optuna-storage, resume existing study if present.",
    )
    add_irace_arguments(parser)

    parser.add_argument("--split-seed", type=int, default=42, help="Seed used to split instances into train/validation/test.")
    parser.add_argument(
        "--split-strategy",
        type=str,
        default="suite_stratified",
        choices=["suite_stratified", "random"],
        help="Instance split strategy.",
    )
    parser.add_argument("--train-frac", type=float, default=0.6, help="Train fraction for instance split.")
    parser.add_argument("--validation-frac", type=float, default=0.2, help="Validation fraction for instance split.")
    parser.add_argument("--run-validation", action=argparse.BooleanOptionalAction, default=True, help="Evaluate top-k on validation split.")
    parser.add_argument("--run-test", action=argparse.BooleanOptionalAction, default=False, help="Evaluate selected configs on test split.")
    parser.add_argument("--validation-budget", type=int, default=0, help="Validation evaluation budget (0 uses --budget).")
    parser.add_argument("--test-budget", type=int, default=0, help="Test evaluation budget (0 uses --budget).")
    parser.add_argument("--validation-topk", type=int, default=5, help="Top-k configs from tuning history to validate.")
    parser.add_argument(
        "--run-statistical-finisher",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Run statistical finisher on train split top-k candidates before validation/test.",
    )
    parser.add_argument("--finisher-topk", type=int, default=5, help="Top-k candidates for statistical finisher.")
    parser.add_argument("--finisher-min-blocks", type=int, default=3, help="Minimum blocks required for finisher statistical tests.")
    parser.add_argument("--finisher-budget", type=int, default=0, help="Finisher evaluation budget (0 uses --budget).")
    parser.add_argument("--finisher-alpha", type=float, default=0.05, help="Significance level for finisher statistical tests.")
    parser.add_argument(
        "--finisher-use-friedman",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Run Friedman pre-check before finisher paired tests.",
    )

    parser.add_argument("--output-dir", type=Path, default=Path("results") / "tuning")
    parser.add_argument("--name", type=str, default="", help="Optional run name (otherwise auto-generated).")
    return parser


def prepare_racing(args: argparse.Namespace, *, n_blocks: int, logger: logging.Logger) -> None:
    """Resolve ``--multi-fidelity`` for the effective backend and check multi-fidelity racing's budget.

    Racing runs its statistical race unless ``--multi-fidelity`` is given. Multi-fidelity
    racing evaluates every initial configuration on every training block at its first
    level, so a level that exceeds ``--tune-budget`` fails here, before any output is
    written, instead of after evaluating nothing.
    """
    if args.multi_fidelity is None:
        args.multi_fidelity = str(args.backend) != "racing"
    if str(args.backend) != "racing" or not args.multi_fidelity:
        return
    unused = [f"--{name.replace('_', '-')}" for name, default in _RACE_OPTION_DEFAULTS.items() if getattr(args, name) != default]
    if unused:
        logger.warning(
            "Multi-fidelity racing promotes configurations by mean score at each fidelity level; it ignores %s. "
            "Use --no-multi-fidelity for the statistical race.",
            ", ".join(unused),
        )
    first_level = int(args.initial_configs) * int(n_blocks)
    if first_level > int(args.tune_budget):
        raise SystemExit(
            f"Multi-fidelity racing evaluates {int(args.initial_configs)} configurations on {int(n_blocks)} training "
            f"instance/seed blocks at its first fidelity level ({first_level} runs), more than --tune-budget "
            f"{int(args.tune_budget)}. Raise --tune-budget, lower --initial-configs, or drop --multi-fidelity "
            "for the statistical race."
        )


def _run_budgets(args: argparse.Namespace) -> list[tuple[str, int]]:
    """The option and the evaluations per run of every stage that the command runs, after :func:`prepare_racing`."""
    budget = int(args.budget)
    levels = [int(level) for level in args.fidelity_levels or ()]
    multi_fidelity = bool(args.multi_fidelity)
    if str(args.backend) == "racing":
        levels = (levels or list(Scenario.fidelity_levels)) if multi_fidelity else []
    elif str(args.backend) == "random":
        # Random search has one fidelity: the largest level.
        levels = [max(levels)] if levels and multi_fidelity else []
    budgets = [("--fidelity-levels", min(levels))] if levels else [("--budget", budget)]
    for option, runs, own in (
        ("--finisher-budget", args.run_statistical_finisher, int(args.finisher_budget)),
        ("--validation-budget", args.run_validation, int(args.validation_budget)),
        ("--test-budget", args.run_test, int(args.test_budget)),
    ):
        if runs:
            budgets.append((option, own) if own > 0 else ("--budget", budget))
    return budgets


def check_run_budgets(args: argparse.Namespace, param_space: ParamSpace, *, pop_size: int) -> None:
    """Refuse a population or a budget that no configuration can run with, before any run starts.

    Every run of a stage would fail: the population is below the algorithm's smallest one, or the
    evaluations per run do not cover the initial population. PESA-II's space tunes its initial
    population, so the smallest one of the space counts; MOEA/D, PPS and RVEA run the largest
    population up to ``pop_size`` that has weight vectors.
    """
    algorithm = canonical_algorithm_name(str(args.algorithm))
    # NSGA-II's configurations fit their tournament in the population, so they run with one individual.
    smallest = 1 if algorithm == "nsgaii" else smallest_population(algorithm, int(args.n_obj))
    if pop_size < smallest:
        raise ConfigurationError(
            f"--pop-size {pop_size} is below the smallest population of {algorithm} with {int(args.n_obj)} objectives, {smallest}.",
            suggestion="Raise --pop-size.",
        )
    internal = getattr(param_space.params.get("internal_population_size"), "low", None)
    needed = initial_evaluations(
        algorithm,
        largest_weighted_population(pop_size, int(args.n_obj)) if algorithm in WEIGHTED_POPULATIONS else pop_size,
        n_obj=int(args.n_obj),
        internal_population_size=None if internal is None else min(int(internal), pop_size),
    )
    for option, budget in _run_budgets(args):
        if budget < needed:
            raise ConfigurationError(
                f"{option} {budget} does not cover the initial population of {algorithm}, "
                f"{needed} evaluations with --pop-size {pop_size}, so every run with it would fail.",
                suggestion=f"Raise {option} or lower --pop-size.",
            )


def _resolve_objectives(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    """The number of objectives, and what depends on it: the reference point and the score of a failure."""
    accepted = objective_range(canonical_algorithm_name(str(args.algorithm)))
    takes_one = accepted.maximum == 1
    if args.n_obj is None:
        args.n_obj = 1 if takes_one else 2
    if args.n_obj <= 0:
        parser.error("--n-obj must be > 0.")
    if takes_one and args.n_obj != 1:
        parser.error(f"{args.algorithm} takes one objective; got --n-obj {args.n_obj}.")
    if args.n_obj < accepted.minimum:
        parser.error(f"{args.algorithm} takes at least {accepted.minimum} objectives; got --n-obj {args.n_obj}.")
    if args.n_obj == 1 and args.ref_point:
        parser.error(
            "--ref-point is for the hypervolume of several objectives: with one, a configuration scores its best objective value. Leave it out."
        )
    if args.failure_score is None:
        args.failure_score = -1e30 if args.n_obj == 1 else 0.0


def parse_args(
    argv: Sequence[str] | None,
    *,
    builders: Mapping[str, Any],
    all_backends: Sequence[str],
    parse_csv_ints: Callable[..., tuple[int, ...] | None],
) -> argparse.Namespace:
    parser = build_parser(builders=builders, all_backends=all_backends)
    args = parser.parse_args(argv)
    args.fidelity_levels = parse_csv_ints(args.fidelity_levels, parser, "--fidelity-levels", min_len=2)
    validate_irace_arguments(args, parser)
    if args.budget <= 0:
        parser.error("--budget must be > 0.")
    if args.tune_budget <= 0:
        parser.error("--tune-budget must be > 0.")
    if args.n_var <= 0:
        parser.error("--n-var must be > 0.")
    _resolve_objectives(args, parser)
    if args.pop_size <= 0:
        parser.error("--pop-size must be > 0.")
    if args.n_seeds <= 0:
        parser.error("--n-seeds must be > 0.")
    if args.seed < 0 or args.split_seed < 0:
        parser.error("--seed and --split-seed must be >= 0.")
    if args.n_jobs < 1 and args.n_jobs != -1:
        parser.error("--n-jobs must be >= 1, or -1 for the CPU cores minus 1.")
    if args.validation_topk <= 0:
        parser.error("--validation-topk must be > 0.")
    if args.finisher_topk <= 0:
        parser.error("--finisher-topk must be > 0.")
    if args.finisher_min_blocks <= 0:
        parser.error("--finisher-min-blocks must be > 0.")
    if args.validation_budget < 0 or args.test_budget < 0 or args.finisher_budget < 0:
        parser.error("--validation-budget, --test-budget and --finisher-budget must be >= 0.")
    if not (0.0 < float(args.finisher_alpha) < 1.0):
        parser.error("--finisher-alpha must be in (0, 1).")
    if float(args.runtime_penalty) < 0.0:
        parser.error("--runtime-penalty must be >= 0.")
    if not (0.0 < float(args.fidelity_min_instance_frac) <= 1.0):
        parser.error("--fidelity-min-instance-frac must be in (0, 1].")
    if int(args.fidelity_min_seed_count) < 0:
        parser.error("--fidelity-min-seed-count must be >= 0.")
    if int(args.fidelity_max_seed_count) < 0:
        parser.error("--fidelity-max-seed-count must be >= 0.")
    if int(args.fidelity_min_seed_count) > 0 and int(args.fidelity_max_seed_count) > 0:
        if int(args.fidelity_min_seed_count) > int(args.fidelity_max_seed_count):
            parser.error("--fidelity-min-seed-count cannot exceed --fidelity-max-seed-count.")
    if not (0.0 < float(args.train_frac) < 1.0):
        parser.error("--train-frac must be in (0, 1).")
    if not (0.0 < float(args.validation_frac) < 1.0):
        parser.error("--validation-frac must be in (0, 1).")
    if float(args.train_frac) + float(args.validation_frac) >= 1.0:
        parser.error("--train-frac + --validation-frac must be < 1.")
    return args
