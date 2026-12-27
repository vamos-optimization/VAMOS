from __future__ import annotations

import argparse
import logging

from vamos.engine.algorithm.catalog import INTERNAL_POPULATION_STARTS, WEIGHT_VECTOR_POPULATIONS, initial_evaluations
from vamos.engine.archive import ExternalArchiveConfig
from vamos.engine.config.variation import merge_variation_overrides
from vamos.foundation.problem.resolver import resolve_problem_selections, resolve_reference_front_path

from .common import _collect_generic_variation, _collect_moead_variation, _normalize_operator_args, collect_nsgaii_variation_args
from .types import SpecDefaults

# Algorithm-specific options: the destination prefix of each algorithm's variation flags, and the
# options that several algorithms read. Any other selected algorithm ignores them.
_VARIATION_OPTION_PREFIXES: dict[str, str] = {
    "nsgaii": "nsgaii_",
    "moead": "moead_",
    "smsemoa": "smsemoa_",
    "nsgaiii": "nsgaiii_",
    "agemoea": "agemoea_",
    "rvea": "rvea_",
}
_SHARED_ALGORITHM_OPTIONS: dict[str, tuple[str, ...]] = {
    "external_archive_size": ("nsgaii", "spea2", "smpso"),
}


def _algorithm_options(parser: argparse.ArgumentParser) -> dict[str, tuple[str, frozenset[str]]]:
    """Map each algorithm-specific option destination to its flag and the algorithms that read it."""
    options: dict[str, tuple[str, frozenset[str]]] = {}
    for action in parser._actions:
        if not action.option_strings:
            continue
        shared = _SHARED_ALGORITHM_OPTIONS.get(action.dest)
        if shared is not None:
            algorithms = frozenset(shared)
        else:
            algorithms = frozenset(name for name, prefix in _VARIATION_OPTION_PREFIXES.items() if action.dest.startswith(prefix))
        if algorithms:
            options[action.dest] = (action.option_strings[0], algorithms)
    return options


def _warn_ignored_algorithm_options(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    """Warn about algorithm-specific flags given on the command line that the selected algorithm ignores.

    A value equal to the parser default (which includes config-file defaults) is not reported: a config
    may carry blocks for several algorithms.
    """
    algorithm = getattr(args, "algorithm", None)
    if not algorithm or algorithm == "both":
        return
    for dest, (flag, algorithms) in _algorithm_options(parser).items():
        value = getattr(args, dest, None)
        if algorithm in algorithms or value is None or value == parser.get_default(dest):
            continue
        logging.getLogger(__name__).warning(
            "Ignoring %s: only %s use%s it (selected algorithm is '%s').",
            flag,
            ", ".join(sorted(algorithms)),
            "s" if len(algorithms) == 1 else "",
            algorithm,
        )


def _validate_problem_dimensions(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    if args.n_var is not None and args.n_var <= 0:
        parser.error("--n-var must be a positive integer.")
    if args.n_obj is not None and args.n_obj <= 0:
        parser.error("--n-obj must be a positive integer.")
    try:
        resolve_problem_selections(args)
    except ValueError as exc:
        parser.error(str(exc))


def _validate_budget_covers_initial_population(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    """Reject a ``--max-evaluations`` below the evaluations of the algorithm's initial population(s).

    They are those of :func:`vamos.engine.algorithm.catalog.initial_evaluations`, as ``optimize``
    checks them: ``--population-size`` for most algorithms, twice it for CCMO, and for C-TAEA the
    number of weight vectors that ``--population-size`` gives for the objectives of each problem,
    which may be smaller than ``--population-size`` (91 for 100 and three objectives), or
    ``--population-size`` with the ``weight_vectors`` of the config's ``defaults.ctaea`` block
    (VAMOS 1.5.3). PAES evaluates a single initial solution, so any budget covers it,
    and PESA-II its initial internal population, the ``internal_population_size`` of the config's
    ``defaults.pesa2`` block or 10, whatever ``--population-size``, the size of its archive, is
    (VAMOS 1.5.3).
    """
    algorithm = str(args.algorithm).strip().lower()
    population = int(args.population_size)
    if algorithm in WEIGHT_VECTOR_POPULATIONS:
        block = (getattr(args, "experiment_defaults", None) or {}).get(algorithm)
        weight_vectors = block.get("weight_vectors") if isinstance(block, dict) else None
        needed = max(
            initial_evaluations(algorithm, population, n_obj=selection.n_obj, weight_vectors=weight_vectors)
            for selection in resolve_problem_selections(args)
        )
        if args.max_evaluations < needed:
            parser.error(
                f"--max-evaluations must be at least {needed}, the number of weight vectors of {algorithm} "
                f"for --population-size {population} and the problem's objectives."
            )
        return
    block = (getattr(args, "experiment_defaults", None) or {}).get(algorithm)
    internal_size = block.get("internal_population_size") if isinstance(block, dict) else None
    needed = initial_evaluations(algorithm, population, internal_population_size=internal_size)
    if needed < population or algorithm in INTERNAL_POPULATION_STARTS:
        # PAES starts from one solution and PESA-II from its internal population, whatever the size of their archive
        # (VAMOS 1.5.3).
        if args.max_evaluations < needed:
            parser.error(f"--max-evaluations must be at least {needed}, the evaluations of the initial population of {algorithm}.")
        return
    if args.max_evaluations < needed and needed > population:
        parser.error(f"--max-evaluations must be at least {needed}, the evaluations of the initial populations of {algorithm}.")
    if args.max_evaluations < population:
        parser.error("--max-evaluations must be greater than or equal to --population-size.")


def _with_defaults_block(collected: dict[str, object] | None, defaults: dict[str, object], name: str) -> dict[str, object] | None:
    """The config's ``defaults.<name>`` block with the operators the command line resolved on top.

    The command-line options take their defaults from the block's crossover and mutation; its
    other fields reach the algorithm from here.
    """
    block = defaults.get(name)
    if not isinstance(block, dict) or not block:
        return collected
    return dict(merge_variation_overrides(block, collected))


def finalize_args(
    parser: argparse.ArgumentParser,
    args: argparse.Namespace,
    *,
    spec_defaults: SpecDefaults,
    config_path: str | None,
) -> argparse.Namespace:
    """Normalize and validate parsed CLI arguments."""
    args.config_path = config_path
    args.config_spec = spec_defaults.spec
    args.problem_overrides = spec_defaults.problem_overrides
    args.experiment_defaults = spec_defaults.experiment_defaults

    _warn_ignored_algorithm_options(parser, args)
    _normalize_operator_args(parser, args)

    if getattr(args, "quiet", False) and getattr(args, "verbose", False):
        parser.error("--quiet and --verbose cannot be used together.")

    if args.seed is not None and args.seed < 0:
        parser.error("--seed must be a non-negative integer.")
    _validate_problem_dimensions(parser, args)
    if args.population_size <= 0:
        parser.error("--population-size must be a positive integer.")
    if args.offspring_population_size is None:
        args.offspring_population_size = args.population_size
    if args.offspring_population_size <= 0:
        parser.error("--offspring-population-size must be positive.")
    if args.selection_pressure <= 0:
        parser.error("--selection-pressure must be a positive integer.")
    if args.external_archive_size is not None and args.external_archive_size <= 0:
        parser.error("--external-archive-size must be a positive integer.")
    if args.external_archive_size is not None:
        args.external_archive = ExternalArchiveConfig(
            capacity=args.external_archive_size,
            pruning=args.external_archive_pruning,
        )
    else:
        args.external_archive = None
    if args.max_evaluations <= 0:
        parser.error("--max-evaluations must be a positive integer.")
    _validate_budget_covers_initial_population(parser, args)
    if args.n_workers is not None and args.n_workers <= 0:
        parser.error("--n-workers must be positive if provided.")
    if args.live_viz_interval is not None and args.live_viz_interval <= 0:
        parser.error("--live-viz-interval must be positive.")
    if args.hv_threshold is not None:
        if not (0.0 < args.hv_threshold < 1.0):
            parser.error("--hv-threshold must be in the (0, 1) range.")
        if not args.hv_reference_front:
            problem_key = str(getattr(args, "problem", "")).strip().lower()
            if problem_key.startswith("zdt") or problem_key.startswith("zcat"):
                default_front = resolve_reference_front_path(problem_key, None, n_obj=getattr(args, "n_obj", None))
                if default_front is None:
                    parser.error(
                        "--hv-reference-front is required for the selected problem because no default reference front is available."
                    )
                # The packaged source, not its path, so the run records the front as VAMOS's own.
                args.hv_reference_front = "vamos"
            else:
                parser.error("--hv-reference-front is required for non-ZDT/ZCAT problems when --hv-threshold is set.")
    elif args.hv_reference_front:
        parser.error("--hv-reference-front requires --hv-threshold to be set.")

    defaults = spec_defaults.experiment_defaults
    args.nsgaii_variation = _with_defaults_block(collect_nsgaii_variation_args(args), defaults, "nsgaii")
    args.moead_variation = _with_defaults_block(_collect_moead_variation(args), defaults, "moead")
    args.smsemoa_variation = _with_defaults_block(_collect_generic_variation(args, "smsemoa"), defaults, "smsemoa")
    args.nsgaiii_variation = _with_defaults_block(_collect_generic_variation(args, "nsgaiii"), defaults, "nsgaiii")
    args.spea2_variation = defaults.get("spea2", {})
    args.ibea_variation = defaults.get("ibea", {})
    args.smpso_variation = defaults.get("smpso", {})
    args.agemoea_variation = _with_defaults_block(_collect_generic_variation(args, "agemoea"), defaults, "agemoea")
    args.rvea_variation = _with_defaults_block(_collect_generic_variation(args, "rvea"), defaults, "rvea")
    args.ccmo_variation = defaults.get("ccmo", {})
    args.ctaea_variation = defaults.get("ctaea", {})
    args.top_variation = defaults.get("top", {})
    args.cmoeams_variation = defaults.get("cmoeams", {})
    args.pps_variation = defaults.get("pps", {})
    args.paes_variation = defaults.get("paes", {})
    args.gde3_variation = defaults.get("gde3", {})
    args.pesa2_variation = defaults.get("pesa2", {})
    args.de_variation = defaults.get("de", {})
    args.shade_variation = defaults.get("shade", {})
    args.lshade_variation = defaults.get("lshade", {})
    args.ils_variation = defaults.get("ils", {})
    args.sa_variation = defaults.get("sa", {})
    args.vns_variation = defaults.get("vns", {})
    args.tabu_variation = defaults.get("tabu", {})
    args.cmaes_variation = defaults.get("cmaes", {})
    args.pso_variation = defaults.get("pso", {})
    args.ga_variation = defaults.get("ga", {})

    return args
