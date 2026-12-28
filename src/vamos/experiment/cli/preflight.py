from __future__ import annotations

import logging
from collections.abc import Iterable
from importlib.util import find_spec
from typing import cast

from vamos.engine.algorithm.catalog import check_encoding, limit_violation
from vamos.engine.config.spec import ProblemOverrides
from vamos.foundation.exceptions import ConfigurationError
from vamos.foundation.problem.registry import ProblemSelection
from vamos.foundation.problem.resolver import PROBLEM_SET_PRESETS

_PROBLEM_EXTRA_REQUIREMENTS: dict[str, str] = {
    "ml_tuning": "examples",
    "fs_real": "examples",
}

_EXTRA_HINTS: dict[str, str] = {
    "analysis": 'pip install "vamos-optimization[analysis]"',
    "compute": 'pip install "vamos-optimization[compute]"',
    "examples": 'pip install "vamos-optimization[examples]"',
}

_OBJECTIVES_SUGGESTIONS = {
    "maximum": "Use an algorithm for several objectives, such as nsgaii, moead or spea2.",
    "minimum": "Use an algorithm for one objective, such as de, cmaes or ga.",
}


def _logger() -> logging.Logger:
    return logging.getLogger(__name__)


def _has_module(module: str) -> bool:
    return find_spec(module) is not None


def _warn(message: str) -> None:
    _logger().warning("Preflight: %s", message)


def _collect_problem_keys(args: object) -> Iterable[str]:
    problem_set = getattr(args, "problem_set", None)
    if problem_set:
        if problem_set == "all":
            keys: list[str] = []
            for name, problems in PROBLEM_SET_PRESETS.items():
                if name == "families":
                    continue
                keys.extend(problems)
            return keys
        return PROBLEM_SET_PRESETS.get(problem_set, ())
    problem = getattr(args, "problem", None)
    if problem:
        return (problem,)
    return ()


def _check_plotting(args: object) -> None:
    wants_plot = bool(getattr(args, "plot", False) or getattr(args, "live_viz", False))
    if wants_plot and not _has_module("matplotlib"):
        _warn(
            f"Plotting requested but matplotlib is not installed. Install with: {_EXTRA_HINTS['analysis']} or {_EXTRA_HINTS['examples']}."
        )


def _check_engine(args: object) -> None:
    engine = getattr(args, "engine", None)
    # A config may spell the engine in any case; its check and the run lower-case it.
    if isinstance(engine, str):
        engine = engine.lower()
    if engine == "numba" and not _has_module("numba"):
        _warn(f"Engine 'numba' selected but numba is not installed. Install with: {_EXTRA_HINTS['compute']}.")
    if engine == "moocore" and not _has_module("moocore"):
        _warn(f"Engine 'moocore' selected but moocore is not installed. Install with: {_EXTRA_HINTS['compute']}.")


def _check_problem_extras(args: object) -> None:
    keys = list(_collect_problem_keys(args))
    if not keys:
        return
    if any(_PROBLEM_EXTRA_REQUIREMENTS.get(key) == "examples" for key in keys):
        if not _has_module("sklearn"):
            _warn(f"Selected problem(s) require scikit-learn. Install with: {_EXTRA_HINTS['examples']}.")


def run_preflight_checks(args: object) -> None:
    """
    Emit friendly warnings for missing optional dependencies.
    """
    _check_plotting(args)
    _check_engine(args)
    _check_problem_extras(args)


def _check_algorithm_runs(algorithm: str, *, n_obj: int, encoding: str) -> None:
    """Raise ``ConfigurationError`` when ``algorithm`` does not run this encoding or this many objectives, as ``optimize`` does.

    VAMOS 2.0: also below its smallest number of objectives, where the command line ran AGE-MOEA, C-TAEA, NSGA-III,
    RVEA and SMS-EMOA with one.
    """
    check_encoding(algorithm, encoding)
    violation = limit_violation(algorithm, n_obj=n_obj)
    if violation is not None:
        raise ConfigurationError(
            violation.message,
            suggestion=_OBJECTIVES_SUGGESTIONS[violation.bound],
            details={"algorithm": algorithm, "n_obj": n_obj, violation.bound: violation.limit},
        )


def check_algorithm_problems(algorithm: str, selections: list[ProblemSelection], overrides: ProblemOverrides) -> None:
    """Raise ``ConfigurationError`` when no selected problem can run with its algorithm, before any run.

    With several problems, one that its algorithm cannot run fails on its own and the others still run.
    """
    refused: list[ConfigurationError] = []
    for item in selections:
        block = overrides.get(item.spec.key) or {}
        try:
            n_obj = int(cast(int, block.get("n_obj") or item.n_obj))
            _check_algorithm_runs(str(block.get("algorithm", algorithm)), n_obj=n_obj, encoding=item.spec.encoding)
        except ConfigurationError as error:
            refused.append(error)
    if refused and len(refused) == len(selections):
        raise refused[0]


__all__ = ["check_algorithm_problems", "run_preflight_checks"]
