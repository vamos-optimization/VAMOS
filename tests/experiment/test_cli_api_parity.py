"""The top-level command line and ``vamos.optimize`` resolve the same run.

VAMOS 2.0: both build the configuration of a built-in algorithm in ``engine.algorithm.config.defaults``. Until
then each had its own tables, and this test listed their differences: the result mode of most algorithms, the
operators of binary and integer problems and NSGA-II's swap probability. Nothing runs: the test stops each path
once its configuration is built.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest

import vamos
from vamos.engine.algorithm.catalog import POPULATION_FREE_ALGORITHMS
from vamos.experiment import execution, unified
from vamos.experiment.artifacts.specs import RunSpecInputs, build_run_specs
from vamos.experiment.cli.main import _run_standard_cli
from vamos.foundation.problem.registry import make_problem_selection

BUDGET = 600
SEED = 3
# A population each lattice-based algorithm accepts for the problem's objectives.
POPULATIONS = {
    "zdt1": 40,
    "dtlz2": 91,
    "bin_knapsack": 40,
    "int_alloc": 40,
    "kroa100": 40,
    "mixed_design": 40,
    "sphere": 40,
    "tsp_kroa100": 40,
}
ALGORITHMS = sorted(vamos.algorithms.available_algorithms())
ENCODINGS = {
    "zdt1": "real",
    "dtlz2": "real",
    "bin_knapsack": "binary",
    "int_alloc": "integer",
    "kroa100": "permutation",
    "mixed_design": "mixed",
    "sphere": "real",
    "tsp_kroa100": "permutation",
}
# Algorithms for real variables only, or for real and mixed ones.
REAL_ONLY = {"gde3", "pps", "top"}
REAL_AND_MIXED = {"smpso"}
# The algorithms for one objective have a problem of their encoding, which the others leave out.
ONE_OBJECTIVE = {
    "de": "sphere",
    "shade": "sphere",
    "lshade": "sphere",
    "cmaes": "sphere",
    "pso": "sphere",
    "ga": "sphere",
    "cro": "sphere",
    "crosl": "sphere",
    "ils": "tsp_kroa100",
    "sa": "tsp_kroa100",
    "vns": "tsp_kroa100",
    "tabu": "tsp_kroa100",
}


class _Built(Exception):
    """Raised by the patched runners once the configuration is built, so nothing runs."""

    def __init__(self, config: Any) -> None:
        super().__init__("configuration built")
        self.config = config


def _cli_config(problem: str, algorithm: str, output: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, object]:
    def built(request: Any, **_kwargs: Any) -> None:
        raise _Built(request.algorithm_config)

    monkeypatch.setattr(execution, "prepare_run", built)
    argv = [
        f"--problem={problem}",
        f"--algorithm={algorithm}",
        f"--population-size={POPULATIONS[problem]}",
        f"--max-evaluations={BUDGET}",
        f"--seed={SEED}",
        "--engine=numpy",
        f"--output-root={output}",
    ]
    with pytest.raises(_Built) as captured:
        _run_standard_cli(argv)
    return dict(captured.value.config.to_dict())


def _api_config(problem: str, algorithm: str, monkeypatch: pytest.MonkeyPatch) -> dict[str, object]:
    def built(config: Any, *_args: Any, **_kwargs: Any) -> None:
        raise _Built(config.algorithm_config)

    monkeypatch.setattr(unified, "_run_config", built)
    # ILS has no population: optimize rejects pop_size, and the command line, whose option has a default, ignores it.
    sizes = {} if algorithm in POPULATION_FREE_ALGORITHMS else {"pop_size": POPULATIONS[problem]}
    with pytest.raises(_Built) as captured:
        vamos.optimize(problem, algorithm=algorithm, max_evaluations=BUDGET, seed=SEED, engine="numpy", **sizes)
    return dict(captured.value.config.to_dict())


def _resolved_spec(problem: str, algorithm: str, config: Mapping[str, object]) -> dict[str, Any]:
    """The resolved specification of a run with this configuration; every other fact is the same for both paths."""
    selection = make_problem_selection(problem)
    _, resolved = build_run_specs(
        RunSpecInputs(
            problem_built_in=True,
            problem_label=problem,
            problem_kwargs=None,
            n_var_requested=None,
            n_obj_requested=None,
            n_var=selection.n_var,
            n_obj=selection.n_obj,
            encoding=ENCODINGS[problem],
            algorithm_requested=algorithm,
            algorithm=algorithm,
            algorithm_config=config,
            algorithm_config_explicit=False,
            max_evaluations_requested=BUDGET,
            termination=("max_evaluations", BUDGET),
            pop_size_requested=POPULATIONS[problem],
            resolved_pop_size=POPULATIONS[problem],
            engine_requested="numpy",
            engine="numpy",
            eval_strategy="serial",
            seed_requested=SEED,
            seed=SEED,
            default_sources={},
        )
    )
    return resolved


def _flat(value: object, prefix: str = "") -> dict[str, object]:
    if isinstance(value, Mapping):
        flat: dict[str, object] = {}
        for key, item in value.items():
            flat.update(_flat(item, f"{prefix}{key}."))
        return flat
    return {prefix[:-1]: value}


ABSENT = "absent"


def _differences(cli: Mapping[str, object], api: Mapping[str, object]) -> dict[str, tuple[object, object]]:
    return {
        key: (cli.get(key, ABSENT), api.get(key, ABSENT))
        for key in sorted(set(cli) | set(api))
        if cli.get(key, ABSENT) != api.get(key, ABSENT)
    }


def _supports(algorithm: str, problem: str) -> bool:
    if algorithm in ONE_OBJECTIVE or problem in ONE_OBJECTIVE.values():
        return ONE_OBJECTIVE.get(algorithm) == problem
    encoding = ENCODINGS[problem]
    return encoding == "real" or (algorithm not in REAL_ONLY and (encoding == "mixed" or algorithm not in REAL_AND_MIXED))


@pytest.mark.parametrize(
    ("algorithm", "problem"), [(name, problem) for name in ALGORITHMS for problem in sorted(POPULATIONS) if _supports(name, problem)]
)
def test_cli_and_optimize_resolve_the_same_config(algorithm: str, problem: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cli = _flat(_resolved_spec(problem, algorithm, _cli_config(problem, algorithm, tmp_path, monkeypatch)))
    api = _flat(_resolved_spec(problem, algorithm, _api_config(problem, algorithm, monkeypatch)))

    assert _differences(cli, api) == {}


@pytest.mark.parametrize("algorithm", ALGORITHMS)
def test_a_run_returns_its_population_unless_the_result_is_an_archive_a_set_or_one_solution(
    algorithm: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    problem = ONE_OBJECTIVE.get(algorithm, "zdt1")
    expected = "non_dominated" if algorithm in {"smpso", "pps", *ONE_OBJECTIVE} else "population"
    # CMA-ES and the algorithms that follow one solution have no result mode: they return the best one.
    assert _cli_config(problem, algorithm, tmp_path, monkeypatch).get("result_mode", "non_dominated") == expected
    assert _api_config(problem, algorithm, monkeypatch).get("result_mode", "non_dominated") == expected
