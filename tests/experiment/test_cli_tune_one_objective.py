"""``vamos tune`` with one objective: a run scores its best feasible objective with the sign changed, not a hypervolume.

VAMOS 1.6.0 scored the hypervolume up to the default reference point, 10, so every configuration whose best
objective was above 10 had the same score, 0.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from vamos.algorithms import config_from_values
from vamos.engine.tuning import EvalContext, Instance
from vamos.engine.tuning.grammar import builtin_parameter_space
from vamos.exceptions import ConfigurationError
from vamos.experiment.cli import _tune_runtime as tune_runtime
from vamos.experiment.cli import _tune_scoring as scoring
from vamos.experiment.cli import tune
from vamos.experiment.unified import optimize
from vamos.foundation.problem.registry import make_problem_selection
from vamos.foundation.quality_indicators.hypervolume import hypervolume
from vamos.foundation.quality_indicators.pareto import pareto_filter

FAILURE = -1e30


def _evaluator(problem: str, algorithm: str, *, n_var: int, warm: bool = False) -> Any:
    return tune_runtime.make_evaluator(
        problem, n_var, 1, algorithm, 20, None, warm, 0.0, FAILURE, logger=lambda: logging.getLogger("test"), fixed_assignment=None
    )


def _context(problem: str, n_var: int, budget: int = 200, seed: int = 0, **level: Any) -> EvalContext:
    return EvalContext(instance=Instance(name=problem, n_var=n_var, kwargs={}), seed=seed, budget=budget, **level)


def _draws(space: str, count: int) -> list[dict[str, Any]]:
    rng = np.random.default_rng(4)
    return [builtin_parameter_space(space).sample(rng) for _ in range(count)]


@pytest.mark.parametrize("algorithm", ["nsgaii", "spea2", "de", "ga", "cmaes", "crosl"])
def test_the_configurations_have_different_scores(algorithm: str) -> None:
    evaluate = _evaluator("rastrigin", algorithm, n_var=10)
    scores = [evaluate(values, _context("rastrigin", 10)) for values in _draws(algorithm, 3)]
    assert len(set(scores)) == 3 and max(scores) < -10.0  # Beyond the reference point of the hypervolume.


@pytest.mark.parametrize(
    ("space", "problem", "n_var"), [("de", "ackley", 10), ("ils_permutation", "qap_tai12a", 12), ("sa_permutation", "tsp_kroa100", 100)]
)
def test_the_score_is_the_objective_that_optimize_returns(space: str, problem: str, n_var: int) -> None:
    values = _draws(space, 1)[0]
    score = _evaluator(problem, space, n_var=n_var)(values, _context(problem, n_var, budget=3000, seed=5))
    config = config_from_values(space, values, pop_size=20)
    instance = make_problem_selection(problem, n_var=n_var).instantiate()
    algorithm = builtin_parameter_space(space).algorithm
    result = optimize(instance, algorithm=algorithm, algorithm_config=config, max_evaluations=3000, seed=5, engine="numpy")
    assert score == -result.F[0, 0]


def test_the_scores_with_several_objectives_are_still_hypervolumes() -> None:
    F = np.array([[0.1, 0.9], [0.5, 0.5], [0.6, 0.6], [2.0, 0.0]])
    result = SimpleNamespace(data={"population": {"F": F}, "_elapsed_s": 0.0})
    front = pareto_filter(F[:3], return_indices=False)
    assert scoring._score_population_result(result, [1.1, 1.1], 0.0, FAILURE) == hypervolume(front, np.array([1.1, 1.1]))


def _result(F: Any, G: Any = None, n_constraints: int = 0) -> Any:
    data = {"F": np.asarray(F, dtype=float), "G": None if G is None else np.asarray(G, dtype=float), "_elapsed_s": 1.0}
    return SimpleNamespace(data={**data, "_tuning_n_constraints": n_constraints})


def test_only_feasible_solutions_count() -> None:
    result = _result([[1.0], [3.0], [2.0]], [[0.5, 0.0], [0.0, 0.0], [0.0, -1.0]], n_constraints=2)
    assert scoring._score_best_objective(result, 0.0, FAILURE) == -2.0


def test_a_run_without_a_feasible_solution_has_the_failure_score() -> None:
    assert scoring._score_best_objective(_result([[1.0], [3.0]], [0.5, 0.1], n_constraints=1), 0.0, FAILURE) == FAILURE
    assert scoring._score_best_objective(_result(np.empty((0, 1))), 0.0, FAILURE) == FAILURE
    assert scoring._score_best_objective(_result([[np.nan], [np.inf]]), 0.0, FAILURE) == FAILURE


def test_a_result_of_a_constrained_problem_must_have_its_constraints() -> None:
    with pytest.raises(RuntimeError, match="constraint values"):
        scoring._score_best_objective(_result([[1.0]], n_constraints=1), 0.0, FAILURE)


def test_the_runtime_penalty_is_subtracted_here_too() -> None:
    assert scoring._score_best_objective(_result([[2.0]]), 3.0, FAILURE) == pytest.approx(-2.0 - 3.0 * np.log(2.0))


def test_the_lower_budgets_of_a_race_score_the_objective_too() -> None:
    evaluate = _evaluator("rastrigin", "nsgaii", n_var=10, warm=True)
    values = _draws("nsgaii", 1)[0]
    low, checkpoint = evaluate(values, _context("rastrigin", 10, budget=200))
    high, _ = evaluate(values, _context("rastrigin", 10, budget=600, fidelity_level=1, previous_budget=200, checkpoint=checkpoint))
    assert low < high < 0.0


# The options of the command.


def _args(*options: str) -> Any:
    return tune._parse_args(["--problem", "rastrigin", *options])


def test_a_reference_point_with_one_objective_is_refused(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        _args("--algorithm", "nsgaii", "--n-obj", "1", "--ref-point", "50")
    message = " ".join(capsys.readouterr().err.split())
    assert "--ref-point is for the hypervolume of several objectives" in message and "Leave it out" in message


def test_a_failure_scores_worse_than_any_objective_value() -> None:
    assert _args("--algorithm", "nsgaii", "--n-obj", "1").failure_score == FAILURE
    assert _args("--algorithm", "nsgaii", "--n-obj", "1", "--failure-score=-5e6").failure_score == -5e6
    assert _args("--algorithm", "nsgaii").failure_score == 0.0  # No hypervolume is below 0.


def test_the_algorithms_for_one_objective_take_one_without_being_told(capsys: pytest.CaptureFixture[str]) -> None:
    assert (_args("--algorithm", "de").n_obj, _args("--algorithm", "nsgaii").n_obj) == (1, 2)
    with pytest.raises(SystemExit):
        _args("--algorithm", "ils_permutation", "--n-obj", "2")
    assert "ils_permutation takes one objective" in " ".join(capsys.readouterr().err.split())
    with pytest.raises(SystemExit):
        _args("--algorithm", "smsemoa", "--n-obj", "1")
    assert "smsemoa takes at least 2 objectives" in " ".join(capsys.readouterr().err.split())


def _study_name(*options: str) -> str:
    args = _args("--backend", "optuna", "--optuna-storage", "sqlite:///tune.db", *options)
    space = tune_runtime.BUILDERS[args.algorithm]().to_param_space()
    instances = [Instance(name=args.problem, n_var=args.n_var, kwargs={})]
    return tune_runtime._versioned_optuna_study_name(
        args, tune_runtime.build_task(args, space, budget_per_run=args.budget, instances=instances)
    )


@pytest.mark.parametrize("algorithm", ["nsgaii", "smpso"])
def test_a_study_of_one_objective_has_its_own_contract(algorithm: str) -> None:
    assert "__vamos_cli_best_objective_" in _study_name("--algorithm", algorithm, "--n-obj", "1")


def _tune(folder: Path, *options: str) -> dict[str, Any]:
    command = ["--problem", "rastrigin", "--n-var", "5", "--n-seeds", "2", "--n-jobs", "1", "--pop-size", "10", "--budget", "60"]
    assert tune.main([*command, "--output-dir", str(folder), "--name", "run", *options]) == 0
    summary: dict[str, Any] = json.loads((folder / "run" / "tuning_summary.json").read_text(encoding="utf-8"))
    return summary


@pytest.mark.parametrize("contract", ["__vamos_cli_final_population_hv", "__vamos_cli_leaders_hv"])
def test_a_stored_study_of_hypervolumes_is_refused(tmp_path: Path, contract: str) -> None:
    optuna = pytest.importorskip("optuna")
    storage = f"sqlite:///{(tmp_path / 'tune.db').as_posix()}"
    optuna.create_study(study_name=f"mine{contract}_0123456789abcdef_0123456789abcdef", storage=storage)
    options = ("--algorithm", "nsgaii", "--n-obj", "1", "--backend", "optuna", "--tune-budget", "2", "--optuna-storage", storage)

    with pytest.raises(ConfigurationError, match="holds hypervolumes") as error:
        _tune(tmp_path, *options, "--optuna-study-name", "mine")
    assert "--optuna-study-name" in str(error.value) and storage not in str(error.value)

    assert _tune(tmp_path, *options, "--optuna-study-name", "another")["trials_observed"] == 2
    assert _tune(tmp_path, *options, "--optuna-study-name", "another", "--tune-budget", "3")["trials_observed"] == 3  # It goes on.


@pytest.mark.parametrize("backend", ["racing", "random"])
def test_the_best_configuration_is_that_of_the_lowest_objective(tmp_path: Path, backend: str) -> None:
    summary = _tune(tmp_path, "--algorithm", "de", "--backend", backend, "--tune-budget", "8", "--no-run-statistical-finisher")
    history = json.loads((tmp_path / "run" / "tuning_history.json").read_text(encoding="utf-8"))
    scores = [trial["score"] for trial in history if np.isfinite(trial["score"])]  # A race leaves out some configurations.
    assert len(set(scores)) == len(scores) > 1 and max(scores) < 0.0
    assert summary["best_score"] == summary["best_history_score"] == max(scores)
    assert (summary["n_obj"], summary["score"]) == (1, "best_objective")
