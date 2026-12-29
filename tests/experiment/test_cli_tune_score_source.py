from __future__ import annotations

import logging
from types import SimpleNamespace

import numpy as np
import pytest

import vamos.experiment.cli._tune_runtime as tune_runtime
from vamos.algorithms import NSGAIIConfig
from vamos.engine.tuning import EvalContext, Instance
from vamos.experiment.cli import tune
from vamos.experiment.cli._tune_scoring import (
    _ensure_constrained_tuning_supported,
    _force_population_result_mode,
    _population_front_for_scoring,
    _score_population_result,
)


class _FakeResult:
    def __init__(self) -> None:
        population_f = np.array(
            [
                [1.0, 1.0],
                [0.5, 2.0],
                [2.0, 0.5],
                [0.2, 0.2],
            ]
        )
        self.F = population_f.copy()
        self.data = {
            # Population result mode guarantees this top-level F/G pair is
            # row-aligned when the population payload does not embed G itself.
            "F": population_f.copy(),
            "G": np.array([[0.0], [0.0], [0.0], [1.0]]),
            "population": {"F": population_f.copy()},
            "_tuning_n_constraints": 1,
        }


def test_population_front_for_scoring_filters_infeasible_population_rows() -> None:
    front = _population_front_for_scoring(_FakeResult())

    expected = np.array(
        [
            [1.0, 1.0],
            [0.5, 2.0],
            [2.0, 0.5],
        ]
    )
    assert front.shape == expected.shape
    assert {tuple(row) for row in front.tolist()} == {tuple(row) for row in expected.tolist()}


def test_population_front_for_scoring_rejects_misaligned_constraint_fallback() -> None:
    result = _FakeResult()
    result.data["F"] = np.array([[0.0, 0.0]])

    with pytest.raises(RuntimeError, match="top-level F to align with population F"):
        _population_front_for_scoring(result)


def test_population_embedded_constraints_do_not_require_top_level_population_result() -> None:
    result = _FakeResult()
    population_g = result.data.pop("G")
    result.data["population"]["G"] = population_g
    # Model archive-backed top-level result semantics such as SMPSO leaders.
    result.data["F"] = np.array([[0.0, 0.0]])

    front = _population_front_for_scoring(result)

    expected = np.array(
        [
            [1.0, 1.0],
            [0.5, 2.0],
            [2.0, 0.5],
        ]
    )
    assert front.shape == expected.shape
    assert {tuple(row) for row in front.tolist()} == {tuple(row) for row in expected.tolist()}


def test_successful_empty_feasible_front_scores_zero_not_failure_score() -> None:
    result = _FakeResult()
    result.data["G"] = np.ones((4, 1))

    score = _score_population_result(result, [10.0, 10.0], runtime_penalty=0.0, failure_score=-7.0)

    assert score == 0.0


def test_failed_tuning_run_uses_failure_score() -> None:
    result = _FakeResult()
    result.data["_tuning_failed"] = True

    score = _score_population_result(result, [10.0, 10.0], runtime_penalty=0.0, failure_score=-7.0)

    assert score == -7.0


def test_cli_tuning_forces_population_result_mode() -> None:
    cfg = NSGAIIConfig.default(pop_size=20, n_var=10)
    forced = _force_population_result_mode(cfg)

    assert forced.to_dict()["result_mode"] == "population"
    assert cfg.to_dict()["result_mode"] != "population"


@pytest.mark.parametrize("algorithm_name", ["agemoea", "rvea", "nsgaii"])
def test_constrained_cli_tuning_accepts_population_aligned_algorithms(algorithm_name: str) -> None:
    _ensure_constrained_tuning_supported(algorithm_name, 1)


def test_a_failed_run_in_another_process_is_a_failure_too() -> None:
    # A parallel race sends the evaluator to its processes; there, a failure raised another error, which hid its cause.
    wrapper = pytest.importorskip("joblib.externals.loky.cloudpickle_wrapper")
    evaluate = tune_runtime.make_evaluator("zdt1", 5, 2, "nsgaii", 10, None, False, 0.0, 0.0, logger=lambda: logging.getLogger("test"))
    context = EvalContext(instance=Instance(name="zdt1", n_var=5, kwargs={}), seed=0, budget=50)
    assert np.isnan(wrapper.loads(wrapper.dumps(evaluate))({"crossover": "nope"}, context))


def _grammar_task(algorithm: str, *, without: set[str] | None = None) -> SimpleNamespace:
    from vamos.engine.tuning.grammar import builtin_parameter_space
    from vamos.engine.tuning.grammar.view import to_param_space

    space = builtin_parameter_space(algorithm)
    return SimpleNamespace(
        param_space=to_param_space(space.without(without or set())), instances=[Instance("zdt1", 30)], seeds=[7], budget_per_run=5000
    )


def test_persistent_optuna_study_name_carries_the_space_hash() -> None:
    # The hash of the searched space replaces the hand-bumped _v1 ... _v3 suffix: a changed space is a new study.
    args = tune._parse_args(["--optuna-study-name", "legacy-study", "--algorithm", "nsgaii"])
    task = _grammar_task("nsgaii")
    sha = task.param_space.grammar.identity.sha256

    actual = tune_runtime._versioned_optuna_study_name(args, task)

    assert actual.startswith(f"legacy-study__vamos_cli_final_population_hv_{sha[:16]}_")
    other = tune_runtime._versioned_optuna_study_name(args, _grammar_task("nsgaii", without={"external_archive"}))
    assert other != actual and other.startswith("legacy-study__vamos_cli_final_population_hv_")
    assert not any(actual.endswith(f"_v{version}") for version in range(1, 10))


def test_default_persistent_optuna_study_name_also_carries_the_space_hash() -> None:
    args = tune._parse_args(["--algorithm", "nsgaii", "--backend", "optuna", "--seed", "7"])
    task = _grammar_task("nsgaii")
    sha = task.param_space.grammar.identity.sha256

    actual = tune_runtime._versioned_optuna_study_name(args, task)

    assert actual.startswith(f"tune_zdt1_nsgaii_optuna_7__vamos_cli_final_population_hv_{sha[:16]}_")


def test_smpso_tuning_keeps_its_leaders_result_mode() -> None:
    from vamos.algorithms import SMPSOConfig

    cfg = SMPSOConfig.default(pop_size=20, n_var=10)

    assert tune_runtime._tuning_config(cfg, "smpso", 2).to_dict()["result_mode"] == "non_dominated"
    assert tune_runtime._tuning_config(NSGAIIConfig.default(pop_size=20, n_var=10), "nsgaii", 2).to_dict()["result_mode"] == "population"


def test_persistent_optuna_study_name_separates_smpso_leader_scoring() -> None:
    args = tune._parse_args(["--optuna-study-name", "study", "--algorithm", "smpso"])
    task = _grammar_task("smpso")
    sha = task.param_space.grammar.identity.sha256

    assert tune_runtime._versioned_optuna_study_name(args, task).startswith(f"study__vamos_cli_leaders_hv_{sha[:16]}_")


@pytest.mark.parametrize(("algorithm_name", "n_constraints", "expected"), [("smpso", 0, True), ("smpso", 2, False), ("nsgaii", 0, False)])
def test_only_unconstrained_smpso_runs_are_scored_on_their_leaders(algorithm_name: str, n_constraints: int, expected: bool) -> None:
    # The leaders archive carries no constraint values, so constrained SMPSO keeps scoring its swarm with population G.
    assert tune_runtime._scores_leaders(algorithm_name, n_constraints) is expected


def test_moead_tuning_runs_three_objective_problems_whatever_the_sampled_population() -> None:
    from vamos.engine.tuning.racing.bridge import build_moead_config_space
    from vamos.engine.tuning.racing.tuning_task import EvalContext, Instance

    warnings: list[str] = []
    logger = SimpleNamespace(warning=lambda message, **_: warnings.append(message))
    evaluate = tune_runtime.make_evaluator("dtlz2", 12, 3, "moead", 100, None, False, 0.0, -1.0, logger=lambda: logger)
    assignment = {**build_moead_config_space().sample(np.random.default_rng(3)), "pop_size": 60}

    score = evaluate(assignment, EvalContext(instance=Instance("dtlz2", 12, {"n_obj": 3}), seed=1, budget=120))

    assert warnings == [] and score != -1.0
