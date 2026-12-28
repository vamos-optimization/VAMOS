"""The finisher and the validation of ``vamos tune`` take their candidates in the order of the search, not of raw scores."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from vamos.engine.tuning import Instance, ParamSpace, RacingTuner, Real, Scenario, TrialResult, TuningTask
from vamos.experiment.cli._tune_post import rank_history_topk, run_statistical_finisher

_SPACE = ParamSpace(params={"x": Real("x", 0.0, 1.0)})


def _task(seeds: int = 10) -> TuningTask:
    return TuningTask("scales", _SPACE, [Instance("large", 1), Instance("small", 1)], list(range(seeds)), 10)


def _evaluate(config: dict[str, Any], ctx: Any) -> float:
    """Two instances whose scores differ by a factor of 100, both better with a larger ``x``."""
    scale = 100.0 if ctx.instance.name == "large" else 1.0
    noise = np.random.default_rng([ctx.seed, round(config["x"] * 1e6)]).normal()
    return scale * (0.5 + 0.1 * config["x"]) + 0.02 * noise


def _xs(history: list[TrialResult], k: int = 1000) -> list[float]:
    return [row["config"]["x"] for row in rank_history_topk(history, _SPACE, k)]


def _trial(x: float, score: float, **details: Any) -> TrialResult:
    return TrialResult(int(x * 100), {"x": x}, score, details)


@pytest.mark.parametrize("max_experiments", [2000, 97, 61])
@pytest.mark.parametrize("seed", range(5))
def test_race_ranks_its_choice_first_and_the_eliminated_last(seed: int, max_experiments: int) -> None:
    tuner = RacingTuner(
        _task(), Scenario(max_experiments=max_experiments, verbose=False), seed=seed, max_initial_configs=20, initial_configs=[]
    )
    best, history = tuner.run(_evaluate)
    alive = {trial.config["x"]: trial.details["alive"] for trial in history}
    evaluations = {trial.config["x"]: trial.details["num_evals"] for trial in history}

    ranked = _xs(history)

    assert ranked[0] == best["x"]
    assert [alive[x] for x in ranked] == sorted(alive.values(), reverse=True)
    eliminated = [evaluations[x] for x in ranked if not alive[x]]
    assert eliminated == sorted(eliminated, reverse=True)


@pytest.mark.parametrize("max_experiments", [2000, 105], ids=["all-levels", "stopped-before-the-last-level"])
@pytest.mark.parametrize("seed", range(3))
def test_multi_fidelity_race_ranks_its_choice_first_and_the_eliminated_last(seed: int, max_experiments: int) -> None:
    levels = (5, 10, 20)
    scenario = Scenario(max_experiments=max_experiments, verbose=False, use_multi_fidelity=True, fidelity_levels=levels)

    def evaluate(config: dict[str, Any], ctx: Any) -> float:
        # A level's scores are lower than the previous level's, and those of the first say little about the others.
        misleading = 50.0 * (config["x"] * 1000 % 1) if ctx.budget == levels[0] else 0.0
        return _evaluate(config, ctx) - ctx.budget + misleading

    best, history = RacingTuner(_task(2), scenario, seed=seed, max_initial_configs=20, initial_configs=[]).run(evaluate)
    alive = {trial.config["x"]: trial.details["alive"] for trial in history}
    played_last_level = any(trial.details["num_final_evals"] for trial in history)

    ranked = _xs(history)

    assert played_last_level == (max_experiments == 2000)
    assert 1 < sum(alive.values()) < len(alive)
    assert ranked[0] == best["x"]
    assert [alive[x] for x in ranked] == sorted(alive.values(), reverse=True)


def test_survivors_of_an_unfinished_stage_are_compared_on_the_blocks_they_share() -> None:
    tuner = RacingTuner(_task(1), Scenario(max_experiments=3, verbose=False), seed=0, max_initial_configs=2, initial_configs=[])
    best, history = tuner.run(_evaluate)
    by_evaluations = sorted(history, key=lambda trial: trial.details["num_evals"])

    assert [trial.details["num_evals"] for trial in by_evaluations] == [1, 2]
    assert all(trial.details["alive"] for trial in history)
    # Both played the first block, so that block decides, whichever of the two played another one.
    assert _xs(history) == sorted((trial.config["x"] for trial in history), reverse=True)
    assert _xs(history)[0] == best["x"]


def test_finisher_receives_the_configuration_that_the_race_returned() -> None:
    tuner = RacingTuner(_task(), Scenario(max_experiments=2000, verbose=False), seed=0, max_initial_configs=20, initial_configs=[])
    best, history = tuner.run(_evaluate)
    task = tuner.task

    result = run_statistical_finisher(
        candidates=rank_history_topk(history, _SPACE, 3),
        eval_fn=_evaluate,
        instances=list(task.instances),
        seeds=list(task.seeds),
        budget=10,
        aggregator=task.aggregator,
        alpha=0.05,
        min_blocks=3,
        failure_score=0.0,
        use_friedman=False,
    )

    assert result is not None
    assert result["winner_config"] == best


@pytest.mark.parametrize(
    ("history", "expected"),
    [
        pytest.param(
            [
                _trial(0.1, 0.9, state="PRUNED", fidelity_trace=[{}]),
                _trial(0.2, 0.8, state="PRUNED", fidelity_trace=[{}, {}]),
                _trial(0.3, 0.4, state="COMPLETE", fidelity_trace=[{}, {}, {}]),
                _trial(0.4, 0.5, state="COMPLETE", fidelity_trace=[{}, {}, {}]),
            ],
            [0.4, 0.3, 0.2, 0.1],
            id="optuna-pruned-trials-last",
        ),
        pytest.param(
            [_trial(0.1, 0.9, budget=10), _trial(0.2, 0.4, budget=90), _trial(0.3, 0.5, budget=90), _trial(0.4, 0.7, budget=30)],
            [0.3, 0.2, 0.4, 0.1],
            id="smac3-and-bohb-larger-budget-first",
        ),
        pytest.param(
            [
                _trial(0.1, 0.9, state="COMPLETE", evaluations=2, irace_elite_rank=None),
                _trial(0.2, 0.4, state="COMPLETE", evaluations=9, irace_elite_rank=2),
                _trial(0.3, 0.3, state="COMPLETE", evaluations=9, irace_elite_rank=1),
                _trial(0.4, 0.2, state="COMPLETE", evaluations=5, irace_elite_rank=None),
            ],
            [0.3, 0.2, 0.4, 0.1],
            id="irace-elites-first",
        ),
        pytest.param(
            [_trial(0.1, 0.2, evaluations=4), _trial(0.2, float("nan"), evaluations=4), _trial(0.3, 0.6, evaluations=4)],
            [0.3, 0.1, 0.2],
            id="random-by-score-nan-last",
        ),
    ],
)
def test_history_is_ranked_by_what_the_search_completed(history: list[TrialResult], expected: list[float]) -> None:
    assert _xs(history) == expected


def test_a_repeated_configuration_keeps_its_best_placed_trial() -> None:
    history = [_trial(0.1, 0.9, budget=10), _trial(0.2, 0.5, budget=90), _trial(0.1, 0.3, budget=90)]

    rows = rank_history_topk(history, _SPACE, 5)

    assert [(row["config"]["x"], row["score"]) for row in rows] == [(0.2, 0.5), (0.1, 0.3)]
