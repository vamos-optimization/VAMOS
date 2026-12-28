"""Multi-fidelity racing whose experiment budget runs out before its last level says which levels it ran."""

from __future__ import annotations

import json
import logging
from argparse import Namespace
from pathlib import Path
from typing import Any

import pytest

from vamos.engine.tuning.racing.core import RacingTuner
from vamos.engine.tuning.racing.param_space import ParamSpace, Real
from vamos.engine.tuning.racing.random_search_tuner import TrialResult
from vamos.engine.tuning.racing.scenario import Scenario
from vamos.engine.tuning.racing.tuning_task import Instance, TuningTask
from vamos.experiment.cli._tune_post import persist_artifacts

# Ten configurations on two blocks: 20 experiments at the first level, 5 configurations and 10 at the second, 2 and 4 at the last.
LEVELS = (100, 300, 900)


def _task() -> TuningTask:
    return TuningTask(
        name="t",
        param_space=ParamSpace(params={"q": Real("q", 0.0, 1.0)}),
        instances=[Instance("a", 1), Instance("b", 1)],
        seeds=[0],
        budget_per_run=900,
        maximize=True,
    )


def _race(max_experiments: int) -> tuple[dict[str, Any], list[TrialResult], list[int]]:
    budgets: list[int] = []

    def evaluate(config: dict[str, Any], ctx: Any) -> float:
        budgets.append(ctx.budget)
        return float(config["q"])

    scenario = Scenario(
        max_experiments=max_experiments,
        use_multi_fidelity=True,
        fidelity_levels=LEVELS,
        fidelity_promotion_ratio=0.5,
        fidelity_min_configs=1,
        verbose=True,
    )
    initial = [{"q": (index + 1) / 10} for index in range(10)]
    best, history = RacingTuner(_task(), scenario, seed=0, max_initial_configs=10, initial_configs=initial).run(evaluate)
    return best, history, sorted(set(budgets))


@pytest.mark.parametrize(("max_experiments", "levels"), [(33, 2), (29, 1), (20, 1)])
def test_an_exhausted_budget_names_the_levels_it_paid(max_experiments: int, levels: int, caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO)

    best, history, budgets = _race(max_experiments)

    assert best == {"q": 1.0} and budgets == list(LEVELS[:levels])
    assert f"after {levels} of 3 fidelity levels, with {LEVELS[levels - 1]} evaluations per run." in caplog.text
    warnings = [record.getMessage() for record in caplog.records if record.levelno == logging.WARNING]
    assert len(warnings) == 1
    assert f"the experiment budget of {max_experiments} does not pay for fidelity level {levels + 1} of 3" in warnings[0]
    assert f"chosen by its runs of {LEVELS[levels - 1]} evaluations, not of 900" in warnings[0]
    assert max(history, key=lambda trial: trial.score).details["fidelity_budgets"] == list(LEVELS[:levels])


def test_a_budget_for_every_level_gives_no_warning(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO)

    best, history, budgets = _race(34)

    assert best == {"q": 1.0} and budgets == list(LEVELS)
    assert "after 3 of 3 fidelity levels, with 900 evaluations per run." in caplog.text
    assert not [record for record in caplog.records if record.levelno == logging.WARNING]
    reached = {trial.config["q"]: trial.details["fidelity_budgets"] for trial in history}
    assert (reached[0.1], reached[0.6], reached[1.0]) == ([100], [100, 300], [100, 300, 900])


def test_a_budget_below_the_first_level_is_named() -> None:
    with pytest.raises(RuntimeError, match=r"ran nothing: the experiment budget of 19 .* level 1 of 3 .* needs 20 experiments"):
        _race(19)


@pytest.mark.parametrize(("max_experiments", "levels"), [(34, 3), (33, 2), (20, 1)])
def test_the_summary_gives_the_levels_and_the_budget_of_the_choice(max_experiments: int, levels: int, tmp_path: Path) -> None:
    best, history, _ = _race(max_experiments)

    summary = _summary(best, history, tmp_path)

    assert summary["budget_per_run"] == 900
    assert summary["fidelity_levels_run"] == list(LEVELS[:levels])
    assert summary["best_config_budget"] == LEVELS[levels - 1]


def test_the_summary_gives_the_budget_of_a_choice_left_at_an_earlier_level(tmp_path: Path) -> None:
    # The statistical finisher chooses among all the configurations tried, not only those of the last level.
    trials = [
        TrialResult(trial_id=0, config={"q": 0.5}, score=0.5, details={"fidelity_budgets": [100, 300]}),
        TrialResult(trial_id=1, config={"q": 0.7}, score=0.7, details={"fidelity_budgets": [100, 300, 900]}),
    ]

    summary = _summary(trials[0].config, trials, tmp_path)

    assert (summary["fidelity_levels_run"], summary["best_config_budget"]) == ([100, 300, 900], 300)


def test_the_summary_of_another_search_has_no_levels(tmp_path: Path) -> None:
    trial = TrialResult(trial_id=0, config={"q": 0.5}, score=0.5)

    assert {"fidelity_levels_run", "best_config_budget"}.isdisjoint(_summary(trial.config, [trial], tmp_path))


def _summary(best: dict[str, Any], history: list[TrialResult], root: Path) -> dict[str, Any]:
    options = dict(backend="racing", problem="zdt1", algorithm="nsgaii", n_var=6, n_obj=2, seed=0, pop_size=20)
    args = Namespace(**options, aggregate_mode="mean", runtime_penalty=0.0, failure_score=0.0)
    persist_artifacts(root, args, _task(), best, history, elapsed_seconds=0.0, resolved_jobs=1, available_backends_fn=dict)
    payload: dict[str, Any] = json.loads((root / "tuning_summary.json").read_text(encoding="utf-8"))
    return payload
