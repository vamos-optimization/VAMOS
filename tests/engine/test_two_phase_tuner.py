"""The screening of ``TwoPhaseTuner``: what a failed evaluation scores, and what its history records."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest

from vamos.engine.tuning import EvalContext, Instance, ParamSpace, Real, TuningTask, TwoPhaseScenario, TwoPhaseTuner

FAILURES = {"nan": math.nan, "inf": math.inf, "-inf": -math.inf, "exception": None}


class _Evaluator:
    """Scores ``x``, which is also the best direction, and fails for the ``x`` in the middle of the range."""

    def __init__(self, failure: str, *, maximize: bool = True, checkpoint: bool = False) -> None:
        self.failure = failure
        self.sign = 1.0 if maximize else -1.0
        self.checkpoint = checkpoint

    def __call__(self, config: dict[str, Any], ctx: EvalContext) -> Any:
        if fails(config):
            if FAILURES[self.failure] is None:
                raise RuntimeError("this configuration cannot run")
            score = FAILURES[self.failure]
        else:
            score = self.sign * (config["x"] + 0.001 * ctx.seed)
        return (score, "checkpoint") if self.checkpoint else score


def fails(config: dict[str, Any]) -> bool:
    return 0.45 < config["x"] < 0.75


def _tuner(seed: int, *, n_jobs: int = 1, **task: Any) -> TwoPhaseTuner:
    space = ParamSpace({"x": Real("x", 0.0, 1.0)})
    scenario = TwoPhaseScenario(
        phase1_configs=30, phase1_budgets=(5, 8), phase1_min_survivors=5, phase2_max_experiments=60, n_jobs=n_jobs, verbose=False
    )
    return TwoPhaseTuner(TuningTask("t", space, [Instance("a", 1)], [0, 1, 2], 10, **task), scenario, seed=seed)


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("maximize", [True, False])
@pytest.mark.parametrize("failure", FAILURES)
def test_screening_drops_the_configurations_that_fail(failure: str, maximize: bool, seed: int) -> None:
    survivors, history = _tuner(seed, maximize=maximize)._run_screening(_Evaluator(failure, maximize=maximize), False)

    ranked = sorted((trial.config["x"] for trial in history if not fails(trial.config)), reverse=True)
    assert len(ranked) >= 5
    assert sorted((config["x"] for config in survivors), reverse=True)[:5] == ranked[:5]
    best, _ = _tuner(seed, maximize=maximize).run(_Evaluator(failure, maximize=maximize))
    assert best["x"] == ranked[0]


@pytest.mark.parametrize("n_jobs", [1, 2])
@pytest.mark.parametrize("failure", ["nan", "exception"])
def test_a_failed_screening_evaluation_scores_the_failure_score_of_the_task(failure: str, n_jobs: int) -> None:
    evaluator = _Evaluator(failure, checkpoint=True)
    _, history = _tuner(3, n_jobs=n_jobs, maximize=True, failure_score=-7.0)._run_screening(evaluator, False)

    assert any(fails(trial.config) for trial in history)
    for trial in history:
        assert trial.details["phase"] == "screening"
        if fails(trial.config):
            assert trial.score == -7.0
            assert trial.details["failed_evaluations"] == 3
        else:
            assert trial.score == pytest.approx(trial.config["x"] + 0.001)
            assert trial.details["failed_evaluations"] == 0


def test_the_screening_history_uses_the_aggregator_of_the_task() -> None:
    _, history = _tuner(3, maximize=True, aggregator=lambda scores: float(np.max(scores)))._run_screening(_Evaluator("nan"), False)

    trial = next(trial for trial in history if not fails(trial.config))
    assert trial.score == pytest.approx(trial.config["x"] + 0.002)
