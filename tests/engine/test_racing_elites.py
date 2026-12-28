"""The parents of the neighbours in a race with elitist restarts are its elites: the best configurations still alive."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest

import vamos.engine.tuning.racing.core as core_module
from vamos.engine.tuning.racing.core import RacingTuner
from vamos.engine.tuning.racing.elimination import select_elites
from vamos.engine.tuning.racing.param_space import ParamSpace, Real
from vamos.engine.tuning.racing.scenario import Scenario
from vamos.engine.tuning.racing.state import ConfigState
from vamos.engine.tuning.racing.tuning_task import Instance, TuningTask


def _task(*, maximize: bool = True) -> TuningTask:
    return TuningTask(
        name="t",
        param_space=ParamSpace(params={"q": Real("q", 0.0, 1.0)}),
        instances=[Instance("a", 1)],
        seeds=list(range(40)),
        budget_per_run=1,
        maximize=maximize,
        aggregator=lambda scores: float(np.mean(scores)),
    )


@pytest.mark.parametrize("maximize", [True, False])
def test_the_elites_are_the_best_alive_and_an_earlier_one_can_stop_being_so(maximize: bool) -> None:
    sign = 1.0 if maximize else -1.0
    task, scenario = _task(maximize=maximize), Scenario(max_experiments=100, use_elitist_restarts=True, elite_fraction=0.5)
    # The mean of the scores: 0.9, 0.7, 0.5 and 0.1.
    configs = [ConfigState(config_id=i, config={"q": q}, scores=[sign * q]) for i, q in enumerate((0.5, 0.9, 0.1, 0.7))]

    first = select_elites(configs, task=task, scenario=scenario)
    assert [(entry.config["q"], entry.score) for entry in first] == [(0.9, sign * 0.9), (0.7, sign * 0.7)]

    # In the next block 0.9 does badly and leaves the race, and the others stay in it.
    configs[1].alive = False
    for state, score in ((configs[0], 0.7), (configs[2], 0.1), (configs[3], 0.3)):
        state.scores.append(sign * score)

    second = select_elites(configs, task=task, scenario=scenario)
    assert [(entry.config["q"], entry.score) for entry in second] == [(0.5, pytest.approx(sign * 0.6)), (0.7, pytest.approx(sign * 0.5))]


def test_the_number_of_elites_follows_the_scenario() -> None:
    configs = [ConfigState(config_id=i, config={"q": i / 10}, scores=[i / 10]) for i in range(10)]

    def count(**options: Any) -> int:
        return len(select_elites(configs, task=_task(), scenario=Scenario(max_experiments=100, use_elitist_restarts=True, **options)))

    assert [count(elite_fraction=fraction) for fraction in (0.01, 0.3, 0.31, 1.0)] == [1, 3, 4, 10]
    assert count(elite_fraction=1.0, max_elite_archive_size=6) == 6
    assert select_elites([], task=_task(), scenario=Scenario(max_experiments=100, use_elitist_restarts=True)) == []


def test_the_neighbours_of_a_race_come_from_configurations_alive(monkeypatch: pytest.MonkeyPatch) -> None:
    scenario = Scenario(max_experiments=1500, min_survivors=2, use_elitist_restarts=True, neighbor_fraction=1.0, verbose=False)
    refills = []
    parents: list[float] = []
    refill, neighbour = core_module.refill_population, core_module.refill_population.__globals__["make_neighbor_config"]

    def spy_refill(configs: list[ConfigState], **kwargs: Any) -> int:
        alive = [state.config["q"] for state in configs if state.alive]
        parents.clear()
        next_id = refill(configs, **kwargs)
        refills.append((alive, list(parents)))
        return next_id

    def spy_neighbour(config: dict[str, Any], *args: Any) -> dict[str, Any]:
        parents.append(config["q"])
        return neighbour(config, *args)

    monkeypatch.setattr(core_module, "refill_population", spy_refill)
    monkeypatch.setitem(refill.__globals__, "make_neighbor_config", spy_neighbour)

    def evaluate(config: dict[str, Any], ctx: Any) -> float:
        noise = np.random.default_rng([ctx.seed, int(round(config["q"] * 1e9))]).normal(0.0, 0.2)
        return float(config["q"]) + float(noise)

    RacingTuner(_task(), scenario, seed=1, max_initial_configs=20).run(evaluate)

    used = [(alive, drawn) for alive, drawn in refills if drawn]
    assert len(used) > 3
    for alive, drawn in used:
        assert set(drawn) <= set(alive)
        assert len(set(drawn)) <= math.ceil(scenario.elite_fraction * len(alive))
