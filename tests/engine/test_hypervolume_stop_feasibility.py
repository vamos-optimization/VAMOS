"""The hypervolume termination counts feasible solutions only, in every algorithm."""

from __future__ import annotations

import dataclasses
from typing import Any

import numpy as np
import pytest

from vamos import make_problem, optimize
from vamos.engine.algorithm.config.defaults import build_algorithm_config
from vamos.engine.archive import ExternalArchiveConfig
from vamos.foundation.quality_indicators.hypervolume import hypervolume

from ._one_objective import ONE_OBJECTIVE, SEVERAL_OBJECTIVES, one_objective_problem, population

REFERENCE = np.array([4.0, 4.0])
BUDGET = 400
MODES = [("population", False), ("non_dominated", False), ("non_dominated", True)]


def _problem(least: float) -> Any:
    """Two objectives on the line f1 + f2 = 2 at best; a solution is feasible from ``x1 = least``."""
    return make_problem(
        lambda X: np.stack([X[:, 0] + X[:, 1:].sum(1), 2.0 - X[:, 0] + X[:, 1:].sum(1)], axis=1),
        n_var=3,
        n_obj=2,
        bounds=[(0.0, 1.0)] * 3,
        constraints=lambda X: least - X[:, :1],
        n_constraints=1,
        encoding="real",
        vectorized=True,
    )


def _run(algorithm: str, mode: str, archive: bool, least: float, target: float) -> tuple[Any, np.ndarray]:
    """A run and the objectives of the feasible rows of its result."""
    config = build_algorithm_config(algorithm, pop_size=20, n_var=3, n_obj=2, result_mode=mode, encoding="real")
    if archive:
        config = dataclasses.replace(config, external_archive=ExternalArchiveConfig())
    termination = ("hv", {"target_value": target, "reference_point": REFERENCE.tolist(), "max_evaluations": BUDGET})
    result = optimize(_problem(least), algorithm=algorithm, algorithm_config=config, termination=termination, seed=2, engine="numpy")
    return result, result.F[np.asarray(result.X)[:, 0] >= least]


@pytest.mark.parametrize(("mode", "archive"), MODES)
@pytest.mark.parametrize("algorithm", SEVERAL_OBJECTIVES)
def test_infeasible_solutions_do_not_reach_the_target(algorithm: str, mode: str, archive: bool) -> None:
    # No solution is feasible, although all of them dominate the reference point: the hypervolume is 0.
    result, feasible = _run(algorithm, mode, archive, least=2.0, target=0.5)
    assert len(feasible) == 0
    assert not result.data["hv_reached"]
    assert result.data["evaluations"] == BUDGET


@pytest.mark.parametrize("archive", [False, True])
@pytest.mark.parametrize("algorithm", SEVERAL_OBJECTIVES)
def test_the_feasible_solutions_of_a_run_that_stops_have_the_target(algorithm: str, archive: bool) -> None:
    result, feasible = _run(algorithm, "non_dominated", archive, least=0.6, target=8.4)
    assert result.data["hv_reached"]
    assert result.data["evaluations"] < BUDGET
    assert hypervolume(feasible, REFERENCE) >= 8.4


@pytest.mark.parametrize(("least", "target"), [(2.0, 0.1), (0.6, 0.35)], ids=["none-feasible", "some-feasible"])
@pytest.mark.parametrize("algorithm", ONE_OBJECTIVE)
def test_the_target_of_one_objective_needs_a_feasible_solution(algorithm: str, least: float, target: float) -> None:
    # The infeasible solutions have the lowest objectives, so they would reach the target first.
    # A generation of tabu search, when a run looks at its target, takes 500 evaluations here.
    problem, budget = one_objective_problem(algorithm, least), 5 * BUDGET
    facts = {"n_var": problem.n_var, "n_obj": 1, "encoding": problem.encoding, "result_mode": "non_dominated"}
    config = build_algorithm_config(algorithm, **facts, **population(algorithm, 20))
    termination = ("hv", {"target_value": target, "reference_point": [1.0], "max_evaluations": budget})
    result = optimize(problem, algorithm=algorithm, algorithm_config=config, termination=termination, seed=2, engine="numpy")
    assert result.data["hv_reached"] is (least < 1.0)
    assert (result.data["evaluations"] == budget) is (least > 1.0)
    if least < 1.0:
        assert least <= result.F.min() <= 1.0 - target
