"""MTS-LS1, the local search that moves one variable at a time."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from vamos.engine.algorithm.components.coordinate_search import CoordinateSearch
from vamos.engine.algorithm.cro.reef import Corals


def _row(x: Any, objective: float, violation: float = 0.0) -> Corals:
    return Corals(np.array([x], dtype=float), np.array([[objective]]), None, np.array([violation]))


def _search(x: Any, function: Any, evaluations: int, step: float, width: float) -> tuple[CoordinateSearch[Corals], list[Any]]:
    """The search after some evaluations inside a box of that width, and the solutions that it evaluated."""
    bounds = np.full(len(x), -width / 2), np.full(len(x), width / 2)
    search: CoordinateSearch[Corals] = CoordinateSearch(*bounds, step)
    search.start(_row(x, function(np.array(x, dtype=float))))
    evaluated = []
    for _ in range(evaluations):
        candidate = search.candidate()
        assert candidate is not None
        evaluated.append(candidate[0].copy())
        search.receive(_row(candidate[0], function(candidate[0])))
    return search, evaluated


def _as_published(x: Any, function: Any, passes: int, step: float) -> list[Any]:
    """Local Search 1 as the paper writes it, without bounds; the solutions that it evaluates."""
    x, best, improve, evaluated = np.array(x, dtype=float), function(np.array(x, dtype=float)), True, []
    for _ in range(passes):
        if not improve:
            step = step / 2
        improve = False
        for i in range(len(x)):
            kept = x[i]
            x[i] = kept - step
            evaluated.append(x.copy())
            value = function(x)
            if value == best:
                x[i] = kept
            elif value > best:
                x[i] = kept + 0.5 * step
                evaluated.append(x.copy())
                value = function(x)
                if value >= best:
                    x[i] = kept
                else:
                    best, improve = value, True
            else:
                best, improve = value, True
    return evaluated


@pytest.mark.parametrize(
    "function",
    [
        lambda x: float(np.sum((x - 0.3) ** 2)),
        lambda x: float(100 * (x[1] - x[0] ** 2) ** 2 + (1 - x[0]) ** 2 + np.sum(np.abs(x[2:]))),
        # Half of the moves leave the objective as it was.
        lambda x: float(np.sum(np.floor(4 * x) ** 2)),
    ],
)
def test_it_evaluates_what_the_paper_does(function: Any) -> None:
    start = np.random.default_rng(1).uniform(-1, 1, 6)
    expected = _as_published(start, function, 40, step=1.0)
    _, evaluated = _search(start, function, len(expected), step=0.01, width=100.0)
    np.testing.assert_allclose(evaluated, expected, atol=1e-12)


def test_a_move_that_a_bound_cancels_takes_no_evaluation() -> None:
    # Both variables start at their lower bound: the first solution of each is half a step up.
    _, evaluated = _search([-1.0, -1.0], lambda x: 1.0 + np.sum(x + 1), 2, step=0.5, width=2.0)
    np.testing.assert_array_equal(evaluated, [[-0.5, -1.0], [-1.0, -0.5]])


def test_a_solution_that_cannot_move_has_no_candidate() -> None:
    search: CoordinateSearch[Corals] = CoordinateSearch(np.ones(3), np.ones(3), 0.1)
    search.start(_row(np.ones(3), 1.0))
    assert search.candidate() is None


def test_the_step_starts_again_when_it_is_too_short() -> None:
    search: CoordinateSearch[Corals] = CoordinateSearch(np.full(1, -1.0), np.ones(1), 0.4)
    search.start(_row([0.0], 0.0))
    steps = []
    # At the optimum, each pass takes two evaluations and halves the step.
    for _ in range(51):
        steps.append(search.step)
        for _ in range(2):
            assert search.candidate() is not None
            search.receive(_row([0.0], 1.0))
    assert steps == [*(0.4 * 0.5**k for k in range(49)), 0.4, 0.2]


def test_the_step_and_the_variable_last_until_a_reset() -> None:
    search, _ = _search([0.5, 0.5, 0.5], lambda x: 1.0, 5, step=0.2, width=2.0)
    # Equal solutions take one evaluation for each variable: a pass of three, and two variables of the next one.
    assert search.step == 0.1
    search.start(_row([0.0, 0.0, 0.0], 5.0))
    np.testing.assert_allclose(search.candidate(), [[0.0, 0.0, -0.2]])
    search.reset()
    search.start(_row([0.0, 0.0, 0.0], 5.0))
    np.testing.assert_allclose(search.candidate(), [[-0.4, 0.0, 0.0]])


def test_less_violation_is_better() -> None:
    search: CoordinateSearch[Corals] = CoordinateSearch(np.zeros(1), np.ones(1), 0.1)
    search.start(_row([0.5], 1.0, violation=2.0))
    candidate = search.candidate()
    assert candidate is not None
    worse, improved = _row(candidate[0], 0.0, violation=3.0), _row([0.55], 9.0, violation=1.0)
    search.receive(worse)
    assert search.solution.X[0, 0] == 0.5
    search.candidate()
    search.receive(improved)
    assert search.solution is improved
