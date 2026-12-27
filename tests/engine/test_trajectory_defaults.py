"""What every algorithm that follows one solution does without a configuration, and when it checks its stop conditions."""

from __future__ import annotations

import itertools
import warnings
from collections.abc import Iterator
from typing import Any

import numpy as np
import pytest

import vamos
from vamos.engine.algorithm.catalog import POPULATION_FREE_ALGORITHMS
from vamos.engine.algorithm.config.defaults import build_default_algorithm_config
from vamos.engine.algorithm.registry import resolve_algorithm
from vamos.engine.hooks.live_viz import NoOpLiveVisualization
from vamos.foundation.kernel.numpy_backend import NumPyKernel
from vamos.foundation.problem.base import Problem
from vamos.foundation.problem.tsp import TourLengthProblem

every_algorithm = pytest.mark.parametrize("algorithm", POPULATION_FREE_ALGORITHMS)


@pytest.fixture(autouse=True)
def _short_budgets() -> Iterator[None]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # SA warns when the budget ends before the solution freezes.
        yield


class Assignment(Problem):
    """The cost of giving the item ``x[i]`` to the place ``i``: every position matters, the first one too."""

    def __init__(self, n_var: int, encoding: str = "permutation") -> None:
        self.n_var, self.n_obj, self.xl, self.xu, self.encoding = n_var, 1, 0, max(1, n_var - 1), encoding
        if encoding == "binary":
            self.xu = 1
        self.costs = np.random.default_rng(0).uniform(0.0, 100.0, (n_var, max(2, n_var)))
        self.evaluated = 0

    def objectives(self, X: np.ndarray) -> np.ndarray:
        self.evaluated += X.shape[0]
        return self.costs[np.arange(self.n_var), X].sum(axis=1)

    def optimum(self) -> float:
        return float(self.objectives(np.array(list(itertools.permutations(range(self.n_var))))).min())


def _tour(n: int) -> TourLengthProblem:
    return TourLengthProblem(coordinates=np.random.default_rng(0).uniform(0.0, 1000.0, size=(n, 2)))


def _config(algorithm: str) -> Any:
    return build_default_algorithm_config(algorithm, pop_size=None, n_var=None, n_obj=1)


@every_algorithm
def test_it_reaches_the_best_assignment(algorithm: str) -> None:
    problem = Assignment(6)
    best = problem.optimum()
    for seed in range(5):
        assert vamos.optimize(problem, algorithm=algorithm, max_evaluations=4000, seed=seed, engine="numpy").F[0, 0] == best


@every_algorithm
def test_the_moves_are_those_of_the_problem(algorithm: str) -> None:
    config = _config(algorithm)
    assert config.neighborhood is None
    assert config.for_problem(_tour(8)).neighborhood == "two_opt"
    assert config.for_problem(Assignment(8)).neighborhood == "swap"
    assert config.for_problem(Assignment(8, "binary")).neighborhood == "bit_flip"
    chosen = type(config)(neighborhood="insertion")
    assert chosen.for_problem(_tour(8)) is chosen


@every_algorithm
def test_one_instance_takes_the_moves_of_each_problem_it_runs(algorithm: str) -> None:
    def new() -> Any:
        return resolve_algorithm(algorithm)(_config(algorithm).to_dict(), NumPyKernel())

    reused = new()
    for problem in (_tour(8), Assignment(6), Assignment(8, "binary")):
        expected = new().run(problem, ("max_evaluations", 500), seed=2)
        np.testing.assert_array_equal(reused.run(problem, ("max_evaluations", 500), seed=2)["X"], expected["X"])


@every_algorithm
@pytest.mark.parametrize("n", [1, 2, 3])
def test_it_runs_with_fewer_than_four_items(algorithm: str, n: int) -> None:
    problem = Assignment(n)
    result = vamos.optimize(problem, algorithm=algorithm, max_evaluations=60, seed=1, engine="numpy")
    assert result.data["evaluations"] == 60 and result.F[0, 0] == problem.optimum()
    assert vamos.optimize(_tour(n), algorithm=algorithm, max_evaluations=60, seed=1, engine="numpy").data["evaluations"] == 60


@every_algorithm
def test_a_stop_request_waits_for_few_whole_solutions(algorithm: str) -> None:
    problem = Assignment(60)

    class Stopper(NoOpLiveVisualization):
        def should_stop(self) -> bool:
            return problem.evaluated >= 30

    # Every neighbourhood has 1770 moves.
    result = vamos.optimize(problem, algorithm=algorithm, max_evaluations=5000, seed=1, engine="numpy", live_viz=Stopper())

    assert problem.evaluated == result.data["evaluations"] < 100
