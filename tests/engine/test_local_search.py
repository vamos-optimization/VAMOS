"""Local search over moves: incremental objectives, exact budgets and the same descent in every engine."""

from __future__ import annotations

import itertools
from typing import Any

import numpy as np
import pytest

from vamos.engine.algorithm.components.local_search import LocalSearch
from vamos.foundation.eval.backends import SerialEvalBackend
from vamos.foundation.eval.incumbent import IncumbentTracker, TrackingEvalBackend
from vamos.foundation.exceptions import ConfigurationError, EvaluationError
from vamos.foundation.kernel.local_moves import neighborhoods
from vamos.foundation.kernel.numpy_backend import NumPyKernel
from vamos.foundation.problem.base import Problem
from vamos.foundation.problem.incremental import IncrementalObjective


def _tour_two_opt(x: Any, state: Any, i: int, j: int, data: Any) -> float:
    d = data[0]
    a, b, c, e = x[i], x[i + 1], x[j], x[(j + 1) % x.shape[0]]
    return state[0] + (d[a, c] + d[b, e] - d[a, b] - d[c, e])


def _wrong_two_opt(x: Any, state: Any, i: int, j: int, data: Any) -> float:
    d = data[0]
    return state[0] + (d[x[i], x[j]] - d[x[i], x[i + 1]])  # Only one of the two edges.


def _infinite_two_opt(x: Any, state: Any, i: int, j: int, data: Any) -> float:
    return -np.inf


def _indirect_two_opt(x: Any, state: Any, i: int, j: int, data: Any) -> float:
    return _tour_two_opt(x, state, i, j, data)


class Tour(Problem):
    """A symmetric travelling salesman problem with real or integer distances."""

    def __init__(self, n: int, *, integer: bool = False, value: Any = _tour_two_opt) -> None:
        points = np.random.default_rng(n).random((n, 2)) * 1000.0
        self.d = np.sqrt(((points[:, None] - points[None]) ** 2).sum(axis=2))
        if integer:
            self.d = np.rint(self.d)
        self.value = value
        self.n_var, self.n_obj, self.xl, self.xu, self.encoding = n, 1, 0, n - 1, "permutation"

    def objectives(self, X: np.ndarray) -> np.ndarray:
        return self.d[X, np.roll(X, -1, axis=1)].sum(axis=1, keepdims=True)

    def incremental(self, neighborhood: str) -> IncrementalObjective | None:
        return IncrementalObjective(self.value, data=(self.d,)) if neighborhood == "two_opt" and self.value else None


def _knapsack_flip(x: Any, state: Any, i: int, j: int, data: Any) -> float:
    # state: the objective, the profit and the weight.
    profit, weight, capacity = data
    sign = 1 - 2 * x[i]
    excess = state[2] + sign * weight[i] - capacity[0]
    return -(state[1] + sign * profit[i]) + 100.0 * max(excess, 0.0)


def _knapsack_start(x: Any, data: Any) -> np.ndarray:
    return np.array([data[0] @ x, data[1] @ x], dtype=float)


def _knapsack_update(x: Any, state: Any, i: int, j: int, data: Any) -> None:
    sign = 1 - 2 * x[i]
    state[1] += sign * data[0][i]
    state[2] += sign * data[1][i]


class Knapsack(Problem):
    """A knapsack with a penalty, whose incremental objective keeps the profit and the weight."""

    def __init__(self, n: int, *, constrained: bool = False) -> None:
        rng = np.random.default_rng(n)
        self.profit, self.weight = rng.integers(1, 50, n).astype(float), rng.integers(1, 50, n).astype(float)
        self.capacity = np.array([self.weight.sum() // 2])
        self.n_var, self.n_obj, self.xl, self.xu, self.encoding = n, 1, 0, 1, "binary"
        self.n_constraints = int(constrained)

    def objectives(self, X: np.ndarray) -> np.ndarray:
        penalty = 0.0 if self.n_constraints else 100.0 * np.maximum(X @ self.weight - self.capacity[0], 0.0)
        return (-(X @ self.profit) + penalty)[:, None]

    def constraints(self, X: np.ndarray) -> np.ndarray | None:
        return (X @ self.weight - self.capacity[0])[:, None] if self.n_constraints else None

    def incremental(self, neighborhood: str) -> IncrementalObjective | None:
        if self.n_constraints:
            return None
        return IncrementalObjective(_knapsack_flip, (self.profit, self.weight, self.capacity), _knapsack_start, _knapsack_update)


def _kernel(engine: str) -> Any:
    if engine == "numpy":
        return NumPyKernel()
    pytest.importorskip("numba")
    from vamos.foundation.kernel.numba_backend import NumbaKernel

    return NumbaKernel()


def _start(problem: Problem, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.permutation(problem.n_var) if problem.encoding == "permutation" else rng.integers(0, 2, problem.n_var)


CASES = {"tour": (lambda: Tour(30, integer=True), "two_opt"), "knapsack": (lambda: Knapsack(40), "bit_flip")}


@pytest.mark.parametrize("improvement", ["first", "best"])
@pytest.mark.parametrize("engine", ["numpy", "numba"])
@pytest.mark.parametrize("case", sorted(CASES))
def test_every_way_to_run_a_descent_gives_the_same_search(case: str, engine: str, improvement: Any) -> None:
    """In one call or in slices, compiled or not, incremental or with whole solutions, or asked one by one."""
    problem, moves = CASES[case][0](), CASES[case][1]

    def search(kernel: Any = None, **changes: Any) -> tuple[LocalSearch, IncumbentTracker]:
        tracker = IncumbentTracker()
        found = LocalSearch(
            problem,
            moves,
            improvement=improvement,
            kernel=kernel,
            eval_strategy=TrackingEvalBackend(SerialEvalBackend(), tracker),
            **changes,
        )
        found.start(_start(problem))
        return found, tracker

    whole, whole_tracker = search(_kernel(engine))
    used = whole.run(10**9)
    assert whole.at_optimum and whole.evaluations == used + 1 == whole_tracker.evaluations

    sliced, sliced_tracker = search(_kernel(engine))
    for budget in itertools.cycle((1, 7, 64)):
        if sliced.run(budget) < budget:
            break

    asked, asked_tracker = search()
    while not asked.at_optimum:
        asked.tell(asked.eval_strategy.evaluate(asked.ask(), problem))

    problem.incremental = lambda neighborhood: None  # type: ignore[method-assign]
    full, full_tracker = search()
    full.run(10**9)

    for other, tracker in ((sliced, sliced_tracker), (asked, asked_tracker), (full, full_tracker)):
        np.testing.assert_array_equal(other.x, whole.x)
        assert (other.objective, other.evaluations) == (whole.objective, whole.evaluations)
        assert tracker.improvements == whole_tracker.improvements
        np.testing.assert_array_equal(tracker.X, whole_tracker.X)
    assert whole.objective == problem.objectives(whole.x[None])[0, 0]


@pytest.mark.parametrize("improvement", ["first", "best"])
@pytest.mark.parametrize("asked", [1, 5, 60])
def test_a_descent_that_changes_from_ask_to_run_logs_the_same_improvements(asked: int, improvement: Any) -> None:
    problem = Knapsack(40)
    trackers = [IncumbentTracker(), IncumbentTracker()]
    whole, mixed = (
        LocalSearch(problem, "bit_flip", improvement=improvement, eval_strategy=TrackingEvalBackend(SerialEvalBackend(), tracker))
        for tracker in trackers
    )
    for search in (whole, mixed):
        search.start(_start(problem))
    for _ in range(asked):
        mixed.tell(mixed.eval_strategy.evaluate(mixed.ask(), problem))
    for search in (whole, mixed):
        search.run(10**9)

    assert trackers[1].improvements == trackers[0].improvements
    np.testing.assert_array_equal(trackers[1].X, trackers[0].X)


@pytest.mark.parametrize("engine", ["numpy", "numba"])
def test_the_budget_is_exact(engine: str) -> None:
    problem = Tour(30)
    search = LocalSearch(problem, "two_opt", kernel=_kernel(engine))
    search.start(_start(problem))
    for budget in (0, 1, 2, 50, 5000):
        before = search.evaluations
        used = search.run(budget)
        assert search.evaluations - before == used
        assert used == budget or search.at_optimum


def test_a_local_optimum_has_no_better_neighbor_and_costs_nothing_more() -> None:
    problem = Tour(20)
    search = LocalSearch(problem, "two_opt")
    search.start(_start(problem))
    search.run(10**9)
    optimum = search.x
    neighbors, move = [], neighborhoods()["two_opt"].first
    for _ in range(search.size):
        y = optimum.copy()
        neighborhoods()["two_opt"].apply(y, *move)
        neighbors.append(y)
        move = neighborhoods()["two_opt"].next_move(20, *move)
    assert problem.objectives(np.array(neighbors)).min() >= search.objective - 1e-9
    assert search.run(100) == 0 and search.ask().shape == (0, 20)


def test_a_known_start_is_not_evaluated_again() -> None:
    problem = Tour(12)
    x = _start(problem)
    search = LocalSearch(problem, "two_opt")
    search.start(x, objective=float(problem.objectives(x[None])[0, 0]))
    assert search.evaluations == 0


def test_neighbors_evaluated_together_all_count() -> None:
    problem = Tour(15, value=None)
    one, many = (LocalSearch(problem, "two_opt") for _ in range(2))
    for search, size in ((one, 1), (many, 8)):
        search.start(_start(problem))
        search.run(10**9, batch_size=size)
        assert search.at_optimum
    np.testing.assert_array_equal(one.x, many.x)
    assert many.evaluations > one.evaluations
    many.start(_start(problem))
    assert many.run(13, batch_size=8) == 13


@pytest.mark.parametrize("improvement", ["first", "best"])
def test_constraints_follow_the_feasibility_rule(improvement: Any) -> None:
    problem = Knapsack(25, constrained=True)
    search = LocalSearch(problem, "bit_flip", improvement=improvement)
    search.start(np.ones(25, dtype=int))
    assert search.violation > 0
    search.run(10**9)
    assert search.violation == 0 and search.at_optimum
    x = search.x
    free = float(problem.capacity[0] - problem.weight @ x)
    assert not np.any((x == 0) & (problem.weight <= free))


def test_a_wrong_incremental_objective_is_found_at_the_local_optimum() -> None:
    problem = Tour(12, value=_wrong_two_opt)
    search = LocalSearch(problem, "two_opt")
    search.start(_start(problem))
    with pytest.raises(EvaluationError, match="for the current solution; the full evaluation gives"):
        for _ in range(200):
            search.run(1000)
            search.settle()


def test_validation_names_the_first_wrong_move() -> None:
    problem = Tour(12, value=_wrong_two_opt)
    search = LocalSearch(problem, "two_opt", validate=True)
    search.start(_start(problem))
    with pytest.raises(EvaluationError, match=r"for move \(0, 2\); the full evaluation gives"):
        search.run(1)
    for right, moves in ((Tour(12), "two_opt"), (Knapsack(12), "bit_flip")):
        search = LocalSearch(right, moves, validate=True)
        search.start(_start(right))
        search.run(10**9)
        assert search.at_optimum


@pytest.mark.parametrize("engine", ["numpy", "numba"])
def test_an_objective_that_is_not_finite_is_an_error(engine: str) -> None:
    problem = Tour(12, value=_infinite_two_opt)
    search = LocalSearch(problem, "two_opt", kernel=_kernel(engine))
    search.start(_start(problem))
    with pytest.raises(EvaluationError, match="Tour, neighbourhood 'two_opt': the incremental objective of a move is not finite"):
        search.run(10)


def test_a_function_that_numba_cannot_compile_is_explained() -> None:
    problem = Tour(12, value=_indirect_two_opt)
    search = LocalSearch(problem, "two_opt", kernel=_kernel("numba"))
    search.start(_start(problem))
    with pytest.raises(ConfigurationError, match=r"_indirect_two_opt and no_update\)\.[\s\S]*use engine='numpy'"):
        search.run(1)
    search = LocalSearch(problem, "two_opt", kernel=_kernel("numpy"))
    search.start(_start(problem))
    assert search.run(1) == 1


def test_misuse_is_explained() -> None:
    tour = Tour(12)
    with pytest.raises(ConfigurationError, match="Available: two_opt, swap, insertion, bit_flip"):
        LocalSearch(tour, "three_opt")
    with pytest.raises(ConfigurationError, match="moves binary solutions; the problem is permutation"):
        LocalSearch(tour, "bit_flip")
    with pytest.raises(ConfigurationError, match="'first' or 'best'"):
        LocalSearch(tour, "two_opt", improvement="any")  # type: ignore[arg-type]
    search = LocalSearch(tour, "two_opt")
    with pytest.raises(ConfigurationError, match="no solution yet"):
        search.run(1)
    search.start(_start(tour))
    search.ask(3)
    with pytest.raises(ConfigurationError, match=r"tell\(\) the evaluation"):
        search.ask()
    with pytest.raises(ValueError, match="expected 3 objective rows"):
        search.tell(np.zeros((2, 1)))
    two = Tour(12)
    two.n_obj = 2
    with pytest.raises(ConfigurationError, match="one objective"):
        LocalSearch(two, "two_opt")
