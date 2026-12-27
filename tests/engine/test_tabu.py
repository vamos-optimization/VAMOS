"""Tabu search for one objective: its choices against a plain reading of the papers, its budgets and its results."""

from __future__ import annotations

import itertools
from typing import Any

import numpy as np
import pytest

import vamos
from vamos.algorithms import TabuConfig
from vamos.engine.algorithm.config.tabu import default_tenures
from vamos.engine.algorithm.tabu import Tabu, TabuSearch
from vamos.exceptions import ConfigurationError
from vamos.foundation.eval.backends import SerialEvalBackend
from vamos.foundation.kernel.local_moves import neighborhoods
from vamos.foundation.kernel.numba_backend import NumbaKernel
from vamos.foundation.kernel.numpy_backend import NumPyKernel
from vamos.foundation.problem.base import Problem
from vamos.foundation.problem.qap import QuadraticAssignmentProblem
from vamos.foundation.problem.tsp import TourLengthProblem


class WholeAssignment(QuadraticAssignmentProblem):
    """The same assignments, with every neighbour evaluated as a whole solution."""

    def incremental(self, neighborhood: str) -> None:
        return None


class Knapsack(Problem):
    """Maximize a value (minimize its opposite) within a weight limit."""

    n_constraints = 1

    def __init__(self, n_var: int, seed: int = 0) -> None:
        rng = np.random.default_rng(seed)
        self.n_var, self.n_obj, self.xl, self.xu, self.encoding = n_var, 1, 0, 1, "binary"
        self.values, self.weights = rng.integers(10, 60, n_var), rng.integers(10, 60, n_var)
        self.capacity = int(self.weights.sum() // 2)

    def objectives(self, X: np.ndarray) -> np.ndarray:
        return -(X @ self.values).astype(float)

    def constraints(self, X: np.ndarray) -> np.ndarray:
        return (X @ self.weights - self.capacity).astype(float)


def _tours(n: int, seed: int = 0) -> TourLengthProblem:
    return TourLengthProblem(coordinates=np.random.default_rng(seed).uniform(0.0, 1000.0, size=(n, 2)))


def _evaluate(problem: Any, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    result = SerialEvalBackend().evaluate(X, problem)
    violations = np.zeros(X.shape[0]) if result.G is None else np.maximum(result.G, 0.0).sum(axis=1)
    return result.F[:, 0], violations


def _attributes(name: str, x: np.ndarray) -> set[Any]:
    """What a solution has: its edges, the item of each position or the value of each bit."""
    if name == "two_opt":
        return {frozenset((int(a), int(b))) for a, b in zip(x, np.roll(x, -1), strict=True)}
    return {(int(item), position) for position, item in enumerate(x)}


def _reference(problem: Any, name: str, x: np.ndarray, tenure: int, age: int | None, iterations: int) -> list[list[int]]:
    """The solutions that tabu search visits, written from the rules of the papers over whole solutions."""
    moves = neighborhoods()[name]
    f, violation = _evaluate(problem, x[None, :])
    best = (violation[0], f[0])
    left: dict[Any, int] = {}
    clock, visited = 1, []
    for _ in range(iterations):
        neighbours, move = [], moves.first
        for _ in range(moves.size(x.shape[0])):
            y = x.copy()
            moves.apply(y, *move)
            neighbours.append((move, y))
            move = moves.next_move(x.shape[0], *move)
        F, V = _evaluate(problem, np.array([y for _, y in neighbours]))
        had = _attributes(name, x)
        choices = []
        for order, ((move, y), f, violation) in enumerate(zip(neighbours, F, V, strict=True)):
            gained = _attributes(name, y) - had
            if name == "insertion" and abs(move[0] - move[1]) > 1:
                gained = {(int(x[move[0]]), move[1])}  # The items in between only make room for the one that moves.
            times = [left.get(attribute, 0) for attribute in gained]
            is_tabu = min(times) > 0 and clock - min(times) <= tenure
            aspired = (violation, f) < best or (age is not None and clock - max(times) > age)
            rank = 2 if aspired else 0 if is_tabu else 1
            choices.append((-rank, min(times) if rank == 0 else 0, violation, f, order, move, y))
        rank, oldest, _, _, _, move, y = min(choices, key=lambda choice: choice[:5])
        if rank == 0:
            clock = oldest + tenure + 1
        lost = _attributes(name, x) - _attributes(name, y)
        if name == "insertion" and abs(move[0] - move[1]) > 1:
            lost = {(int(x[move[0]]), move[0])}
        left.update(dict.fromkeys(lost, clock))
        clock += 1
        x, best = y, min(best, *zip(V, F, strict=True))
        visited.append(x.tolist())
    return visited


_CASES = [
    ("swap", QuadraticAssignmentProblem.taillard(8), 6, None),
    ("swap", QuadraticAssignmentProblem.taillard(8), 9, 25),
    # So long a list forbids every move from time to time.
    ("swap", QuadraticAssignmentProblem.taillard(5), 40, None),
    ("swap", WholeAssignment.taillard(5), 40, None),
    ("swap", WholeAssignment.taillard(8), 6, 30),
    # A tabu move gives the best assignment so far, and is made.
    ("swap", QuadraticAssignmentProblem.taillard(10), 10, None),
    ("swap", WholeAssignment.taillard(10), 10, None),
    ("two_opt", _tours(9), 5, None),
    ("two_opt", _tours(9), 60, None),
    ("insertion", QuadraticAssignmentProblem.taillard(6), 7, None),
    ("bit_flip", Knapsack(9), 4, None),
    ("bit_flip", Knapsack(9), 20, None),
    ("two_opt", _tours(12), 0, None),
]


@pytest.mark.parametrize("engine", ["numpy", "numba"])
@pytest.mark.parametrize(("name", "problem", "tenure", "age"), _CASES)
def test_it_makes_the_moves_that_the_papers_describe(name: str, problem: Any, tenure: int, age: int | None, engine: str) -> None:
    if engine == "numba":
        pytest.importorskip("numba")
    kernel, rng = NumPyKernel() if engine == "numpy" else NumbaKernel(), np.random.default_rng(3)
    x = rng.integers(0, 2, problem.n_var) if name == "bit_flip" else rng.permutation(problem.n_var)
    search = TabuSearch(problem, name, (tenure, tenure), age=age, kernel=kernel)
    search.start(x)
    visited = []
    for _ in range(120):
        assert search.run(search.size, rng) == search.size
        visited.append(search.x.tolist())

    assert visited == _reference(problem, name, x.copy(), tenure, age, 120)
    assert search.moves == 120 and search.evaluations == 1 + 120 * search.size


def test_the_waiting_case_happens() -> None:
    """The reference test covers it: with a list of 40, every swap of five units is tabu at some point."""
    search = TabuSearch(QuadraticAssignmentProblem.taillard(5), "swap", (40, 40), kernel=NumPyKernel())
    rng = np.random.default_rng(3)
    search.start(rng.permutation(5))
    search.run(120 * search.size, rng)

    assert search._cursor[7] > search.moves + 1  # The clock ran ahead of the moves.


def test_the_tenure_changes_every_period() -> None:
    search = TabuSearch(QuadraticAssignmentProblem.taillard(9), "swap", (4, 7), kernel=NumPyKernel())
    rng = np.random.default_rng(0)
    search.start(rng.permutation(9))
    tenures = []
    for _ in range(40 * search.period):
        search.run(search.size, rng)
        tenures.append(search.tenure)

    periods = [set(tenures[k : k + 14]) for k in range(0, len(tenures), 14)]
    assert search.period == 14 and all(len(period) == 1 for period in periods)
    assert set().union(*periods) == {4, 5, 6, 7}


@pytest.mark.parametrize("budget", [1, 2, 299, 5000])
@pytest.mark.parametrize("problem_type", [QuadraticAssignmentProblem, WholeAssignment])
def test_a_run_spends_its_exact_budget(problem_type: type[QuadraticAssignmentProblem], budget: int) -> None:
    problem = problem_type.taillard(10)
    result = Tabu({"neighborhood": "swap"}, NumPyKernel()).run(problem, ("max_evaluations", budget), seed=1)

    assert result["evaluations"] == budget
    np.testing.assert_array_equal(_evaluate(problem, result["X"])[0], result["F"][:, 0])
    assert result["moves"] == (budget - 1) // 45


@pytest.mark.parametrize("age", [None, 60])
def test_every_way_of_evaluating_gives_the_same_run(age: int | None) -> None:
    pytest.importorskip("numba")
    problem, whole = QuadraticAssignmentProblem.taillard(11), WholeAssignment.taillard(11)
    config, termination = {"neighborhood": "swap", "aspiration_age": age}, ("max_evaluations", 9000)
    expected = Tabu(config, NumPyKernel()).run(whole, termination, seed=1)

    asked = Tabu(config, NumPyKernel())
    asked.initialize(problem, termination, seed=1)
    while not asked.should_terminate():
        asked.tell(SerialEvalBackend().evaluate(asked.ask(), problem))

    for result in (
        Tabu(config, NumPyKernel()).run(problem, termination, seed=1),
        Tabu(config, NumbaKernel()).run(problem, termination, seed=1),
        asked.result(),
    ):
        for key in ("X", "F"):
            np.testing.assert_array_equal(result[key], expected[key])
            np.testing.assert_array_equal(result["current"][key], expected["current"][key])
        assert all(result[key] == expected[key] for key in ("evaluations", "generation", "moves"))


def test_ask_gives_the_rest_of_the_neighbourhood() -> None:
    algorithm = Tabu({"neighborhood": "swap"}, NumPyKernel())
    problem = QuadraticAssignmentProblem.taillard(60)
    algorithm.initialize(problem, ("max_evaluations", 1 + 1770 + 30), seed=1)
    rows = []
    while not algorithm.should_terminate():
        X = algorithm.ask()
        rows.append(X.shape[0])
        algorithm.tell(SerialEvalBackend().evaluate(X, problem))

    assert rows == [1024, 746, 30]


def test_constraints_put_feasibility_first() -> None:
    problem = Knapsack(10)
    every = np.array(list(itertools.product((0, 1), repeat=10)))
    feasible = every[problem.constraints(every) <= 0]

    result = Tabu({"neighborhood": "bit_flip"}, NumPyKernel()).run(problem, ("max_evaluations", 8000), seed=1)

    assert result["F"][0, 0] == problem.objectives(feasible).min()
    assert result["G"][0, 0] == problem.constraints(result["X"])[0] <= 0


@pytest.mark.parametrize("n", [1, 2, 3, 4])
@pytest.mark.parametrize("name", ["two_opt", "swap", "insertion"])
def test_a_handful_of_items_is_enough(name: str, n: int) -> None:
    result = Tabu({"neighborhood": name}, NumPyKernel()).run(_tours(n), ("max_evaluations", 200), seed=1)

    assert result["evaluations"] == 200 and sorted(result["X"][0]) == list(range(n))


# Runs through ``optimize``.


def test_a_run_reaches_a_published_optimum_and_stops() -> None:
    pytest.importorskip("numba")
    result = vamos.optimize(
        "qap_tai12a",
        algorithm="tabu",
        algorithm_config=TabuConfig("swap"),
        termination=("any", {"max_evaluations": 5_000_000, "target": 224416}),
        seed=1,
        engine="numba",
    )

    assert result.meta["stopped_by"] == "target" and result.optimum_gap == 0.0


def test_tabu_search_has_no_population() -> None:
    with pytest.raises(ConfigurationError, match="Tabu search follows one solution and has no population"):
        vamos.optimize("qap_tai12a", algorithm="tabu", pop_size=10, max_evaluations=100)
    with pytest.raises(ConfigurationError, match="n_gen gives no budget"):
        vamos.optimize("qap_tai12a", algorithm="tabu", termination=("n_gen", 10))


# The configuration.


def test_the_default_of_each_encoding() -> None:
    assert TabuConfig.default().neighborhood == "two_opt" and TabuConfig.default("binary").neighborhood == "bit_flip"
    built = TabuConfig.builder().neighborhood("swap").tenure(18, 22).aspiration_age(2000).build()
    assert built == TabuConfig("swap", 18, 22, 2000) and TabuConfig.from_dict(built.to_dict()) == built


def test_the_default_tenures_are_those_of_the_papers() -> None:
    # Taillard's Table 3 uses these for 5, 20 and 30 units.
    assert [default_tenures("swap", n) for n in (5, 20, 30)] == [(4, 6), (18, 22), (27, 33)]
    assert default_tenures("two_opt", 100) == (25, 100) and default_tenures("bit_flip", 50) == (5, 12)
    assert default_tenures("bit_flip", 4) == (3, 3) and default_tenures("bit_flip", 1) == (0, 0)


@pytest.mark.parametrize(
    ("config", "message"),
    [
        ({"neighborhood": "two_opts"}, "two_opt"),
        ({"tenure_min": 3}, "both tenure_min and tenure_max"),
        ({"tenure_max": 3}, "both tenure_min and tenure_max"),
        ({"tenure_min": -1, "tenure_max": 3}, "tenure_min must be an integer of at least 0"),
        ({"tenure_min": 5, "tenure_max": 3}, "tenure_max must be an integer of at least 5"),
        ({"tenure_min": 1.5, "tenure_max": 3}, "tenure_min must be an integer"),
        ({"aspiration_age": 0}, "aspiration_age must be an integer of at least 1"),
    ],
)
def test_wrong_settings_are_rejected(config: dict[str, Any], message: str) -> None:
    with pytest.raises(ConfigurationError, match=message):
        TabuConfig(**config)
