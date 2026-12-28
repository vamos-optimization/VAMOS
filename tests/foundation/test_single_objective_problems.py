"""The functions of JADE's Table II and the tour length of TSPLIB, against formulas written apart and published optima."""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest

from vamos.engine.algorithm.components.local_search import LocalSearch
from vamos.foundation.problem.registry import get_problem_specs, make_problem_selection
from vamos.foundation.problem.single_objective import SingleObjectiveFunction, single_objective_function_names
from vamos.foundation.problem.tsp import TourLengthProblem, TSPProblem

NAMES = (
    *("sphere", "schwefel222", "schwefel12", "schwefel221", "rosenbrock", "step"),
    *("schwefel226", "rastrigin", "ackley", "griewank", "penalized1", "penalized2"),
)
#: The lengths of the optimal tours that TSPLIB95 publishes.
OPTIMA = {"tsp_kroa100": 21282, "tsp_krob100": 22141, "tsp_kroc100": 20749, "tsp_krod100": 21294, "tsp_kroe100": 22068}


def _u(x: float, a: float, k: float, m: float) -> float:
    return k * (abs(x) - a) ** m if abs(x) > a else 0.0


def _scalar(name: str, x: list[float]) -> float:
    """Table II of Zhang and Sanderson (2009), one variable at a time."""
    n = len(x)
    if name == "sphere":
        return sum(v * v for v in x)
    if name == "schwefel222":
        return sum(abs(v) for v in x) + math.prod(abs(v) for v in x)
    if name == "schwefel12":
        return sum(sum(x[: i + 1]) ** 2 for i in range(n))
    if name == "schwefel221":
        return max(abs(v) for v in x)
    if name == "rosenbrock":
        return sum(100 * (x[i + 1] - x[i] ** 2) ** 2 + (x[i] - 1) ** 2 for i in range(n - 1))
    if name == "step":
        return sum(math.floor(v + 0.5) ** 2 for v in x)
    if name == "schwefel226":
        return sum(-v * math.sin(math.sqrt(abs(v))) for v in x) + n * 418.98288727243369
    if name == "rastrigin":
        return sum(v * v - 10 * math.cos(2 * math.pi * v) + 10 for v in x)
    if name == "ackley":
        spread, waves = sum(v * v for v in x) / n, sum(math.cos(2 * math.pi * v) for v in x) / n
        return -20 * math.exp(-0.2 * math.sqrt(spread)) - math.exp(waves) + 20 + math.e
    if name == "griewank":
        return sum(v * v for v in x) / 4000 - math.prod(math.cos(v / math.sqrt(i + 1)) for i, v in enumerate(x)) + 1
    if name == "penalized1":
        y = [1 + (v + 1) / 4 for v in x]
        waves = sum((y[i] - 1) ** 2 * (1 + 10 * math.sin(math.pi * y[i + 1]) ** 2) for i in range(n - 1))
        return math.pi / n * (10 * math.sin(math.pi * y[0]) ** 2 + waves + (y[-1] - 1) ** 2) + sum(_u(v, 10, 100, 4) for v in x)
    waves = sum((x[i] - 1) ** 2 * (1 + math.sin(3 * math.pi * x[i + 1]) ** 2) for i in range(n - 1))
    last = (x[-1] - 1) ** 2 * (1 + math.sin(2 * math.pi * x[-1]) ** 2)
    return 0.1 * (math.sin(3 * math.pi * x[0]) ** 2 + waves + last) + sum(_u(v, 5, 100, 4) for v in x)


def test_every_function_is_registered_with_30_variables_and_its_optimum() -> None:
    assert single_objective_function_names() == NAMES
    for name in NAMES:
        problem = make_problem_selection(name).instantiate()
        assert (problem.n_var, problem.n_obj, problem.known_optimum.value) == (30, 1, 0.0)
        assert get_problem_specs()[name].default_n_obj == 1


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("n_var", [2, 7])
def test_a_function_is_its_formula_inside_its_bounds(name: str, n_var: int) -> None:
    problem = SingleObjectiveFunction(name, n_var)
    X = np.random.default_rng(n_var).uniform(problem.xl, problem.xu, size=(40, n_var))
    out: dict[str, np.ndarray] = {}
    problem.evaluate(X, out)

    np.testing.assert_allclose(out["F"][:, 0], [_scalar(name, row) for row in X.tolist()], rtol=1e-12, atol=1e-10)


@pytest.mark.parametrize("name", NAMES)
def test_the_optimum_of_a_function_is_zero(name: str) -> None:
    at = {"rosenbrock": 1.0, "schwefel226": 420.96874636, "penalized1": -1.0, "penalized2": 1.0}.get(name, 0.0)
    problem = SingleObjectiveFunction(name, 30)
    out: dict[str, np.ndarray] = {}
    problem.evaluate(np.full((1, 30), at), out)

    assert abs(out["F"][0, 0]) < 1e-9


def test_an_unknown_function_and_too_few_variables_are_rejected() -> None:
    with pytest.raises(ValueError, match="Available: sphere"):
        SingleObjectiveFunction("spheer")
    with pytest.raises(ValueError, match="n_var >= 2"):
        SingleObjectiveFunction("rosenbrock", 1)


@pytest.mark.parametrize("name", sorted(OPTIMA))
def test_a_registered_tour_has_the_published_optimum(name: str) -> None:
    problem = make_problem_selection(name).instantiate()

    assert (problem.n_var, problem.n_obj, problem.encoding) == (100, 1, "permutation")
    assert problem.known_optimum is not None and problem.known_optimum.value == OPTIMA[name] and problem.known_optimum.proven


def test_the_length_of_a_tour_adds_rounded_distances() -> None:
    # The distances are 1.41, 5, 6.10 and 0.5; a half rounds up, as TSPLIB's nint.
    coordinates = [(0.0, 0.0), (1.0, 1.0), (4.0, 5.0), (0.5, 0.0)]
    rounded, exact = TourLengthProblem(coordinates=coordinates), TourLengthProblem(coordinates=coordinates, rounded=False)
    route = np.array([[0, 1, 2, 3]])
    lengths = {}
    for key, problem in (("rounded", rounded), ("exact", exact), ("bi", TSPProblem(coordinates=coordinates))):
        out: dict[str, np.ndarray] = {}
        problem.evaluate(route, out)
        lengths[key] = out["F"][0, 0]

    assert lengths["rounded"] == 1 + 5 + 6 + 1
    assert lengths["exact"] == pytest.approx(lengths["bi"]) == pytest.approx(math.sqrt(2) + 5 + math.sqrt(37.25) + 0.5)
    assert getattr(rounded, "known_optimum", None) is None


@pytest.mark.parametrize("n_cities", [4, 5, 12])
def test_every_two_opt_move_is_evaluated_from_the_edges_it_changes(n_cities: int) -> None:
    problem = TourLengthProblem(coordinates=np.random.default_rng(n_cities).uniform(0, 100, (n_cities, 2)).tolist())
    search = LocalSearch(problem, "two_opt", improvement="best", validate=True)
    for seed in range(5):
        search.start(np.random.default_rng(seed).permutation(n_cities))
        search.run(100_000)
        assert search.at_optimum

    assert problem.incremental("swap") is None


def test_the_shortest_of_all_tours_of_seven_cities_has_no_better_two_opt_move() -> None:
    problem = TourLengthProblem(coordinates=np.random.default_rng(1).uniform(0, 100, (7, 2)).tolist())
    tours = np.array([(0, *rest) for rest in itertools.permutations(range(1, 7))])
    out: dict[str, np.ndarray] = {}
    problem.evaluate(tours, out)
    best = int(np.argmin(out["F"][:, 0]))
    search = LocalSearch(problem, "two_opt")
    search.start(tours[best])
    search.run(10_000)

    assert search.objective == out["F"][best, 0]
