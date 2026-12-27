"""VNS for one objective: how the size of its shaking changes, its searches and its configuration."""

from __future__ import annotations

import itertools
from typing import Any

import numpy as np
import pytest

import vamos
from vamos.algorithms import VNSConfig
from vamos.engine.algorithm.components.move_search import Solution
from vamos.engine.algorithm.vns import VNS
from vamos.exceptions import ConfigurationError
from vamos.foundation.kernel.numpy_backend import NumPyKernel
from vamos.foundation.problem.base import Problem
from vamos.foundation.problem.tsp import TourLengthProblem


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


def _tours(n: int, seed: int = 0, *, rounded: bool = True) -> TourLengthProblem:
    return TourLengthProblem(coordinates=np.random.default_rng(seed).uniform(0.0, 1000.0, size=(n, 2)), rounded=rounded)


def _run(problem: Any, budget: int, seed: int = 1, **config: Any) -> dict[str, Any]:
    return VNS(config, NumPyKernel()).run(problem, ("max_evaluations", budget), seed=seed)


class Recorded(VNS):
    """VNS that keeps, for each iteration: its ``k``, the edges its shaking replaced, and the current length after it."""

    seen: list[tuple[int, int, float]]
    shaken: tuple[int, int] = (0, 0)

    def _change(self, st: Any, x: np.ndarray) -> np.ndarray:
        changed = super()._change(st, x)
        self.shaken = st.k, len(_edges(x) - _edges(changed))
        return changed

    def _decide(self, st: Any, current: Any, found: Any) -> Any:
        chosen = super()._decide(st, current, found)
        self.seen.append((*self.shaken, chosen.objective))
        return chosen


def _edges(tour: np.ndarray) -> set[frozenset[int]]:
    return {frozenset((int(a), int(b))) for a, b in zip(tour, np.roll(tour, -1), strict=True)}


@pytest.mark.parametrize("rounded", [True, False])
@pytest.mark.parametrize(("k_min", "k_max", "k_step"), [(2, None, 1), (3, 9, 2), (4, 4, 1)])
def test_the_shaking_grows_until_the_solution_improves(k_min: int, k_max: int | None, k_step: int, rounded: bool) -> None:
    n = 30
    algorithm = Recorded({"improvement": "first", "k_min": k_min, "k_max": k_max, "k_step": k_step}, NumPyKernel())
    algorithm.seen = seen = []
    algorithm.run(_tours(n, seed=1, rounded=rounded), ("max_evaluations", 80000), seed=2)

    assert len(seen) > 40 and seen[1][0] == k_min
    improved = 0
    for (_, _, before), (k, changed, after), (following, _, _) in zip(seen, seen[1:], seen[2:], strict=False):
        assert changed == k
        if after < before - 1e-9:
            improved += 1
            assert following == k_min
        else:
            # The same tour written in another way, with another rounding, is not an improvement.
            assert after == before and following == (k_min if k + k_step > (k_max or n) else k + k_step)
    assert improved > 0


@pytest.mark.parametrize(("smaller_by", "better"), [(1e-14, False), (1e-9, True)])
def test_the_rounding_of_the_objective_is_not_an_improvement(smaller_by: float, better: bool) -> None:
    algorithm = VNS({"k_min": 3}, NumPyKernel())
    algorithm.initialize(_tours(30, rounded=False), ("max_evaluations", 10**6), seed=1)
    st = algorithm.state
    st.generation, st.k, current = 5, 7, st.current
    # The same closed tour from another city, whose distances add up in another order.
    found = Solution(np.roll(current.x, 7), current.objective * (1.0 - smaller_by))

    assert (algorithm._decide(st, current, found) is found) is better
    assert st.k == (3 if better else 8)


@pytest.mark.parametrize("shaking", ["k_opt", "swap", "insertion"])
def test_it_finds_the_shortest_tour_of_a_small_problem(shaking: str) -> None:
    problem = _tours(8)
    tours = np.array([(0, *rest) for rest in itertools.permutations(range(1, 8))])
    out: dict[str, np.ndarray] = {}
    problem.evaluate(tours, out)

    result = _run(problem, 6000, shaking=shaking)

    assert result["F"].tolist() == [[out["F"].min()]] == result["current"]["F"].tolist()
    assert 1 <= result["k"] <= 8


def test_constraints_put_feasibility_first() -> None:
    problem = Knapsack(10)
    every = np.array(list(itertools.product((0, 1), repeat=10)))
    feasible = every[problem.constraints(every) <= 0]

    result = _run(problem, 8000, neighborhood="bit_flip", shaking="bit_flip")

    assert result["F"][0, 0] == problem.objectives(feasible).min()
    assert result["G"][0, 0] == problem.constraints(result["X"])[0] <= 0


@pytest.mark.parametrize("n", [1, 2, 3, 4, 5])
def test_a_handful_of_cities_is_enough(n: int) -> None:
    result = _run(_tours(n), 200)

    assert result["evaluations"] == 200 and sorted(result["X"][0]) == list(range(n))


def test_vns_has_no_population() -> None:
    with pytest.raises(ConfigurationError, match="VNS follows one solution and has no population"):
        vamos.optimize("tsp_kroa100", algorithm="vns", pop_size=10, max_evaluations=100)
    with pytest.raises(ConfigurationError, match="n_gen gives no budget"):
        vamos.optimize("tsp_kroa100", algorithm="vns", termination=("n_gen", 10))


# The configuration.


def test_the_default_of_each_encoding() -> None:
    default = VNSConfig.default()
    assert (default.neighborhood, default.shaking, default.k_min) == (None, None, None)
    tour = VNSConfig("two_opt")
    assert (tour.neighborhood, tour.improvement, tour.shaking) == ("two_opt", "best", "k_opt")
    assert (tour.k_min, tour.k_max, tour.k_step) == (2, None, 1)
    assert default.for_problem(_tours(8)) == tour
    # Each neighbourhood has a shaking that goes with it, unless the configuration gives another.
    assert [VNSConfig(name).shaking for name in ("swap", "insertion", "bit_flip")] == ["swap", "insertion", "bit_flip"]
    assert (VNSConfig("swap").k_min, VNSConfig(shaking="swap").for_problem(_tours(8)).shaking) == (1, "swap")
    binary = VNSConfig.default("binary")
    assert (binary.neighborhood, binary.shaking, binary.k_min) == ("bit_flip", "bit_flip", 1)
    built = VNSConfig.builder().neighborhood("insertion").improvement("first").shaking("swap").k_min(2).k_max(9).k_step(3).build()
    assert built == VNSConfig("insertion", "first", "swap", 2, 9, 3)
    assert VNSConfig.from_dict(built.to_dict()) == built


@pytest.mark.parametrize(
    ("config", "message"),
    [
        ({"neighborhood": "two_opts"}, "two_opt"),
        ({"improvement": "steepest"}, "must be one of first, best"),
        ({"shaking": "double_bridge"}, "must be one of k_opt, swap, insertion, bit_flip"),
        ({"neighborhood": "two_opt", "shaking": "bit_flip"}, "changes binary ones"),
        ({"neighborhood": "bit_flip", "shaking": "k_opt"}, "moves binary solutions"),
        ({"k_min": 0}, "at least 1"),
        ({"neighborhood": "two_opt", "k_min": 1}, "at least 2 for the shaking 'k_opt'"),
        ({"shaking": "swap", "k_min": 0}, "at least 1 for the shaking 'swap'"),
        ({"k_min": 5, "k_max": 4}, "at least 5, its k_min"),
        ({"k_step": 0}, "k_step must be an integer of at least 1"),
        ({"k_max": 7.5}, "k_max must be an integer"),
        ({"k_step": True}, "k_step must be an integer"),
    ],
)
def test_wrong_settings_are_rejected(config: dict[str, Any], message: str) -> None:
    with pytest.raises(ConfigurationError, match=message):
        VNSConfig(**config)


def test_a_setting_that_does_not_fit_the_moves_of_the_problem_is_rejected() -> None:
    for config, message in (({"k_min": 1}, "at least 2 for the shaking 'k_opt'"), ({"shaking": "bit_flip"}, "changes binary ones")):
        with pytest.raises(ConfigurationError, match=message):
            VNS(config, NumPyKernel()).run(_tours(8), ("max_evaluations", 100), seed=1)
