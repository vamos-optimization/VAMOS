"""SA for one objective: the Metropolis rule, the schedule of Johnson et al., its budgets and its results."""

from __future__ import annotations

import itertools
import math
import warnings
from typing import Any

import numpy as np
import pytest

import vamos
from vamos.algorithms import SAConfig
from vamos.engine.algorithm.sa import SA, MetropolisWalk
from vamos.exceptions import ConfigurationError, EvaluationError
from vamos.foundation.eval.backends import SerialEvalBackend
from vamos.foundation.kernel.numba_backend import NumbaKernel
from vamos.foundation.kernel.numpy_backend import NumPyKernel
from vamos.foundation.problem.base import Problem
from vamos.foundation.problem.incremental import IncrementalObjective
from vamos.foundation.problem.tsp import TourLengthProblem


class WholeTour(TourLengthProblem):
    """The same tours, with every neighbour evaluated as a whole solution."""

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


def _ones(x: Any, state: Any, i: int, j: int, data: Any) -> float:
    return state[0] + 1.0 - 2.0 * x[i]


class Ones(Problem):
    """The number of ones: its minimum is 0 and every flip changes it by one."""

    def __init__(self, n_var: int, scale: float = 1.0) -> None:
        self.n_var, self.n_obj, self.xl, self.xu, self.encoding, self.scale = n_var, 1, 0, 1, "binary", scale

    def objectives(self, X: np.ndarray) -> np.ndarray:
        return self.scale * X.sum(axis=1).astype(float)

    def incremental(self, neighborhood: str) -> IncrementalObjective | None:
        return IncrementalObjective(_ones) if self.scale == 1.0 else None


def _cities(n: int, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).uniform(0.0, 1000.0, size=(n, 2))


def _run(problem: Any, budget: int, kernel: Any = None, seed: int = 1, **config: Any) -> dict[str, Any]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # Short budgets end before the solution freezes.
        return SA(config, kernel or NumPyKernel()).run(problem, ("max_evaluations", budget), seed=seed)


def _started(problem: Any, budget: int = 10**9, **config: Any) -> SA:
    algorithm = SA(config, NumPyKernel())
    algorithm.initialize(problem, ("max_evaluations", budget), seed=3)
    return algorithm


# The walk at one temperature.


@pytest.mark.parametrize("engine", ["numpy", "numba", "whole"])
def test_a_walk_reaches_the_boltzmann_distribution(engine: str) -> None:
    # With n independent bits and f the number of ones, each bit is 1 with probability e / (1 + e), e = exp(-1 / T).
    if engine == "numba":
        pytest.importorskip("numba")
    n, temperature = 20, 0.8
    problem = Ones(n) if engine != "whole" else Ones(n, scale=1.0 + 1e-15)
    walk = MetropolisWalk(problem, "bit_flip", kernel=NumbaKernel() if engine == "numba" else NumPyKernel())
    rng = np.random.default_rng(5)
    walk.start(np.zeros(n, dtype=np.int64))
    walk.set_temperature(temperature)
    walk.run(1000, rng)
    seen = [walk.run(25, rng) and walk.objective for _ in range(600)]

    chance = math.exp(-1 / temperature) / (1 + math.exp(-1 / temperature))
    assert np.mean(seen) == pytest.approx(n * chance, rel=0.05)
    assert np.var(seen) == pytest.approx(n * chance * (1 - chance), rel=0.2)


def test_the_counts_of_a_temperature() -> None:
    problem, rng = Ones(10), np.random.default_rng(1)
    walk = MetropolisWalk(problem, "bit_flip", kernel=NumPyKernel())
    walk.start(np.zeros(10, dtype=np.int64))

    assert walk.temperature == math.inf and walk.run(500, rng) == 500
    assert (walk.tried, walk.acceptance, walk.climbed, walk.mean_rise) == (500, 1.0, True, 1.0)

    walk.start(np.ones(10, dtype=np.int64), 10.0)
    walk.set_temperature(1e-300)
    assert (walk.tried, walk.acceptance, walk.improved, walk.mean_rise) == (0, 0.0, False, 0.0)
    walk.run(300, rng)
    assert walk.objective == 0.0 and walk.improved and not walk.climbed and walk.acceptance == 10 / 300


def test_validation_finds_a_wrong_incremental_objective() -> None:
    class Wrong(Ones):
        def incremental(self, neighborhood: str) -> IncrementalObjective:
            return IncrementalObjective(lambda x, state, i, j, data: state[0] + 1.0)

    walk = MetropolisWalk(Wrong(8), "bit_flip", validate=True)
    walk.start(np.ones(8, dtype=np.int64))
    with pytest.raises(EvaluationError, match="the incremental objective of neighbourhood 'bit_flip' gives 9.0"):
        walk.run(10, np.random.default_rng(1))


# The schedule.


def _temperatures(algorithm: SA, count: int, problem: Any) -> list[tuple[str, float, int]]:
    """The stage, the temperature and the evaluations of the next ``count`` temperatures."""
    seen = []
    while len(seen) < count:
        st = algorithm.state
        before, generation = (st.stage, st.walk.temperature, st.n_eval), st.generation
        while st.generation == generation:
            algorithm._step(problem)
        seen.append((before[0], before[1], st.n_eval - before[2]))
    return seen


def test_the_schedule_with_a_given_temperature() -> None:
    problem = TourLengthProblem(coordinates=_cities(10))  # 35 moves.
    algorithm = _started(problem, initial_temperature=50.0, cooling=0.9, size_factor=2.0)

    seen = _temperatures(algorithm, 4, problem)

    assert [(stage, used) for stage, _, used in seen] == [("anneal", 70)] * 4
    np.testing.assert_allclose([t for _, t, _ in seen], [50.0, 45.0, 40.5, 36.45])


def test_the_trial_finds_the_starting_temperature_and_goes_back_to_the_first_solution() -> None:
    problem = TourLengthProblem(coordinates=_cities(40))  # 740 moves.
    algorithm = _started(problem)
    first = algorithm.state.X[0].copy()
    seen = [(*row, 0.0) for row in _temperatures(algorithm, 1, problem)]
    while algorithm.state.stage == "trial":
        walk = algorithm.state.walk
        temperature = walk.temperature
        while algorithm.state.stage == "trial" and walk.temperature == temperature:
            algorithm._step(problem)
        seen.append(("trial", temperature, 740, 0.0))

    assert seen[0][:3] == ("melt", math.inf, 740)
    temperatures = [row[1] for row in seen[1:]]
    np.testing.assert_allclose(temperatures, temperatures[0] * 0.95 ** np.arange(len(temperatures)))
    assert algorithm.state.initial_temperature == temperatures[-1]
    np.testing.assert_array_equal(algorithm.state.walk.x, first)
    # At that temperature, a walk in equilibrium makes about the fraction asked for.
    walk, rng = algorithm.state.walk, np.random.default_rng(0)
    walk.run(20000, rng)
    walk.set_temperature(walk.temperature)
    walk.run(40000, rng)
    assert walk.acceptance == pytest.approx(0.4, abs=0.06)


def test_a_trial_without_worsening_moves_or_with_too_many_neutral_ones_ends() -> None:
    class Constant(Ones):
        def objectives(self, X: np.ndarray) -> np.ndarray:
            return np.zeros(X.shape[0])

        def incremental(self, neighborhood: str) -> None:
            return None

    class MostlyNeutral(Constant):
        def objectives(self, X: np.ndarray) -> np.ndarray:
            return X[:, 0].astype(float)

    for problem in (Constant(12), MostlyNeutral(12)):
        result = _run(problem, 5000, neighborhood="bit_flip")
        assert result["F"].tolist() == [[0.0]] and result["evaluations"] == 5000
        assert result["initial_temperature"] is not None and result["initial_temperature"] > 0


def test_a_solution_freezes_after_five_temperatures_without_progress() -> None:
    problem = Ones(20)
    algorithm = _started(problem, neighborhood="bit_flip", initial_temperature=1e-6, size_factor=30.0)
    st = algorithm.state

    counters = []
    while st.annealings == 0:
        _temperatures(algorithm, 1, problem)
        counters.append((st.frozen, st.walk.objective))
    # Without heat the first temperature descends to the optimum, which resets the counter and then counts one.
    assert counters == [(k, 0.0) for k in range(1, 6)] and st.restarting

    algorithm._step(problem)
    assert not st.restarting and st.n_eval == 5 * 600 + 2 and st.walk.temperature == 1e-6
    assert st.walk.objective > 0 and st.F[0, 0] == 0.0  # Another random solution; the best one stays.


def test_a_budget_that_ends_before_the_solution_freezes_warns() -> None:
    problem = TourLengthProblem(coordinates=_cities(30))
    with pytest.warns(RuntimeWarning, match="SA spent its 5000 evaluations before the solution froze"):
        vamos.optimize(problem, algorithm="sa", max_evaluations=5000, seed=1, engine="numpy")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        config = SAConfig(cooling=0.5, size_factor=1.0)
        result = vamos.optimize(problem, algorithm="sa", algorithm_config=config, max_evaluations=40000, seed=1, engine="numpy")
    assert result.data["annealings"] >= 1


# The runs.


@pytest.mark.parametrize("neighborhood", ["two_opt", "swap", "insertion"])
def test_it_finds_the_shortest_tour_of_a_small_problem(neighborhood: str) -> None:
    problem = TourLengthProblem(coordinates=_cities(8))
    tours = np.array([(0, *rest) for rest in itertools.permutations(range(1, 8))])
    out: dict[str, np.ndarray] = {}
    problem.evaluate(tours, out)

    result = _run(problem, 20000, neighborhood=neighborhood, size_factor=4.0)

    assert result["F"].tolist() == [[out["F"].min()]]


def test_constraints_put_feasibility_first() -> None:
    problem = Knapsack(10)
    every = np.array(list(itertools.product((0, 1), repeat=10)))
    feasible = every[problem.constraints(every) <= 0]

    result = _run(problem, 12000, neighborhood="bit_flip")

    assert result["F"][0, 0] == problem.objectives(feasible).min()
    assert result["G"][0, 0] == problem.constraints(result["X"])[0] <= 0


@pytest.mark.parametrize("budget", [1, 2, 299, 5000])
@pytest.mark.parametrize("problem_type", [TourLengthProblem, WholeTour])
def test_a_run_spends_its_exact_budget(problem_type: type[TourLengthProblem], budget: int) -> None:
    problem = problem_type(coordinates=_cities(20))
    result = _run(problem, budget)
    out: dict[str, np.ndarray] = {}
    problem.evaluate(result["X"], out)

    assert result["evaluations"] == budget
    np.testing.assert_array_equal(out["F"], result["F"])


@pytest.mark.parametrize("rounded", [True, False])
def test_every_way_of_evaluating_gives_the_same_run(rounded: bool) -> None:
    pytest.importorskip("numba")
    # The moves are given: without them, the tours evaluated whole would get swaps.
    cities, config = _cities(12), {"neighborhood": "two_opt", "size_factor": 2.0, "cooling": 0.8}
    problem = TourLengthProblem(coordinates=cities, rounded=rounded)
    expected = _run(WholeTour(coordinates=cities, rounded=rounded), 12000, **config)

    asked = SA(config, NumPyKernel())
    asked.initialize(problem, ("max_evaluations", 12000), seed=1)
    while not asked.should_terminate():
        asked.tell(SerialEvalBackend().evaluate(asked.ask(), problem))

    assert expected["annealings"] >= 2  # The run covers the trial, the first annealing and new solutions.
    for result in (_run(problem, 12000, **config), _run(problem, 12000, NumbaKernel(), **config), asked.result()):
        np.testing.assert_array_equal(result["current"]["X"], expected["current"]["X"])
        np.testing.assert_allclose(result["F"], expected["F"], rtol=1e-12)
        if rounded:  # Otherwise the best tour, met again backwards or from another city, may win by a rounding error.
            np.testing.assert_array_equal(result["X"], expected["X"])
        for key in ("evaluations", "generation", "annealings"):
            assert result[key] == expected[key]
        np.testing.assert_allclose(result["temperature"], expected["temperature"], rtol=1e-9)


@pytest.mark.parametrize("neighborhood", ["two_opt", "bit_flip"])
def test_a_solution_without_neighbors_is_replaced(neighborhood: str) -> None:
    problem = TourLengthProblem(n_cities=3) if neighborhood == "two_opt" else Ones(1)
    result = _run(problem, 200, neighborhood=neighborhood)

    assert result["evaluations"] == 200 and result["F"][0, 0] == (6.0 if neighborhood == "two_opt" else 0.0)


def test_the_best_solution_is_not_lost_when_the_walk_leaves_it() -> None:
    problem = TourLengthProblem(coordinates=_cities(30))
    config = SAConfig(initial_temperature=200.0, cooling=0.999)
    with pytest.warns(RuntimeWarning):
        result = vamos.optimize(problem, algorithm="sa", algorithm_config=config, max_evaluations=6000, seed=1, engine="numpy")

    assert result.incumbent is not None and result.F[0, 0] == result.incumbent["value"]
    assert result.data["current"]["F"][0, 0] > result.F[0, 0]


def test_a_run_reaches_a_published_optimum_and_stops() -> None:
    pytest.importorskip("numba")
    result = vamos.optimize(
        "tsp_kroa100", algorithm="sa", termination=("any", {"max_evaluations": 50_000_000, "target": 21282}), seed=1, engine="numba"
    )

    assert result.meta["stopped_by"] == "target" and result.optimum_gap == 0.0


# The configuration.


def test_the_defaults_are_those_of_the_paper() -> None:
    expected = {"initial_acceptance": 0.4, "cooling": 0.95, "size_factor": 16.0, "min_acceptance": 0.02, "initial_temperature": None}
    assert {key: SAConfig.default().to_dict()[key] for key in expected} == expected
    assert (SAConfig.default().neighborhood, SAConfig.default("binary").neighborhood) == (None, "bit_flip")
    built = (
        SAConfig.builder()
        .neighborhood("swap")
        .initial_acceptance(0.9)
        .initial_temperature(3.5)
        .cooling(0.99)
        .size_factor(1)
        .min_acceptance(0.01)
        .build()
    )
    assert built == SAConfig("swap", 0.9, 3.5, 0.99, 1, 0.01)


@pytest.mark.parametrize(
    ("config", "message"),
    [
        ({"neighborhood": "two_opts"}, "two_opt"),
        ({"initial_acceptance": 1.0}, "initial_acceptance must be a number between 0 and 1"),
        ({"cooling": 0.0}, "cooling must be a number between 0 and 1"),
        ({"cooling": float("nan")}, "cooling must be a number"),
        ({"size_factor": 0}, "size_factor must be a number positive"),
        ({"size_factor": float("inf")}, "size_factor"),
        ({"min_acceptance": -0.1}, "min_acceptance must be a number at least 0"),
        ({"initial_temperature": -1.0}, "initial_temperature must be a number positive"),
        ({"cooling": True}, "cooling"),
    ],
)
def test_wrong_settings_are_rejected(config: dict[str, Any], message: str) -> None:
    with pytest.raises(ConfigurationError, match=message):
        SAConfig(**config)


def test_sa_has_no_population_and_needs_one_objective() -> None:
    with pytest.raises(ConfigurationError, match="SA follows one solution and has no population"):
        vamos.optimize("tsp_kroa100", algorithm="sa", pop_size=10, max_evaluations=100)
    with pytest.raises(ConfigurationError, match="n_gen gives no budget"):
        vamos.optimize("tsp_kroa100", algorithm="sa", termination=("n_gen", 10))
    with pytest.raises(ConfigurationError, match="at most 1 objective"):
        vamos.optimize("kroa100", algorithm="sa", max_evaluations=100)
    with pytest.raises(ConfigurationError, match="permutation and binary variables"):
        vamos.optimize("sphere", algorithm="sa", max_evaluations=100)
