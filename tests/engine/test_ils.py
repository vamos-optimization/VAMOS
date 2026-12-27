"""ILS for one objective: its acceptance, its budgets, which VNS shares, and its results."""

from __future__ import annotations

import itertools
from typing import Any

import numpy as np
import pytest

import vamos
from vamos.algorithms import ILSConfig
from vamos.engine.algorithm.ils import ILS
from vamos.engine.algorithm.vns import VNS
from vamos.engine.hooks.live_viz import NoOpLiveVisualization
from vamos.exceptions import ConfigurationError
from vamos.foundation.eval.backends import SerialEvalBackend
from vamos.foundation.kernel.numba_backend import NumbaKernel
from vamos.foundation.kernel.numpy_backend import NumPyKernel
from vamos.foundation.problem.base import Problem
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


def _cities(n: int, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).uniform(0.0, 1000.0, size=(n, 2))


def _run(problem: Any, budget: int, kernel: Any = None, seed: int = 1, **config: Any) -> dict[str, Any]:
    return ILS(config, kernel or NumPyKernel()).run(problem, ("max_evaluations", budget), seed=seed)


# The search.


@pytest.mark.parametrize("improvement", ["first", "best"])
@pytest.mark.parametrize("neighborhood", ["two_opt", "swap", "insertion"])
def test_it_finds_the_shortest_tour_of_a_small_problem(neighborhood: str, improvement: str) -> None:
    problem = TourLengthProblem(coordinates=_cities(8))
    tours = np.array([(0, *rest) for rest in itertools.permutations(range(1, 8))])
    out: dict[str, np.ndarray] = {}
    problem.evaluate(tours, out)

    result = _run(problem, 6000, neighborhood=neighborhood, improvement=improvement)

    assert result["F"].tolist() == [[out["F"].min()]]


@pytest.mark.parametrize("acceptance", ["better", "random_walk"])
def test_constraints_put_feasibility_first(acceptance: str) -> None:
    problem = Knapsack(10)
    every = np.array(list(itertools.product((0, 1), repeat=10)))
    feasible = every[problem.constraints(every) <= 0]

    result = _run(problem, 8000, neighborhood="bit_flip", perturbation=("bit_flip", {"strength": 4}), acceptance=acceptance)

    assert result["F"][0, 0] == problem.objectives(feasible).min()
    assert result["G"][0, 0] == problem.constraints(result["X"])[0] <= 0


def test_the_acceptance_rule_decides_which_local_optimum_goes_on() -> None:
    problem = TourLengthProblem(coordinates=_cities(25))

    def currents(acceptance: str) -> list[float]:
        algorithm = ILS({"acceptance": acceptance}, NumPyKernel())
        algorithm.initialize(problem, ("max_evaluations", 12000), seed=4)
        seen = []
        while not algorithm.should_terminate():
            generation = algorithm.state.generation
            algorithm.tell(SerialEvalBackend().evaluate(algorithm.ask(), problem))
            if algorithm.state.generation > generation:
                seen.append(algorithm.state.current.objective)
                assert float(algorithm.state.F[0, 0]) == min(seen)
        return seen

    better, walk = currents("better"), currents("random_walk")
    assert len(better) > 8 and better == sorted(better, reverse=True)
    assert better[0] == walk[0] and any(after > before for before, after in itertools.pairwise(walk))


@pytest.mark.parametrize("budget", [1, 2, 299, 5000])
@pytest.mark.parametrize("problem_type", [TourLengthProblem, WholeTour])
@pytest.mark.parametrize("algorithm", [ILS, VNS])
def test_a_run_spends_its_exact_budget(algorithm: type[ILS] | type[VNS], problem_type: type[TourLengthProblem], budget: int) -> None:
    problem = problem_type(coordinates=_cities(20))
    result = algorithm({}, NumPyKernel()).run(problem, ("max_evaluations", budget), seed=1)
    out: dict[str, np.ndarray] = {}
    problem.evaluate(result["X"], out)

    assert result["evaluations"] == budget
    np.testing.assert_array_equal(out["F"], result["F"])


@pytest.mark.parametrize("improvement", ["first", "best"])
@pytest.mark.parametrize("rounded", [True, False])
@pytest.mark.parametrize("algorithm", [ILS, VNS])
def test_every_way_of_evaluating_gives_the_same_run(algorithm: type[ILS] | type[VNS], rounded: bool, improvement: str) -> None:
    pytest.importorskip("numba")
    cities = _cities(20)
    problem = TourLengthProblem(coordinates=cities, rounded=rounded)
    whole = WholeTour(coordinates=cities, rounded=rounded)
    config, termination = {"improvement": improvement}, ("max_evaluations", 4000)
    expected = algorithm(config, NumPyKernel()).run(whole, termination, seed=1)

    asked = algorithm(config, NumPyKernel())
    asked.initialize(problem, termination, seed=1)
    while not asked.should_terminate():
        asked.tell(SerialEvalBackend().evaluate(asked.ask(), problem))

    for result in (
        algorithm(config, NumPyKernel()).run(problem, termination, seed=1),
        algorithm(config, NumbaKernel()).run(problem, termination, seed=1),
        asked.result(),
    ):
        np.testing.assert_array_equal(result["X"], expected["X"])
        np.testing.assert_allclose(result["F"], expected["F"], rtol=1e-12)
        assert (result["evaluations"], result["generation"]) == (4000, expected["generation"])


def test_the_best_tour_seen_before_the_budget_ends_a_descent_is_the_result() -> None:
    problem = TourLengthProblem(coordinates=_cities(60))
    result = vamos.optimize(problem, algorithm="ils", max_evaluations=700, seed=1, engine="numpy", trace=True)

    assert result.data["generation"] == 0  # Still in its first descent.
    assert result.incumbent is not None and result.F[0, 0] == result.incumbent["value"]
    assert result.trace is not None and result.trace.value_at(1) > result.F[0, 0]


def test_the_backend_evaluates_the_whole_solutions() -> None:
    class Counting(SerialEvalBackend):
        rows = 0

        def evaluate(self, X: np.ndarray, problem: Any) -> Any:
            self.rows += X.shape[0]
            return super().evaluate(X, problem)

    every, only_starts = Counting(), Counting()
    vamos.optimize(WholeTour(coordinates=_cities(12)), algorithm="ils", max_evaluations=900, seed=1, eval_strategy=every)
    result = vamos.optimize(
        TourLengthProblem(coordinates=_cities(12)), algorithm="ils", max_evaluations=900, seed=1, engine="numpy", eval_strategy=only_starts
    )

    # The moves of an incremental objective are evaluated in the kernel; the backend sees where each descent starts.
    assert every.rows == 900 and only_starts.rows == result.data["generation"] + 1


# Runs through ``optimize``, studies and artifacts.


def test_a_run_reaches_a_published_optimum_and_stops() -> None:
    pytest.importorskip("numba")
    result = vamos.optimize(
        "tsp_kroa100", algorithm="ils", termination=("any", {"max_evaluations": 20_000_000, "target": 21282}), seed=1, engine="numba"
    )

    assert result.meta["stopped_by"] == "target" and result.optimum_gap == 0.0
    assert result.incumbent is not None and result.incumbent["evaluations"] <= result.data["evaluations"]


def test_stagnation_ends_a_run() -> None:
    problem = TourLengthProblem(coordinates=_cities(10))
    result = vamos.optimize(problem, algorithm="ils", termination=("any", {"max_evaluations": 200000, "stagnation": 5000}), seed=1)

    assert result.meta["stopped_by"] == "stagnation" and result.data["evaluations"] < 200000


def test_the_live_callback_gets_every_local_optimum() -> None:
    class Recorder(NoOpLiveVisualization):
        def __init__(self) -> None:
            self.best: list[float] = []

        def on_generation(self, generation: int, F: Any = None, X: Any = None, stats: Any = None) -> None:
            assert generation == len(self.best)
            self.best.append(float(F[0, 0]))

        def should_stop(self) -> bool:
            return len(self.best) > 6

    recorder = Recorder()
    result = vamos.optimize(TourLengthProblem(coordinates=_cities(30)), algorithm="ils", max_evaluations=10**6, seed=1, live_viz=recorder)

    assert result.data["generation"] == 6 and recorder.best == sorted(recorder.best, reverse=True)
    assert result.F[0, 0] == recorder.best[-1]


def test_ils_has_no_population() -> None:
    with pytest.raises(ConfigurationError, match="ILS follows one solution and has no population"):
        vamos.optimize("tsp_kroa100", algorithm="ils", pop_size=10, max_evaluations=100)
    with pytest.raises(ConfigurationError, match="n_gen gives no budget"):
        vamos.optimize("tsp_kroa100", algorithm="ils", termination=("n_gen", 10))
    with pytest.raises(ConfigurationError, match="n_gen gives no budget"):
        vamos.optimize("tsp_kroa100", algorithm="ils", termination=("any", {"n_gen": 10, "max_evaluations": 100}))

    result = vamos.optimize("tsp_kroa100", algorithm="ils", max_evaluations=50, seed=1, engine="numpy")
    assert "pop_size" not in result.meta["default_sources"]
    assert result.meta["run_artifact_resolved_spec"]["population"]["initial_size"] == 1


def test_a_study_plans_it_next_to_an_algorithm_with_a_population() -> None:
    spec = vamos.StudySpec(
        problems=["tsp_kroa100"], algorithms=["ils", "nsgaii"], seeds=[1], max_evaluations=300, pop_size=20, engine="numpy"
    )
    specs = [task.resolved_run_spec for task in vamos.plan_study(spec).plan.tasks]

    assert [resolved["population"]["initial_size"] for resolved in specs] == [1, 20]
    assert "/pop_size" not in {item["field"] for item in specs[0]["defaults_applied"]}


# The configuration.


def test_the_default_of_each_encoding() -> None:
    assert ILSConfig.default().to_dict()["perturbation"] == ("double_bridge", {})
    binary = ILSConfig.default("binary")
    assert (binary.neighborhood, binary.perturbation) == ("bit_flip", ("bit_flip", {"strength": 3}))
    built = (
        ILSConfig.builder().neighborhood("insertion").improvement("best").perturbation("swap", strength=2).acceptance("random_walk").build()
    )
    assert built == ILSConfig("insertion", "best", ("swap", {"strength": 2}), "random_walk")


@pytest.mark.parametrize(
    ("config", "message"),
    [
        ({"neighborhood": "two_opts"}, "two_opt"),
        ({"improvement": "steepest"}, "must be one of first, best"),
        ({"acceptance": "always"}, "must be one of better, random_walk"),
        ({"perturbation": ("double_bridge", {"strength": 2})}, "does not take strength"),
        ({"perturbation": ("swap", {"strength": 0})}, "positive integer"),
        ({"perturbation": ("shake", {})}, "must be one of"),
        ({"perturbation": ("bit_flip", {})}, "changes binary ones"),
        ({"neighborhood": "bit_flip"}, "moves binary solutions"),
    ],
)
def test_wrong_settings_are_rejected(config: dict[str, Any], message: str) -> None:
    with pytest.raises(ConfigurationError, match=message):
        ILSConfig(**config)


def test_ils_needs_one_objective_and_its_encodings() -> None:
    with pytest.raises(ConfigurationError, match="at most 1 objective"):
        vamos.optimize("kroa100", algorithm="ils", max_evaluations=100)
    with pytest.raises(ConfigurationError, match="permutation and binary variables"):
        vamos.optimize("sphere", algorithm="ils", max_evaluations=100)
    with pytest.raises(ConfigurationError, match="Neighbourhood 'two_opt' moves permutation"):
        vamos.optimize(Knapsack(10), algorithm="ils", algorithm_config=ILSConfig(), max_evaluations=100)
