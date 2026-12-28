"""ILS for one objective: its perturbations, its acceptance, its budgets and its results."""

from __future__ import annotations

import itertools
from typing import Any

import numpy as np
import pytest

import vamos
from vamos.algorithms import ILSConfig
from vamos.engine.algorithm.ils import ILS
from vamos.engine.algorithm.ils.perturbation import bit_flips, double_bridge, swaps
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


class Assignment(Problem):
    """The cost of giving the item ``x[i]`` to the place ``i``: every position matters, the first one too."""

    def __init__(self, n_var: int, seed: int = 0) -> None:
        self.n_var, self.n_obj, self.xl, self.xu, self.encoding = n_var, 1, 0, n_var - 1, "permutation"
        self.costs = np.random.default_rng(seed).uniform(0.0, 100.0, (n_var, n_var))
        self.evaluated = 0

    def objectives(self, X: np.ndarray) -> np.ndarray:
        self.evaluated += X.shape[0]
        return self.costs[np.arange(self.n_var), X].sum(axis=1)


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


def _edges(tour: np.ndarray) -> set[frozenset[int]]:
    return {frozenset((int(a), int(b))) for a, b in zip(tour, np.roll(tour, -1), strict=True)}


def _arcs(tour: np.ndarray) -> set[tuple[int, int]]:
    return {(int(a), int(b)) for a, b in zip(tour, np.roll(tour, -1), strict=True)}


# The perturbations.


@pytest.mark.parametrize("n", [8, 9, 50])
def test_the_double_bridge_changes_four_edges_and_reverses_nothing(n: int) -> None:
    rng = np.random.default_rng(n)
    tour = rng.permutation(n)
    changed = set()
    for _ in range(300):
        other = double_bridge(tour, rng)
        assert sorted(other) == list(range(n))
        removed, added = _arcs(tour) - _arcs(other), _arcs(other) - _arcs(tour)
        assert len(removed) == len(added) == 4
        changed.add(len(_edges(tour) - _edges(other)))
    # A new arc can only be an old edge backwards when a part has one city between two cuts.
    assert max(changed) == 4


def test_the_double_bridge_cuts_any_four_edges_with_the_same_probability() -> None:
    rng, tour, counts = np.random.default_rng(1), np.arange(6), {}
    for _ in range(15000):
        removed = frozenset(a for a, _ in _arcs(tour) - _arcs(double_bridge(tour, rng)))
        counts[removed] = counts.get(removed, 0) + 1

    assert set(counts) == {frozenset(cut) for cut in itertools.combinations(range(6), 4)}
    assert min(counts.values()) > 880 and max(counts.values()) < 1120  # 1000 each, with a deviation of 31.


def test_the_double_bridge_leaves_a_tour_without_four_edges_as_it_is() -> None:
    assert sorted(double_bridge(np.arange(4), np.random.default_rng(0))) == [0, 1, 2, 3]
    tour = np.arange(3)
    other = double_bridge(tour, np.random.default_rng(0))
    assert other.tolist() == [0, 1, 2] and other is not tour


def test_the_strength_of_swaps_and_bit_flips() -> None:
    rng = np.random.default_rng(2)
    tour, bits = np.arange(30), np.zeros(30, dtype=np.int64)

    assert all((swaps(tour, 1, rng) != tour).sum() == 2 for _ in range(50))
    assert max((swaps(tour, 4, rng) != tour).sum() for _ in range(50)) == 8
    assert all(bit_flips(bits, 5, rng).sum() == 5 for _ in range(50))
    assert bit_flips(bits[:3], 5, rng).sum() == 3 and bits.sum() == 0
    assert swaps(np.array([0]), 3, rng).tolist() == [0]


# The search.


@pytest.mark.parametrize("seed", range(5))
def test_the_default_moves_reach_every_position_of_a_permutation(seed: int) -> None:
    problem = Assignment(6)
    best = problem.objectives(np.array(list(itertools.permutations(range(6))))).min()

    result = vamos.optimize(problem, algorithm="ils", max_evaluations=4000, seed=seed, engine="numpy")

    assert result.F[0, 0] == best


def test_the_default_moves_are_those_of_the_problem() -> None:
    class Swapped(TourLengthProblem):
        def incremental(self, neighborhood: str) -> Any:
            return super().incremental("two_opt") if neighborhood == "swap" else None

    tour, swapped = TourLengthProblem(coordinates=_cities(8)), Swapped(coordinates=_cities(8))
    for problem, moves, change in (
        (tour, "two_opt", ("double_bridge", {})),
        (swapped, "swap", ("swap", {"strength": 3})),
        (WholeTour(coordinates=_cities(8)), "swap", ("swap", {"strength": 3})),
        (Knapsack(8), "bit_flip", ("bit_flip", {"strength": 3})),
    ):
        config = ILSConfig().for_problem(problem)
        assert (config.neighborhood, config.perturbation) == (moves, change)
        assert config.for_problem(tour) is config

    assert ILSConfig(perturbation=("swap", {"strength": 1})).for_problem(tour) == ILSConfig(
        "two_opt", perturbation=("swap", {"strength": 1})
    )
    # Without a change of its own, a configuration gets the one that goes with its moves.
    assert ILSConfig("insertion").perturbation == ("swap", {"strength": 3})
    assert ILSConfig("two_opt").perturbation == ("double_bridge", {})


def test_one_algorithm_takes_the_moves_of_each_problem_it_runs() -> None:
    algorithm = ILS({}, NumPyKernel())
    for problem in (TourLengthProblem(coordinates=_cities(8)), Assignment(6), Knapsack(8)):
        fresh = ILS({}, NumPyKernel()).run(problem, ("max_evaluations", 500), seed=2)
        again = algorithm.run(problem, ("max_evaluations", 500), seed=2)
        np.testing.assert_array_equal(again["X"], fresh["X"])


@pytest.mark.parametrize("n", [1, 2, 3])
def test_it_runs_with_fewer_than_four_items(n: int) -> None:
    for problem in (TourLengthProblem(coordinates=_cities(n)), Assignment(n)):
        for config in ({}, {"perturbation": ("double_bridge", {})}, {"neighborhood": "insertion"}):
            assert _run(problem, 50, **config)["evaluations"] == 50
    problem = Assignment(n)
    best = problem.objectives(np.array(list(itertools.permutations(range(n))))).min()
    assert _run(problem, 50)["F"][0, 0] == best


def test_whole_solutions_are_evaluated_one_by_one_between_two_checks_of_the_stop_conditions() -> None:
    problem = Assignment(40)

    class Stopper(NoOpLiveVisualization):
        def should_stop(self) -> bool:
            return problem.evaluated >= 30

    # The first descent alone needs hundreds of evaluations.
    result = vamos.optimize(problem, algorithm="ils", max_evaluations=5000, seed=1, engine="numpy", live_viz=Stopper())

    assert problem.evaluated == result.data["evaluations"] == 30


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
def test_a_run_spends_its_exact_budget(problem_type: type[TourLengthProblem], budget: int) -> None:
    problem = problem_type(coordinates=_cities(20))
    result = _run(problem, budget)
    out: dict[str, np.ndarray] = {}
    problem.evaluate(result["X"], out)

    assert result["evaluations"] == budget
    np.testing.assert_array_equal(out["F"], result["F"])


@pytest.mark.parametrize("improvement", ["first", "best"])
@pytest.mark.parametrize("rounded", [True, False])
def test_every_way_of_evaluating_gives_the_same_run(rounded: bool, improvement: str) -> None:
    pytest.importorskip("numba")
    cities = _cities(20)
    problem = TourLengthProblem(coordinates=cities, rounded=rounded)
    whole = WholeTour(coordinates=cities, rounded=rounded)
    # The moves are given: without them, the tours evaluated whole would get swaps.
    config = {"neighborhood": "two_opt", "improvement": improvement}
    expected = _run(whole, 4000, **config)

    asked = ILS(config, NumPyKernel())
    asked.initialize(problem, ("max_evaluations", 4000), seed=1)
    while not asked.should_terminate():
        asked.tell(SerialEvalBackend().evaluate(asked.ask(), problem))

    for result in (
        _run(problem, 4000, **config),
        _run(problem, 4000, NumbaKernel(), **config),
        asked.result(),
    ):
        assert _edges(result["X"][0]) == _edges(expected["X"][0])
        if rounded:  # Otherwise the best tour, met again backwards, may win by a rounding error.
            np.testing.assert_array_equal(result["X"], expected["X"])
        np.testing.assert_allclose(result["F"], expected["F"], rtol=1e-12)
        assert (result["evaluations"], result["generation"]) == (4000, expected["generation"])


def test_the_best_tour_seen_before_the_budget_ends_a_descent_is_the_result() -> None:
    problem = TourLengthProblem(coordinates=_cities(60))
    result = vamos.optimize(problem, algorithm="ils", max_evaluations=700, seed=1, engine="numpy", trace=True)

    assert result.data["generation"] == 0  # Still in its first descent.
    assert result.incumbent is not None and result.F[0, 0] == result.incumbent["value"]
    assert result.trace is not None and result.trace.value_at(1) > result.F[0, 0]


@pytest.mark.parametrize("improvement", ["first", "best"])
@pytest.mark.parametrize("budget", [2, 40, 300])
@pytest.mark.parametrize("problem_type", [TourLengthProblem, WholeTour, Knapsack])
def test_a_neighbor_evaluated_just_before_the_budget_ends_counts(problem_type: Any, budget: int, improvement: str) -> None:
    """A steepest descent evaluates a whole neighbourhood before it moves; the run may end in the middle."""
    problem = Knapsack(30) if problem_type is Knapsack else problem_type(coordinates=_cities(30))
    config = ILSConfig.builder().improvement(improvement).build()
    result = vamos.optimize(problem, algorithm="ils", algorithm_config=config, max_evaluations=budget, seed=1, engine="numpy")

    assert result.incumbent is not None and result.F[0, 0] == result.incumbent["value"]
    out: dict[str, np.ndarray] = {}
    problem.evaluate(np.atleast_2d(result.X), out)
    np.testing.assert_array_equal(out["F"], result.F)
    if problem_type is Knapsack:
        np.testing.assert_array_equal(out["G"], result.data["G"])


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


@pytest.mark.parametrize("last", [0, 1, 500])
def test_a_stop_request_ends_a_loop_of_ask_and_tell(last: int) -> None:
    """Whether it comes with the first solution, inside a descent or at a local optimum, and also when it is withdrawn."""

    class Once(NoOpLiveVisualization):
        asked = 0

        def should_stop(self) -> bool:
            self.asked += 1
            return self.asked == last + 1

    problem = TourLengthProblem(coordinates=_cities(12))
    ils = ILS({}, NumPyKernel())
    ils.initialize(problem, ("max_evaluations", 2000), seed=1, live_viz=Once())
    while not ils.should_terminate():
        ils.tell(SerialEvalBackend().evaluate(ils.ask(), problem))

    assert ils.result()["evaluations"] == 1 + last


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
    tasks = sorted(vamos.plan_study(spec).plan.tasks, key=lambda task: task.plan_index)
    specs = [task.resolved_run_spec for task in tasks]

    assert [resolved["population"]["initial_size"] for resolved in specs] == [1, 20]
    assert "/pop_size" not in {item["field"] for item in specs[0]["defaults_applied"]}


# The configuration.


def test_the_default_of_each_encoding() -> None:
    assert ILSConfig.default() == ILSConfig() and ILSConfig().neighborhood is ILSConfig().perturbation is None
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
        ({"neighborhood": "two_opt", "perturbation": ("bit_flip", {})}, "changes binary ones"),
        ({"neighborhood": "bit_flip", "perturbation": ("double_bridge", {})}, "moves binary solutions"),
    ],
)
def test_wrong_settings_are_rejected(config: dict[str, Any], message: str) -> None:
    with pytest.raises(ConfigurationError, match=message):
        ILSConfig(**config)


def test_ils_needs_one_objective_and_its_encodings() -> None:
    with pytest.raises(ConfigurationError, match="at most 1 objective"):
        vamos.optimize("kroa100", algorithm="ils", max_evaluations=100)
    with pytest.raises(ConfigurationError, match="permutation or binary variables"):
        vamos.optimize("sphere", algorithm="ils", max_evaluations=100)
    with pytest.raises(ConfigurationError, match="Neighbourhood 'two_opt' moves permutation"):
        vamos.optimize(Knapsack(10), algorithm="ils", algorithm_config=ILSConfig("two_opt"), max_evaluations=100)
    with pytest.raises(ConfigurationError, match="changes permutation ones"):
        vamos.optimize(Knapsack(10), algorithm="ils", algorithm_config=ILSConfig(perturbation=("double_bridge", {})), max_evaluations=100)
