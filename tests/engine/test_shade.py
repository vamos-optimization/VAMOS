"""SHADE and L-SHADE: their memory, their trial vectors, their archive, the shrinking population and their results."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest

import vamos
from vamos.algorithms import LSHADEConfig, SHADEConfig
from vamos.engine.algorithm.shade import LSHADE, SHADE, SuccessHistory, current_to_pbest_1_bin
from vamos.exceptions import ConfigurationError
from vamos.foundation.eval.backends import SerialEvalBackend
from vamos.foundation.kernel.numpy_backend import NumPyKernel

BOTH = pytest.mark.parametrize("algorithm", [SHADE, LSHADE], ids=["shade", "lshade"])


def _sphere(**kwargs: Any) -> Any:
    return vamos.make_problem(
        lambda X: np.sum((X - 0.3) ** 2, axis=1),
        **{"n_var": 4, "n_obj": 1, "xl": -1.0, "xu": 1.0, "vectorized": True, "encoding": "real", "name": "sphere", **kwargs},
    )


def _run(algorithm: type[SHADE], problem: Any, budget: int = 400, seed: int = 1, **config: Any) -> dict[str, Any]:
    built = algorithm({"pop_size": 20, "result_mode": "population", **config}, NumPyKernel())
    return built.run(problem, ("max_evaluations", budget), seed=seed)


def _started(algorithm: type[SHADE], budget: int = 1000, **config: Any) -> Any:
    built = algorithm({"pop_size": 8, **config}, NumPyKernel())
    built.initialize(_sphere(), ("max_evaluations", budget), seed=1)
    return built


# The memory of successful parameters.


def test_the_memory_of_shade_takes_weighted_means() -> None:
    history = SuccessHistory(3, terminal=False)
    cr, f, gain = np.array([0.2, 0.8, 0.5]), np.array([0.4, 0.6, 1.0]), np.array([1.0, 3.0, 4.0])
    history.learn(cr, f, gain)

    w = gain / gain.sum()
    assert history.cr.tolist() == [pytest.approx(float(np.sum(w * cr))), 0.5, 0.5]
    assert history.f.tolist() == [pytest.approx(float(np.sum(w * f**2) / np.sum(w * f))), 0.5, 0.5]


def test_the_memory_of_l_shade_takes_lehmer_means_and_keeps_the_terminal_value() -> None:
    history = SuccessHistory(2, terminal=True)
    cr, f, gain = np.array([0.2, 0.8]), np.array([0.4, 0.6]), np.array([1.0, 3.0])
    history.learn(cr, f, gain)
    assert history.cr[0] == pytest.approx((0.25 * 0.2**2 + 0.75 * 0.8**2) / (0.25 * 0.2 + 0.75 * 0.8))

    # Every successful CR of 0 writes the terminal value, which stays when the slot is written again; F goes on learning.
    history.learn(np.zeros(2), f, gain)
    assert math.isnan(history.cr[1])
    history.learn(cr, f, gain)
    history.learn(cr, np.array([0.9, 0.9]), gain)
    assert math.isnan(history.cr[1]) and history.f[1] == pytest.approx(0.9)

    drawn, _ = history.draw(400, np.random.default_rng(1))
    assert 100 < np.count_nonzero(drawn == 0.0) < 300


def test_the_slots_are_written_in_turn_and_only_with_successes() -> None:
    history = SuccessHistory(2, terminal=False)
    one = np.ones(1)
    for value in (0.1, 0.2, 0.3):
        history.learn(value * one, value * one, one)
        history.learn(np.zeros(0), np.zeros(0), np.zeros(0))

    np.testing.assert_allclose(history.cr, [0.3, 0.2])
    np.testing.assert_allclose(history.f, [0.3, 0.2])


def test_huge_and_infinite_improvements_give_finite_means() -> None:
    history = SuccessHistory(2, terminal=True)
    history.learn(np.array([0.2, 0.6]), np.array([0.2, 0.6]), np.array([1.5e308, 1.5e308]))
    assert history.f[0] == pytest.approx((0.2**2 + 0.6**2) / 0.8)
    # An infinite objective that becomes finite outweighs the finite improvements.
    history.learn(np.array([0.2, 0.6]), np.array([0.2, 0.6]), np.array([1.0, math.inf]))
    assert history.f[1] == pytest.approx(0.6) and history.cr[1] == pytest.approx(0.6)


def test_the_parameters_are_drawn_around_the_memory() -> None:
    history = SuccessHistory(4, terminal=False)
    history.cr[:], history.f[:] = 0.9, 0.3
    cr, f = history.draw(20000, np.random.default_rng(2))

    assert cr.min() >= 0.0 and cr.max() == 1.0 and np.median(cr) == pytest.approx(0.9, abs=0.01)
    # P(CR >= 1) of a normal with mean 0.9 and deviation 0.1; F is a Cauchy without its part below 0.
    assert np.mean(cr == 1.0) == pytest.approx(0.1587, abs=0.01)
    below = 0.5 - math.atan(3.0) / math.pi
    assert f.min() > 0.0 and f.max() == 1.0
    assert np.mean(f < 0.3) == pytest.approx((0.5 - below) / (1.0 - below), abs=0.01)
    assert np.mean(f == 1.0) == pytest.approx((0.5 - math.atan(7.0) / math.pi) / (1.0 - below), abs=0.01)


# The trial vectors.


@pytest.mark.parametrize("stored", [0, 3])
def test_the_strategy_is_its_equation(stored: int) -> None:
    rng = np.random.default_rng(3)
    X, archive, f = rng.uniform(size=(6, 3)), rng.uniform(size=(stored, 3)), rng.uniform(0.2, 1.0, size=6)
    ranking, pool = np.array([4, 0, 5, 1, 2, 3]), np.concatenate([X, archive])
    # Every vector that the paper allows: the two best ones as x_pbest, and i, r1 and r2 different from each other.
    allowed = [
        {
            tuple(np.round(X[i] + f[i] * (X[pbest] - X[i]) + f[i] * (X[r1] - pool[r2]), 10))
            for pbest in ranking[:2]
            for r1 in range(6)
            for r2 in range(len(pool))
            if len({i, r1, r2}) == 3
        }
        for i in range(6)
    ]
    seen: list[set[Any]] = [set() for _ in range(6)]
    for _ in range(1500):
        trial = current_to_pbest_1_bin(X, archive, ranking, np.full(6, 2), np.ones(6), f, rng)
        for i in range(6):
            seen[i].add(tuple(np.round(trial[i], 10)))

    assert seen == allowed


def test_each_vector_has_its_own_crossover_rate() -> None:
    X = np.random.default_rng(3).uniform(size=(900, 10))
    cr = np.repeat([0.0, 0.3, 1.0], 300)
    trial = current_to_pbest_1_bin(X, X[:0], np.arange(900), np.full(900, 50), cr, np.full(900, 0.5), np.random.default_rng(5))
    changed = (trial != X).sum(axis=1).reshape(3, 300)

    assert set(changed[0]) == {1} and set(changed[2]) == {10}
    assert changed[1].mean() == pytest.approx(1 + 9 * 0.3, abs=0.25)


def test_the_p_best_vectors_are_a_random_fraction_in_shade_and_a_fixed_one_in_l_shade() -> None:
    shade = SHADE({"pop_size": 100}, NumPyKernel())
    shade.initialize(_sphere(), ("max_evaluations", 1000), seed=1)
    counts = np.concatenate([shade._pbest_counts(shade.state) for _ in range(50)])
    assert (counts.min(), counts.max()) == (2, 20)

    # round(0.11 * N), and at least two.
    for size, expected in ((540, 59), (100, 11), (22, 2), (8, 2)):
        lshade = LSHADE({"pop_size": size}, NumPyKernel())
        lshade.initialize(_sphere(), ("max_evaluations", 1000), seed=1)
        assert set(lshade._pbest_counts(lshade.state).tolist()) == {expected}


# The selection and the archive.


@BOTH
def test_a_trial_replaces_a_target_that_is_not_better_and_only_worse_targets_are_archived(algorithm: type[SHADE]) -> None:
    built = _started(algorithm, budget=10**6)
    state = built.state
    X, F = state.X, state.F.copy()
    trials = built.ask()
    change = np.array([[-1.0], [0.0], [1.0], [-0.5], [np.nan], [2.0], [0.0], [3.0]])
    built.tell(F + change)

    replaced = np.array([True, True, False, True, False, False, True, False])
    np.testing.assert_array_equal(state.X, np.where(replaced[:, None], trials, X))
    np.testing.assert_array_equal(state.F, np.where(replaced[:, None], F + change, F))
    np.testing.assert_array_equal(state.archive, X[[0, 3]])
    weight = np.array([1.0, 0.5])
    assert state.history.f[0] == pytest.approx(weight @ state.f[[0, 3]] ** 2 / (weight @ state.f[[0, 3]]))


@BOTH
def test_the_archive_can_store_the_trial_vectors_as_the_program_of_the_authors(algorithm: type[SHADE]) -> None:
    built = _started(algorithm, budget=10**6, archive_stores="trial")
    trials = built.ask()
    built.tell(built.state.F - np.array([[1.0], [0.0], [-1.0], [0.5], [0.0], [0.0], [0.0], [2.0]]))

    np.testing.assert_array_equal(built.state.archive, trials[[0, 3, 7]])


@pytest.mark.parametrize(("rate", "size"), [(0.0, 0), (0.5, 4), (1.0, 8), (2.6, 21)])
def test_the_archive_holds_past_vectors_up_to_its_size(rate: float, size: int) -> None:
    built = _started(SHADE, archive_rate=rate)
    state = built.state
    past = [state.X]
    while not built.should_terminate():
        built.tell(SerialEvalBackend().evaluate(built.ask(), _sphere()))
        past.append(state.X)
        assert state.archive.shape[0] <= size
    assert state.archive.shape == (size, 4)
    everything = {row.tobytes() for rows in past for row in rows}
    assert {row.tobytes() for row in state.archive} <= everything


# The size of L-SHADE's population.


def test_the_population_of_l_shade_shrinks_linearly_to_its_minimum() -> None:
    budget = 3000
    built = _started(LSHADE, budget, pop_size=60)
    state = built.state
    best = [float(state.F.min())]
    while not built.should_terminate():
        built.tell(SerialEvalBackend().evaluate(built.ask(), _sphere()))
        expected = max(math.floor(60 - 56 * state.n_eval / budget + 0.5), 4)
        assert state.X.shape == (expected, 4) and state.F.shape == (expected, 1) and state.pop_size == expected
        assert state.archive.shape[0] <= state.archive_size == math.floor(2.6 * expected + 0.5)
        best.append(float(state.F.min()))
    assert state.X.shape[0] == 4 and state.n_eval == budget
    assert best == sorted(best, reverse=True)


def test_the_worst_vectors_leave_and_the_others_keep_their_order() -> None:
    built = _started(LSHADE, budget=1000, pop_size=8, min_pop_size=4)
    state = built.state
    rows = state.X.copy()
    state.F = np.array([[5.0], [1.0], [7.0], [3.0], [0.0], [2.0], [9.0], [4.0]])
    # Violation goes first: the best objective of all belongs to the most infeasible vector.
    state.V = np.array([0.0, 0.0, 0.0, 0.0, 3.0, 0.0, 0.0, 1.0])
    state.n_eval = 750
    built._resize(state)

    np.testing.assert_array_equal(state.F[:, 0], [5.0, 1.0, 7.0, 3.0, 2.0])
    np.testing.assert_array_equal(state.X, rows[[0, 1, 2, 3, 5]])


def test_l_shade_without_reduction_keeps_its_population() -> None:
    result = _run(LSHADE, _sphere(), 1000, min_pop_size=20)
    assert result["F"].shape == (20, 1)


# Runs.


@BOTH
def test_constraints_put_feasibility_first(algorithm: type[SHADE]) -> None:
    # The unconstrained optimum, 0.3 in every variable, violates x0 >= 0.6.
    problem = _sphere(constraints=lambda X: 0.6 - X[:, :1], n_constraints=1)
    result = vamos.optimize(problem, algorithm=algorithm.name, max_evaluations=6000, pop_size=40, seed=2)

    assert result.incumbent is not None and result.incumbent["feasible"]
    assert result.incumbent["value"] == pytest.approx(0.09, abs=1e-6)
    np.testing.assert_allclose(result.incumbent["X"], [0.6, 0.3, 0.3, 0.3], atol=1e-3)


@BOTH
@pytest.mark.parametrize("budget", [20, 21, 39, 40, 133])
def test_a_run_spends_its_exact_budget(algorithm: type[SHADE], budget: int) -> None:
    assert _run(algorithm, _sphere(), budget)["evaluations"] == budget


def test_n_gen_gives_a_budget_only_when_the_generations_are_equal() -> None:
    assert SHADE({"pop_size": 20}, NumPyKernel()).run(_sphere(), ("n_gen", 7), seed=1)["evaluations"] == 140
    with pytest.raises(ConfigurationError, match="generations of L-SHADE take different numbers of evaluations"):
        LSHADE({"pop_size": 20}, NumPyKernel()).run(_sphere(), ("n_gen", 7), seed=1)


@BOTH
def test_ask_and_tell_repeat_the_run(algorithm: type[SHADE]) -> None:
    problem = _sphere(constraints=lambda X: 0.6 - X[:, :1], n_constraints=1)
    expected = _run(algorithm, problem, 333)

    built = algorithm({"pop_size": 20, "result_mode": "population"}, NumPyKernel())
    built.initialize(problem, ("max_evaluations", 333), seed=1)
    while not built.should_terminate():
        built.tell(SerialEvalBackend().evaluate(built.ask(), problem))
    result = built.result()

    for key in ("X", "F", "G"):
        np.testing.assert_array_equal(result[key], expected[key])
    assert result["evaluations"] == 333


@BOTH
def test_the_result_is_the_best_vector_or_the_population(algorithm: type[SHADE]) -> None:
    population = _run(algorithm, _sphere())
    best = _run(algorithm, _sphere(), result_mode="non_dominated")

    assert population["F"].shape == ((20, 1) if algorithm is SHADE else (4, 1)) and best["F"].shape == (1, 1)
    assert best["F"][0, 0] == population["F"].min()
    np.testing.assert_array_equal(best["population"]["F"], population["F"])


@BOTH
def test_both_solve_rosenbrock_within_the_bounds(algorithm: type[SHADE]) -> None:
    result = vamos.optimize("rosenbrock", algorithm=algorithm.name, n_var=5, max_evaluations=20000, pop_size=50, seed=1)

    assert result.F[0, 0] < 1e-8
    np.testing.assert_allclose(result.X, 1.0, atol=1e-3)


# The configurations.


def test_the_default_configurations_are_those_of_the_papers() -> None:
    shade, lshade = SHADEConfig.default(), LSHADEConfig.default(n_var=30)

    assert (shade.pop_size, shade.memory_size, shade.archive_rate, shade.repair) == (100, 100, 1.0, "auto")
    assert (lshade.pop_size, lshade.min_pop_size, lshade.memory_size, lshade.archive_rate, lshade.p) == (540, 4, 6, 2.6, 0.11)
    assert LSHADEConfig.default(pop_size=50, n_var=30).pop_size == 50
    with pytest.raises(ConfigurationError, match="depends on the number of variables"):
        LSHADEConfig.default()


def test_l_shade_sizes_its_population_from_the_problem_unless_told() -> None:
    # A budget of the initial population alone shows its size: 18 vectors for each of the 4 variables.
    alone = vamos.optimize(_sphere(), algorithm="lshade", max_evaluations=72, seed=1)
    given = vamos.optimize(_sphere(), algorithm="lshade", max_evaluations=30, pop_size=30, seed=1)
    assert [run.data["population"]["F"].shape[0] for run in (alone, given)] == [72, 30]

    reports = [
        vamos.plan_study(vamos.StudySpec(problems=["sphere"], algorithms=["lshade"], seeds=[1], max_evaluations=1000, **sizes))
        for sizes in ({}, {"pop_size": 30})
    ]
    assert [report.plan.tasks[0].resolved_run_spec["algorithm"]["config"]["pop_size"] for report in reports] == [540, 30]


@pytest.mark.parametrize("config", [SHADEConfig, LSHADEConfig])
@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("pop_size", 3, "at least 4"),
        ("memory_size", 0, "at least 1"),
        ("memory_size", 2.0, "must be an integer"),
        ("archive_rate", -0.1, "cannot be negative"),
        ("archive_rate", float("inf"), "finite number"),
        ("archive_stores", "trail", "trial"),
    ],
)
def test_wrong_settings_are_rejected(config: Any, field: str, value: object, message: str) -> None:
    with pytest.raises(ConfigurationError, match=message):
        config(**{"pop_size": 20, field: value})


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("min_pop_size", 3, "at least 4"),
        ("min_pop_size", 21, r"cannot exceed its pop_size \(20\)"),
        ("p", 0.0, r"in \(0, 1\]"),
        ("p", 1.1, r"in \(0, 1\]"),
        ("p", True, "finite number"),
    ],
)
def test_wrong_settings_of_l_shade_are_rejected(field: str, value: object, message: str) -> None:
    with pytest.raises(ConfigurationError, match=message):
        LSHADEConfig(**{"pop_size": 20, field: value})


@BOTH
def test_both_need_one_objective_and_real_variables(algorithm: type[SHADE]) -> None:
    with pytest.raises(ConfigurationError, match="at most 1 objective"):
        vamos.optimize("zdt1", algorithm=algorithm.name, max_evaluations=100, pop_size=10)
    with pytest.raises(ConfigurationError, match="real variables"):
        vamos.optimize("tsp_kroa100", algorithm=algorithm.name, max_evaluations=100, pop_size=10)
