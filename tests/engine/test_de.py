"""DE for one objective: its trial vectors, its selection, its budgets and its results."""

from __future__ import annotations

import itertools
from typing import Any

import numpy as np
import pytest

import vamos
from vamos.algorithms import DEConfig, GDE3Config
from vamos.engine.algorithm.components.single_objective import best_row, better
from vamos.engine.algorithm.de import DE
from vamos.engine.algorithm.de.variation import DEVariation, trial_vectors
from vamos.exceptions import ConfigurationError
from vamos.foundation.eval.backends import SerialEvalBackend
from vamos.foundation.kernel.numpy_backend import NumPyKernel

STRATEGIES = ("rand/1/bin", "best/1/bin", "current-to-best/1/bin")


def _sphere(**kwargs: Any) -> Any:
    return vamos.make_problem(
        lambda X: np.sum((X - 0.3) ** 2, axis=1),
        **{"n_var": 4, "n_obj": 1, "xl": -1.0, "xu": 1.0, "vectorized": True, "encoding": "real", "name": "sphere", **kwargs},
    )


def _run(problem: Any, budget: int = 400, seed: int = 1, **config: Any) -> dict[str, Any]:
    algorithm = DE({"pop_size": 20, "result_mode": "population", **config}, NumPyKernel())
    return algorithm.run(problem, ("max_evaluations", budget), seed=seed)


# The trial vectors.


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_each_strategy_is_its_equation(strategy: str) -> None:
    X = np.random.default_rng(3).uniform(size=(6, 3))
    best, f = 2, 0.7
    trial = trial_vectors(X, best, strategy, 1.0, f, np.random.default_rng(4))

    for i in range(6):
        others = [k for k in range(6) if k != i]
        if strategy == "rand/1/bin":
            candidates = [X[r0] + f * (X[r1] - X[r2]) for r0, r1, r2 in itertools.permutations(others, 3)]
        elif strategy == "best/1/bin":
            candidates = [X[best] + f * (X[r1] - X[r2]) for r1, r2 in itertools.permutations(others, 2)]
        else:
            candidates = [X[i] + f * (X[best] - X[i]) + f * (X[r1] - X[r2]) for r1, r2 in itertools.permutations(others, 2)]
        assert min(float(np.max(np.abs(trial[i] - candidate))) for candidate in candidates) < 1e-12


def test_the_crossover_rate_sets_how_many_components_change() -> None:
    X = np.random.default_rng(3).uniform(size=(400, 10))
    changed = {cr: (trial_vectors(X, 0, "rand/1/bin", cr, 0.5, np.random.default_rng(5)) != X).sum(axis=1) for cr in (0.0, 0.3, 1.0)}

    # CR = 0 changes only j_rand and CR = 1 everything; in between, j_rand and each other component with probability CR.
    assert set(changed[0.0]) == {1} and set(changed[1.0]) == {10}
    assert changed[0.3].mean() == pytest.approx(1 + 9 * 0.3, abs=0.2)


def test_a_component_outside_the_bounds_goes_halfway_to_the_target(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("vamos.engine.algorithm.de.variation.trial_vectors", lambda *_args: np.array([[-3.0, 0.5, 9.0], [0.25, 1.5, -0.5]]))
    X = np.array([[0.2, 0.2, 0.2], [0.8, 0.8, 0.8]])
    bounds = np.zeros(3), np.ones(3)
    config = DEConfig.default().to_dict()

    halfway = DEVariation(config, *bounds).trials(X, 0, np.random.default_rng(0))
    np.testing.assert_allclose(halfway, [[0.1, 0.5, 0.6], [0.25, 0.9, 0.4]], rtol=0, atol=1e-15)
    clipped = DEVariation({**config, "repair": "clip"}, *bounds).trials(X, 0, np.random.default_rng(0))
    np.testing.assert_array_equal(clipped, [[0.0, 0.5, 1.0], [0.25, 1.0, 0.0]])


# The selection.


def test_better_is_the_feasibility_rule() -> None:
    violation, objective = np.array([0.0, 0.0, 0.0, 1.0, 1.0, 2.0]), np.array([1.0, 2.0, 1.0, 0.0, 9.0, 0.0])
    other_violation, other_objective = np.array([0.0, 1.0, 0.0, 0.0, 1.0, 1.0]), np.array([2.0, 0.0, 1.0, 9.0, 9.5, 9.0])

    assert better(violation, objective, other_violation, other_objective).tolist() == [True, True, False, False, True, False]
    assert best_row(np.array([[1.0], [3.0], [2.0], [2.0]]), np.array([1.0, 0.0, 0.0, 0.0])) == 2


def test_a_trial_replaces_its_own_target_only_when_it_is_better() -> None:
    algorithm = DE({"pop_size": 5}, NumPyKernel())
    algorithm.initialize(_sphere(), ("max_evaluations", 100), seed=1)
    state = algorithm.state
    assert state is not None
    X, F = state.X, state.F.copy()
    trials = algorithm.ask()
    told = F + np.array([[-1.0], [0.0], [1.0], [-0.5], [np.nan]])
    algorithm.tell(told)

    np.testing.assert_array_equal(state.X, np.where([[True], [False], [False], [True], [False]], trials, X))
    np.testing.assert_array_equal(state.F, np.where([[True], [False], [False], [True], [False]], told, F))


@pytest.mark.parametrize("budget", [20, 400, 407])
def test_de_rand_1_bin_is_gde3_with_one_objective(budget: int) -> None:
    # Both draw the same numbers, and without ties GDE3 replaces the same targets: an independent check of the loop.
    problem = _sphere()
    config = GDE3Config.builder().pop_size(20).cr(0.6).f(0.8).repair("clip").result_mode("population").build()
    other = vamos.optimize(problem, algorithm="gde3", algorithm_config=config, max_evaluations=budget, seed=5, engine="numpy")
    result = _run(problem, budget, seed=5, cr=0.6, f=0.8, repair="clip")

    np.testing.assert_array_equal(result["X"], other.X)
    np.testing.assert_array_equal(result["F"], other.F)


def test_constraints_put_feasibility_first() -> None:
    # The unconstrained optimum, 0.3 in every variable, violates x0 >= 0.6.
    problem = _sphere(constraints=lambda X: 0.6 - X[:, :1], n_constraints=1)
    result = vamos.optimize(problem, algorithm="de", max_evaluations=6000, pop_size=20, seed=2)

    assert result.incumbent is not None and result.incumbent["feasible"]
    assert result.incumbent["value"] == pytest.approx(0.09, abs=1e-6)
    np.testing.assert_allclose(result.incumbent["X"], [0.6, 0.3, 0.3, 0.3], atol=1e-3)


# Runs.


@pytest.mark.parametrize("budget", [20, 21, 39, 40, 133])
def test_a_run_spends_its_exact_budget(budget: int) -> None:
    result = _run(_sphere(), budget)

    assert result["evaluations"] == budget and result["generation"] == -(-(budget - 20) // 20)


def test_n_gen_counts_generations_of_pop_size_evaluations() -> None:
    algorithm = DE({"pop_size": 20}, NumPyKernel())

    assert algorithm.run(_sphere(), ("n_gen", 7), seed=1)["evaluations"] == 140


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_ask_and_tell_repeat_the_run(strategy: str) -> None:
    problem = _sphere(constraints=lambda X: 0.6 - X[:, :1], n_constraints=1)
    expected = _run(problem, 333, strategy=strategy)

    algorithm = DE({"pop_size": 20, "result_mode": "population", "strategy": strategy}, NumPyKernel())
    algorithm.initialize(problem, ("max_evaluations", 333), seed=1)
    while not algorithm.should_terminate():
        algorithm.tell(SerialEvalBackend().evaluate(algorithm.ask(), problem))
    result = algorithm.result()

    for key in ("X", "F", "G"):
        np.testing.assert_array_equal(result[key], expected[key])
    assert result["evaluations"] == 333


def test_the_loop_rejects_steps_out_of_order() -> None:
    algorithm = DE({"pop_size": 20}, NumPyKernel())
    with pytest.raises(RuntimeError, match="initialize"):
        algorithm.ask()
    algorithm.initialize(_sphere(), ("max_evaluations", 100), seed=1)
    with pytest.raises(RuntimeError, match="ask"):
        algorithm.tell(np.zeros((20, 1)))
    algorithm.ask()
    with pytest.raises(RuntimeError, match="not yet consumed"):
        algorithm.ask()


def test_the_result_is_the_best_vector_or_the_population() -> None:
    population = _run(_sphere())
    best = _run(_sphere(), result_mode="non_dominated")

    assert population["F"].shape == (20, 1) and best["F"].shape == (1, 1)
    assert best["F"][0, 0] == population["F"].min()
    np.testing.assert_array_equal(best["population"]["F"], population["F"])


def test_optimize_returns_the_best_vector_and_keeps_the_population() -> None:
    runs = [
        vamos.optimize(_sphere(), algorithm="de", max_evaluations=100, seed=1, **changes)
        for changes in ({"pop_size": 20}, {"algorithm_config": DEConfig.default(20)})
    ]
    for run in runs:
        population = run.data["population"]["F"]
        assert run.F.shape == (1, 1) and population.shape == (20, 1)
        assert run.F[0, 0] == population.min() == run.incumbent["value"]


def test_the_strategies_give_different_runs_that_all_converge() -> None:
    finals = [_run(_sphere(), 4000, strategy=strategy)["F"].min() for strategy in STRATEGIES]

    assert len(set(finals)) == 3 and max(finals) < 1e-10


# The configuration.


def test_the_default_configuration_is_the_one_of_jade_for_30_variables() -> None:
    config = DEConfig.default()

    assert (config.pop_size, config.cr, config.f, config.strategy, config.repair) == (100, 0.9, 0.5, "rand/1/bin", "auto")
    assert DEConfig.builder().pop_size(30).strategy("best/1/bin").cr(1).build().cr == 1.0


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("pop_size", 3, "at least 4"),
        ("cr", 1.5, r"in \[0, 1\]"),
        ("cr", True, "must be a number"),
        ("f", 0.0, "positive"),
        ("f", float("nan"), "positive"),
        ("strategy", "rand/2/bin", "must be one of"),
        ("strategy", "best/1/bim", "best/1/bin"),
    ],
)
def test_wrong_settings_are_rejected(field: str, value: object, message: str) -> None:
    with pytest.raises(ConfigurationError, match=message):
        DEConfig(**{"pop_size": 20, field: value})


def test_de_needs_one_objective_and_real_variables() -> None:
    with pytest.raises(ConfigurationError, match="at most 1 objective"):
        vamos.optimize("zdt1", algorithm="de", max_evaluations=100, pop_size=10)
    with pytest.raises(ConfigurationError, match="real variables"):
        vamos.optimize("tsp_kroa100", algorithm="de", max_evaluations=100, pop_size=10)
