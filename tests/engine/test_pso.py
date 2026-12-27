"""PSO: its constriction, its neighbourhoods, the moves of the swarm, the bounds and its runs."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest

import vamos
from vamos.algorithms import PSOConfig
from vamos.engine.algorithm.pso import PSO
from vamos.engine.algorithm.pso.pso import best_neighbors, constriction
from vamos.exceptions import ConfigurationError
from vamos.foundation.eval.backends import SerialEvalBackend
from vamos.foundation.kernel.numpy_backend import NumPyKernel


def _sphere(center: float = 0.3, **kwargs: Any) -> Any:
    return vamos.make_problem(
        lambda X: np.sum((X - center) ** 2, axis=1),
        **{"n_var": 4, "n_obj": 1, "xl": -1.0, "xu": 1.0, "vectorized": True, "encoding": "real", "name": "sphere", **kwargs},
    )


def _run(problem: Any, budget: int = 1000, seed: int = 1, **config: Any) -> dict[str, Any]:
    return PSO({"pop_size": 10, **config}, NumPyKernel()).run(problem, ("max_evaluations", budget), seed=seed)


def _start(points: Any) -> dict[str, Any]:
    return {"type": "custom", "fn": lambda: np.array(points, dtype=float)}


# The swarm.


def test_the_constriction_factor_is_that_of_the_paper() -> None:
    assert constriction(2.05, 2.05) == pytest.approx(0.72984, abs=5e-6)
    # Equation 4, with the sign that the paper gives it.
    for c1, c2 in ((2.8, 1.3), (0.0, 4.5), (3.0, 3.0)):
        phi = c1 + c2
        assert constriction(c1, c2) == pytest.approx(2 / abs(2 - phi - math.sqrt(phi**2 - 4 * phi)))


def test_a_particle_follows_the_best_of_its_neighbourhood() -> None:
    f, feasible = np.array([5.0, 3.0, 4.0, 4.0, 9.0, 1.0]), np.zeros(6)
    assert best_neighbors(f, feasible, "ring").tolist() == [5, 1, 1, 3, 5, 5]
    assert best_neighbors(f, feasible, "global").tolist() == [5] * 6

    # Less violation goes first, and a particle prefers itself to a tie.
    violation = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 2.0])
    assert best_neighbors(f, violation, "ring").tolist() == [1, 1, 1, 3, 3, 0]
    assert best_neighbors(f, violation, "global").tolist() == [1] * 6
    assert best_neighbors(np.ones(4), np.zeros(4), "ring").tolist() == [0, 1, 2, 3]
    assert best_neighbors(np.array([2.0, 1.0]), np.zeros(2), "ring").tolist() == [1, 1]


def _reference(objective: Any, X: Any, budget: int, seed: int, topology: str, c1: float, c2: float, limit: float) -> Any:
    """The standard, one variable at a time, in the box [-1, 1], with the random numbers of the algorithm."""
    rng = np.random.default_rng(seed)
    n, d = X.shape
    x, best = X.tolist(), X.tolist()
    v = (rng.uniform(-0.5, 0.5, size=(n, d)) * 2.0).tolist()
    value = [objective(row) for row in x]
    evaluations, seen, outside = n, [], 0
    chi = 2 / (c1 + c2 - 2 + math.sqrt((c1 + c2) ** 2 - 4 * (c1 + c2)))
    while evaluations < budget:
        r = rng.random((2, n, d))
        around = [[(i - 1) % n, i, (i + 1) % n] if topology == "ring" else range(n) for i in range(n)]
        leader = [best[min(neighbors, key=lambda j: (value[j], j != i))] for i, neighbors in enumerate(around)]
        old = [list(row) for row in best]
        for i in range(n):
            for k in range(d):
                pull = c1 * r[0, i, k] * (old[i][k] - x[i][k]) + c2 * r[1, i, k] * (leader[i][k] - x[i][k])
                v[i][k] = max(-2 * limit, min(2 * limit, chi * (v[i][k] + pull)))
                x[i][k] += v[i][k]
        for i in range(n):
            if any(abs(component) > 1 for component in x[i]):
                outside += 1
            elif evaluations < budget:
                evaluations += 1
                seen.append(list(x[i]))
                found = objective(x[i])
                if found < value[i]:
                    value[i], best[i] = found, list(x[i])
    return np.array(best), np.array(value), np.array(seen), outside


@pytest.mark.parametrize(("topology", "c1", "c2", "limit"), [("ring", 2.05, 2.05, 0.5), ("global", 2.8, 1.3, 0.1), ("ring", 1.5, 2.7, 9.0)])
def test_the_swarm_moves_as_the_equations_say(topology: str, c1: float, c2: float, limit: float) -> None:
    X = np.random.default_rng(7).uniform(-1, 1, size=(10, 4))
    seen = []

    def objective(rows: Any) -> Any:
        seen.append(rows.copy())
        return np.sum((rows - 0.9) ** 2, axis=1)

    problem = vamos.make_problem(objective, n_var=4, n_obj=1, xl=-1.0, xu=1.0, vectorized=True, encoding="real")
    settings = {"topology": topology, "c1": c1, "c2": c2, "vmax_fraction": limit}
    result = _run(problem, 505, seed=3, initializer=_start(X), **settings)
    best, value, evaluated, outside = _reference(lambda x: sum((c - 0.9) ** 2 for c in x), X, 505, 3, topology, c1, c2, limit)

    assert outside >= 30
    np.testing.assert_allclose(np.concatenate(seen[1:]), evaluated, rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(result["population"]["X"], best, rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(result["population"]["F"][:, 0], value, rtol=1e-6)


def test_the_first_velocities_cover_half_the_range_each_way() -> None:
    algorithm = PSO({"pop_size": 4000}, NumPyKernel())
    algorithm.initialize(_sphere(xl=[-1.0, 0.0, 5.0, 2.0], xu=[1.0, 10.0, 5.5, 2.0]), ("max_evaluations", 5000), seed=1)
    velocity = algorithm.state.velocity / np.array([2.0, 10.0, 0.5, 1.0])
    np.testing.assert_allclose(velocity.min(axis=0), [-0.5, -0.5, -0.5, 0.0], atol=1e-3)
    np.testing.assert_allclose(velocity.max(axis=0), [0.5, 0.5, 0.5, 0.0], atol=1e-3)
    np.testing.assert_allclose(velocity.mean(axis=0), 0.0, atol=0.02)


# The bounds.


@pytest.mark.parametrize("center", [1.5, -1.5])
def test_only_the_particles_inside_the_bounds_are_evaluated(center: float) -> None:
    problem, algorithm = _sphere(center), PSO({"pop_size": 10}, NumPyKernel())
    algorithm.initialize(problem, ("max_evaluations", 600), seed=1)
    batches = []
    while not algorithm.should_terminate():
        X = algorithm.ask()
        assert ((X >= -1) & (X <= 1)).all()
        batches.append(len(X))
        algorithm.tell(SerialEvalBackend().evaluate(X, problem))
    # Some moves leave particles outside; the last batch is cut to the budget.
    assert min(batches[:-1]) < 10 and max(batches) <= 10 and sum(batches) == 590
    assert algorithm.result()["generation"] == len(batches)
    # They keep their position and their velocity out there.
    assert not ((algorithm.state.position >= -1) & (algorithm.state.position <= 1)).all()


@pytest.mark.parametrize("n", [2, 30])
def test_an_optimum_on_the_bounds_is_reached(n: int) -> None:
    result = _run(_sphere(3.0, n_var=n), 30_000, pop_size=50)
    np.testing.assert_allclose(result["X"], 1.0, atol=0.02 if n == 30 else 1e-6)


def test_a_swarm_that_starts_in_a_corner_comes_back() -> None:
    # Half of the moves of each variable go out, so 40 of them almost never stay in, until the swarm converges.
    problem = _sphere(3.0, n_var=40)
    algorithm = PSO({"pop_size": 10, "initializer": _start(np.ones((10, 40)))}, NumPyKernel())
    algorithm.initialize(problem, ("max_evaluations", 60), seed=1)
    while not algorithm.should_terminate():
        X = algorithm.ask()
        assert len(X) > 0
        algorithm.tell(SerialEvalBackend().evaluate(X, problem))
    assert (algorithm.result()["X"] == 1.0).all()


@pytest.mark.parametrize("n", [30, 100])
@pytest.mark.parametrize("topology", ["ring", "global"])
def test_a_known_solution_on_the_bounds_of_many_variables_does_not_stop_the_search(
    monkeypatch: pytest.MonkeyPatch, topology: str, n: int
) -> None:
    start = np.random.default_rng(0).random((10, n))
    start[0] = 0.0
    start[0, 0] = 0.5  # The start is not the optimum, which has every variable at zero.
    problem = vamos.make_problem(lambda X: X.sum(axis=1), n_var=n, n_obj=1, xl=0.0, xu=1.0, vectorized=True, encoding="real")
    moves, move = [0], PSO._move

    def counted(self: PSO, st: Any) -> None:
        moves[0] += 1
        assert moves[0] < 20000, f"{st.n_eval} evaluations after {moves[0]} moves"
        move(self, st)

    monkeypatch.setattr(PSO, "_move", counted)
    result = _run(problem, 2000, topology=topology, initializer=_start(start))

    assert result["evaluations"] == 2000
    assert result["F"][0, 0] <= 0.5 and ((result["X"] >= 0.0) & (result["X"] <= 1.0)).all()


def test_many_variables_do_not_stop_the_search() -> None:
    result = _run(_sphere(n_var=1000), 1000)
    assert result["evaluations"] == 1000 and result["F"][0, 0] < 1000 * (1 / 3 + 0.09)


# Runs.


def test_it_finds_the_optimum() -> None:
    result = vamos.optimize("ackley", algorithm="pso", n_var=10, max_evaluations=60_000, seed=1)
    assert result.X.shape == (1, 10) and result.optimum_gap < 1e-9


def test_the_global_topology_converges_faster() -> None:
    ring, everyone = (np.median([_run(_sphere(), 1500, seed=s, topology=t)["F"][0, 0] for s in range(9)]) for t in ("ring", "global"))
    assert everyone < 0.1 * ring


def test_the_result_is_the_best_position_and_the_population_that_of_every_particle() -> None:
    result = _run(_sphere(), 300)
    population = result["population"]
    row = int(population["F"][:, 0].argmin())
    assert population["X"].shape == (10, 4)
    np.testing.assert_array_equal(result["X"], population["X"][[row]])
    np.testing.assert_array_equal(result["F"], population["F"][[row]])
    np.testing.assert_allclose(population["F"][:, 0], np.sum((population["X"] - 0.3) ** 2, axis=1))

    whole = _run(_sphere(), 300, result_mode="population")
    np.testing.assert_array_equal(whole["X"], population["X"])


def test_constraints_put_feasibility_first() -> None:
    problem = _sphere(constraints=lambda X: 0.6 - X[:, :1], n_constraints=1)
    result = vamos.optimize(problem, algorithm="pso", max_evaluations=10_000, seed=2)

    assert result.incumbent is not None and result.incumbent["feasible"]
    assert result.F[0, 0] == result.incumbent["value"] == pytest.approx(0.09, abs=1e-6)
    np.testing.assert_allclose(result.X, [[0.6, 0.3, 0.3, 0.3]], atol=1e-3)
    population = result.data["population"]
    np.testing.assert_array_equal(population["G"], 0.6 - population["X"][:, :1])
    assert _run(problem, 3000, constraint_mode="none")["F"][0, 0] < 1e-9


@pytest.mark.parametrize("budget", [10, 11, 20, 333])
def test_a_run_spends_its_exact_budget(budget: int) -> None:
    assert _run(_sphere(), budget)["evaluations"] == budget


def test_the_budget_must_cover_the_swarm() -> None:
    with pytest.raises(ValueError, match="max_evaluations >= pop_size"):
        _run(_sphere(), 9)


def test_ask_and_tell_repeat_the_run() -> None:
    problem = _sphere(constraints=lambda X: 0.6 - X[:, :1], n_constraints=1)
    expected = _run(problem, 777)

    algorithm = PSO({"pop_size": 10}, NumPyKernel())
    algorithm.initialize(problem, ("max_evaluations", 777), seed=1)
    while not algorithm.should_terminate():
        algorithm.tell(SerialEvalBackend().evaluate(algorithm.ask(), problem))
    result = algorithm.result()

    for key in ("X", "F", "G"):
        np.testing.assert_array_equal(result[key], expected[key])
        np.testing.assert_array_equal(result["population"][key], expected["population"][key])


def test_the_rows_of_an_earlier_generation_do_not_change() -> None:
    problem, algorithm = _sphere(), PSO({"pop_size": 10}, NumPyKernel())
    algorithm.initialize(problem, ("max_evaluations", 200), seed=1)
    kept = algorithm.state.X, algorithm.state.F
    before = [rows.copy() for rows in kept]
    while not algorithm.should_terminate():
        algorithm.tell(SerialEvalBackend().evaluate(algorithm.ask(), problem))
    assert all((rows == old).all() for rows, old in zip(kept, before, strict=True))


def test_the_ranges_of_the_variables_do_not_change_the_search() -> None:
    scale, shift = np.array([1.0, 1e3, 1e-3, 8.0]), np.array([0.0, 5.0, -2.0, 1.0])
    problem = vamos.make_problem(
        lambda X: np.sum(((X - shift) / scale - 0.3) ** 2, axis=1),
        **{"n_var": 4, "n_obj": 1, "xl": shift - scale, "xu": shift + scale, "vectorized": True, "encoding": "real"},
    )
    np.testing.assert_allclose((_run(problem, 300)["X"] - shift) / scale, _run(_sphere(), 300)["X"], rtol=1e-6)


# The configuration.


def test_the_default_configuration_is_the_standard() -> None:
    config = PSOConfig.default()
    assert (config.pop_size, config.topology, config.c1, config.c2, config.vmax_fraction) == (50, "ring", 2.05, 2.05, 0.5)
    assert PSOConfig.default(pop_size=20).pop_size == 20


def test_the_swarm_has_fifty_particles_unless_told() -> None:
    sizes = [
        vamos.optimize(_sphere(n_var=n), algorithm="pso", max_evaluations=100, seed=1, **options).data["population"]["F"].shape[0]
        for n, options in ((4, {}), (30, {}), (30, {"pop_size": 30}))
    ]
    assert sizes == [50, 50, 30]
    plan = vamos.plan_study(vamos.StudySpec(problems=["sphere"], algorithms=["pso"], seeds=[1], max_evaluations=1000)).plan
    assert plan.tasks[0].resolved_run_spec["algorithm"]["config"]["pop_size"] == 50


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("pop_size", 1, "at least 2"),
        ("topology", "rings", "must be one of ring, global.*ring"),
        ("c1", 1.95, "more than 4"),
        ("c2", -0.1, "finite and >= 0"),
        ("c2", float("inf"), "finite and >= 0"),
        ("vmax_fraction", 0.0, "finite and > 0"),
    ],
)
def test_wrong_settings_are_rejected(field: str, value: object, message: str) -> None:
    with pytest.raises(ConfigurationError, match=message):
        PSOConfig(**{"pop_size": 20, field: value})


def test_it_needs_one_objective_real_variables_and_no_n_gen() -> None:
    with pytest.raises(ConfigurationError, match="at most 1 objective"):
        vamos.optimize("zdt1", algorithm="pso", max_evaluations=100)
    with pytest.raises(ConfigurationError, match="real variables"):
        vamos.optimize("tsp_kroa100", algorithm="pso", max_evaluations=100)
    with pytest.raises(ConfigurationError, match="generations of PSO take different numbers of evaluations"):
        _ = PSO({"pop_size": 20}, NumPyKernel()).run(_sphere(), ("n_gen", 7), seed=1)
