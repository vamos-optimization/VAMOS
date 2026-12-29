"""CMA-ES: its parameters, the adaptation of its distribution, the bounds, the restarts and its runs."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest

import vamos
from vamos.algorithms import CMAESConfig
from vamos.engine.algorithm.cmaes import CMAES
from vamos.engine.algorithm.cmaes.bounds import BoundaryPenalty
from vamos.engine.algorithm.cmaes.distribution import SearchDistribution, StrategyParameters
from vamos.engine.algorithm.cmaes.quantiles import median, quartiles
from vamos.engine.algorithm.cmaes.stopping import StoppingCriteria, _stagnates
from vamos.exceptions import ConfigurationError
from vamos.foundation.eval.backends import SerialEvalBackend
from vamos.foundation.kernel.numpy_backend import NumPyKernel


def _sphere(center: float = 0.3, **kwargs: Any) -> Any:
    return vamos.make_problem(
        lambda X: np.sum((X - center) ** 2, axis=1),
        **{"n_var": 4, "n_obj": 1, "xl": -1.0, "xu": 1.0, "vectorized": True, "encoding": "real", "name": "sphere", **kwargs},
    )


def _run(problem: Any, budget: int = 500, seed: int = 1, **config: Any) -> dict[str, Any]:
    return CMAES({"pop_size": 8, **config}, NumPyKernel()).run(problem, ("max_evaluations", budget), seed=seed)


# The parameters of Table 1.


@pytest.mark.parametrize(
    ("n", "size", "expected"),
    [
        # mu_eff, c_c, c_1, c_mu, the sum of the negative weights and the last one, as cma 4.6.0, Hansen's package, gives them.
        (5, 8, (2.6002, 0.4502, 0.04729, 0.04786, -1.988, -0.811)),
        (10, 10, (3.1673, 0.2950, 0.01528, 0.02355, -1.649, -0.550)),
        (100, 17, (5.0962, 0.0389, 0.00019, 0.00068, -1.286, -0.262)),
        (10, 320, (83.1034, 0.4020, 0.00949, 0.71655, -0.038, -0.000)),
    ],
)
def test_the_default_parameters_are_those_of_the_reference_package(n: int, size: int, expected: tuple[float, ...]) -> None:
    p = StrategyParameters.default(n, size)
    negative = p.weights[p.mu :]

    found = (p.mu_eff, p.c_c, p.c_1, p.c_mu, negative.sum(), p.weights[-1])
    for value, reference, digits in zip(found, expected, (4, 4, 5, 5, 3, 3), strict=True):
        assert value == pytest.approx(reference, abs=0.51 * 10**-digits)
    assert p.weights.shape == (size,) and p.mu == size // 2
    assert p.weights[: p.mu].sum() == pytest.approx(1.0) and (np.diff(p.weights) < 0).all() and p.weights[p.mu - 1] > 0 >= negative.max()
    # Equation 55.
    assert p.c_sigma == pytest.approx((p.mu_eff + 2) / (n + p.mu_eff + 5))
    assert p.d_sigma == pytest.approx(1 + 2 * max(0, math.sqrt((p.mu_eff - 1) / (n + 1)) - 1) + p.c_sigma)


# The adaptation.


def _reference(mean: Any, sigma: float, generations: list[Any]) -> tuple[Any, float, Any]:
    """Figure 6 of the tutorial, one step at a time and with its matrices written out, for the sorted steps of each generation."""
    n = mean.size
    p = StrategyParameters.default(n, len(generations[0]))
    chi = math.sqrt(n) * (1 - 1 / (4 * n) + 1 / (21 * n * n))
    path_sigma, path_c, C = np.zeros(n), np.zeros(n), np.eye(n)
    for g, steps in enumerate(generations):
        values, B = np.linalg.eigh(C)
        inverse = B @ np.diag(values**-0.5) @ B.T
        step = sum(w * y for w, y in zip(p.weights[: p.mu], steps, strict=False))
        mean = mean + sigma * step
        path_sigma = (1 - p.c_sigma) * path_sigma + math.sqrt(p.c_sigma * (2 - p.c_sigma) * p.mu_eff) * inverse @ step
        norm = np.linalg.norm(path_sigma)
        h = float(norm / math.sqrt(1 - (1 - p.c_sigma) ** (2 * (g + 1))) < (1.4 + 2 / (n + 1)) * chi)
        path_c = (1 - p.c_c) * path_c + h * math.sqrt(p.c_c * (2 - p.c_c) * p.mu_eff) * step
        update = (1 + p.c_1 * (1 - h) * p.c_c * (2 - p.c_c) - p.c_1 - p.c_mu * sum(p.weights)) * C + p.c_1 * np.outer(path_c, path_c)
        for w, y in zip(p.weights, steps, strict=True):
            update += p.c_mu * (w if w >= 0 else w * n / np.linalg.norm(inverse @ y) ** 2) * np.outer(y, y)
        C = update
        sigma *= math.exp(p.c_sigma / p.d_sigma * (norm / chi - 1))
    return mean, sigma, C


@pytest.mark.parametrize("sigma", [0.3, 1e-4])
def test_the_distribution_adapts_as_the_equations_say(sigma: float) -> None:
    n, size = 4, 9
    scales = np.array([1.0, 3.0, 10.0, 30.0])
    rng, generations, stalls = np.random.default_rng(1), [], 0
    d = SearchDistribution(np.full(n, 0.2), sigma, size)
    for _ in range(40):
        Z, Y = d.sample(size, rng)
        X = d.mean + d.sigma * Y
        order = np.argsort(((X - 0.7) ** 2 * scales).sum(axis=1) + 5 * X[:, 0] * X[:, 1])
        before = d.path_c
        d.adapt(Z[order], Y[order])
        generations.append(Y[order])
        stalls += np.array_equal(d.path_c, (1 - d.parameters.c_c) * before)
    mean, last, C = _reference(np.full(n, 0.2), sigma, generations)

    np.testing.assert_allclose(d.mean, mean, rtol=1e-9)
    assert d.sigma == pytest.approx(last, rel=1e-9)
    np.testing.assert_allclose(d.C, C, rtol=1e-7, atol=1e-12)
    # Both branches of the path of C: it waits while that of the step size is long.
    assert 0 < stalls < 40


def test_the_axes_are_computed_again_only_when_the_matrix_has_changed_enough() -> None:
    n = 200
    d = SearchDistribution(np.zeros(n), 1.0, 19)
    p = d.parameters
    every = math.floor(1 / (10 * n * (p.c_1 + p.c_mu)))
    assert every == 2
    rng, axes = np.random.default_rng(1), []
    for _ in range(4):
        d.adapt(*d.sample(19, rng))
        axes.append(d.B)
    assert (axes[0] == np.eye(n)).all() and axes[1] is axes[2] and axes[2] is not axes[3]
    np.testing.assert_allclose((d.B * d.D**2) @ d.B.T, d.C, atol=1e-12)


def test_the_samples_follow_the_distribution() -> None:
    d = SearchDistribution(np.zeros(2), 1.0, 6)
    d.C = np.array([[4.0, 1.5], [1.5, 1.0]])
    d._decompose()
    Z, Y = d.sample(200_000, np.random.default_rng(1))

    np.testing.assert_allclose(np.cov(Y.T), d.C, atol=0.03)
    np.testing.assert_allclose(np.cov(Z.T), np.eye(2), atol=0.01)


# The bounds.


def _penalize(penalty: BoundaryPenalty, mean: Any, fitness: Any, U: Any = None, sigma: float = 0.1) -> Any:
    d = SearchDistribution(np.asarray(mean, dtype=float), sigma, 8)
    U = np.tile(d.mean, (8, 1)) if U is None else np.asarray(U)
    return penalty(U, np.asarray(fitness, dtype=float), d)


def test_the_penalty_starts_when_the_mean_leaves_the_bounds() -> None:
    penalty, values = BoundaryPenalty(2, 8), np.arange(8.0)
    U = np.tile([0.5, 1.2], (8, 1))
    np.testing.assert_array_equal(_penalize(penalty, [0.5, 0.9], values, U), values)
    assert not penalty.weights.any()

    # Twice the interquartile range of the fitness for a step of the distribution: 3.5 / (0.1**2 * 1).
    found = _penalize(penalty, [0.5, 1.05], values, U)
    np.testing.assert_allclose(penalty.weights, 2 * 3.5 / 0.01)
    np.testing.assert_allclose(found, values + 700 * 0.2**2 / 2)

    # The weights stay when they are set, from the third generation on; the second one sets them again.
    _penalize(penalty, [0.5, 1.05], 3 * values, U)
    np.testing.assert_allclose(penalty.weights, 700)
    early = BoundaryPenalty(2, 8)
    _penalize(early, [0.5, 1.05], values)
    _penalize(early, [0.5, 1.05], 3 * values)
    np.testing.assert_allclose(early.weights, 2100)


def test_the_weights_grow_for_the_variables_far_outside_and_fall_when_they_are_too_large() -> None:
    penalty, values = BoundaryPenalty(2, 8), np.arange(8.0)
    mu_eff = StrategyParameters.default(2, 8).mu_eff
    rate = min(1.0, mu_eff / 20) / 2
    for _ in range(3):
        _penalize(penalty, [0.5, 1.05], values)
    # The second variable is 9 deviations outside, and the threshold is 3.
    _penalize(penalty, [0.5, 1.9], values)
    np.testing.assert_allclose(penalty.weights, [700, 700 * math.exp(rate * math.tanh(2))])

    penalty.weights[:] = [1800.0, 1700.0]  # Five times the median spread is 1750.
    _penalize(penalty, [0.5, 0.5], values)
    np.testing.assert_allclose(penalty.weights, [1800 * math.exp(-2 / 3 * rate), 1700])


def test_the_limit_of_the_weights_comes_from_the_recent_spreads() -> None:
    penalty = BoundaryPenalty(2, 8)
    # The last 20 + ceil(3 * 2 / 8) = 21 spreads are 11 large ones, with that of the last call, and 10 small ones.
    for scale in [0.01] * 10 + [1.0] * 10 + [0.01] * 10:
        _penalize(penalty, [0.5, 0.5], scale * np.arange(8.0))
    penalty.weights[:] = 1700.0
    _penalize(penalty, [0.5, 0.5], np.arange(8.0))
    np.testing.assert_allclose(penalty.weights, 1700)


def test_a_flat_fitness_leaves_the_penalty_waiting_for_a_scale() -> None:
    penalty = BoundaryPenalty(2, 8)
    assert (_penalize(penalty, [0.5, 1.5], np.ones(8)) == 1).all() and not penalty.weights.any()
    _penalize(penalty, [0.5, 1.05], np.arange(8.0))
    assert penalty.weights.all()


@pytest.mark.parametrize("center", [1.0, 3.0])
def test_an_optimum_on_the_bounds_is_found_without_leaving_them(center: float) -> None:
    seen = []

    def objective(X: Any) -> Any:
        seen.append(X.copy())
        return np.sum((X - center) ** 2, axis=1)

    problem = vamos.make_problem(
        objective, n_var=4, n_obj=1, xl=[-1.0, 0.0, -5.0, 0.9], xu=[1.0, 1.0, 1.0, 1.0], vectorized=True, encoding="real"
    )
    result = _run(problem, 3000)

    X = np.concatenate(seen)
    assert (X >= problem.xl).all() and (X <= problem.xu).all()
    np.testing.assert_allclose(result["X"], 1.0, atol=1e-6)


# When a search ends.


def _criteria(n: int = 2, size: int = 6, sigma: float = 0.3) -> tuple[StoppingCriteria, SearchDistribution]:
    return StoppingCriteria(n, size, sigma), SearchDistribution(np.full(n, 0.5), sigma, size)


def test_equal_and_almost_equal_values_end_the_search() -> None:
    # 10 + 30 * 2 / 6 = 20 generations.
    for change, name in ((0.0, "EqualFunValues"), (1e-14, "TolFun")):
        stopping, d = _criteria()
        found = [stopping(np.full(6, 1.0 + change * (g % 2)), d) for g in range(20)]
        assert found == [None] * 19 + [name]
    # A generation with a wider range goes on.
    stopping, d = _criteria()
    assert {stopping(np.array([1.0 + 1e-14 * (g % 2), 2.0]), d) for g in range(30)} == {None}


def test_a_search_that_does_not_improve_for_long_ends() -> None:
    def search(trend: float) -> tuple[int, str | None]:
        stopping, d = _criteria()
        rng = np.random.default_rng(1)
        for g in range(400):
            found = stopping(trend * g + rng.uniform(size=6), d)
            if found:
                return g + 1, found
        return 400, None

    # 120 + 30 * 2 / 6 generations at least.
    generations, name = search(0.0)
    assert name == "Stagnation" and 130 <= generations < 300
    assert search(-0.1) == (400, None)
    assert search(+0.1) == (130, "Stagnation")


def test_stagnation_compares_the_first_and_the_last_thirty_percent() -> None:
    # With wider windows, this history would not improve.
    assert not _stagnates([5, 5, 5, 0, 0, 0, 9, 4, 4, 4]) and _stagnates([4, 4, 4, 9, 9, 9, 0, 4, 4, 4])


def test_the_shape_and_the_size_of_the_distribution_end_the_search() -> None:
    fitness = np.arange(6.0)

    def found(**changes: Any) -> str | None:
        stopping, d = _criteria()
        for key, value in changes.items():
            setattr(d, key, value)
        return stopping(fitness, d)

    assert found() is None
    assert found(D=np.array([1.0, 1.01e7])) == "ConditionCov" and found(D=np.array([0.0, 1.0])) == "ConditionCov"
    assert found(D=np.array([1.0, 1e3])) is None
    assert found(sigma=0.31e4) == "TolXUp"
    tiny = {"sigma": 1e-13, "mean": np.zeros(2)}
    assert found(**tiny) == "TolX" and found(**tiny, path_c=np.array([0.0, 100.0])) is None
    # The mean does not change by a tenth of a deviation along an axis, or by a fifth in a variable.
    flat = {"mean": np.array([1e9, 1e9]), "C": np.diag([1e-24, 1.0])}
    assert found(**flat, D=np.array([1e-6, 1.0])) == "NoEffectAxis"
    assert found(**flat, D=np.array([1e-6, 1.0]), generation=1) == "NoEffectCoord"


# Runs.


def test_each_restart_starts_at_random_with_a_larger_population() -> None:
    algorithm = CMAES({"pop_size": 6, "restart_growth": 1.5}, NumPyKernel())
    problem = vamos.make_problem(lambda X: np.zeros(len(X)), n_var=3, n_obj=1, xl=0, xu=1, vectorized=True, encoding="real")
    algorithm.initialize(problem, ("max_evaluations", 5000), seed=1)
    sizes, means = [], []
    while not algorithm.should_terminate():
        state = algorithm.state
        if not sizes or len(state.stops) == len(sizes):
            sizes.append(state.pop_size)
            means.append(state.distribution.mean)
            assert state.distribution.sigma == 0.3 and (state.distribution.C == np.eye(3)).all()
        algorithm.tell(SerialEvalBackend().evaluate(algorithm.ask(), problem))

    # round(6 * 1.5**k); a constant objective ends a start after 10 + ceil(90 / lambda) generations.
    assert sizes[:5] == [6, 9, 14, 20, 30]
    assert set(state.stops) == {"EqualFunValues"} and algorithm.result()["restarts"] == len(state.stops)
    assert len({mean.tobytes() for mean in means}) == len(means) and all(((mean >= 0) & (mean <= 1)).all() for mean in means)


def test_the_restarts_find_an_optimum_among_many() -> None:
    result = vamos.optimize("rastrigin", algorithm="cmaes", n_var=10, max_evaluations=150_000, seed=1)
    assert result.data["restarts"] > 1 and result.optimum_gap < 1e-9


def test_constraints_put_feasibility_first() -> None:
    # The unconstrained optimum, 0.3 in every variable, violates x0 >= 0.6.
    problem = _sphere(constraints=lambda X: 0.6 - X[:, :1], n_constraints=1)
    result = vamos.optimize(problem, algorithm="cmaes", max_evaluations=4000, seed=2)

    assert result.incumbent is not None and result.incumbent["feasible"]
    assert result.F[0, 0] == result.incumbent["value"] == pytest.approx(0.09, abs=1e-6)
    np.testing.assert_allclose(result.X, [[0.6, 0.3, 0.3, 0.3]], atol=1e-3)
    assert _run(problem, 2000, constraint_mode="none")["F"][0, 0] < 1e-9


def test_an_infeasible_solution_is_worse_than_every_feasible_one_of_its_generation() -> None:
    from vamos.engine.algorithm.cmaes.cmaes import _fitness

    f, violation = np.array([3.0, -9.0, 5.0, 1.0]), np.array([0.0, 2.0, 0.0, 0.5])
    assert _fitness(f, violation).tolist() == [3.0, 7.0, 5.0, 5.5]
    assert _fitness(f[:2], violation[:2] + 1).tolist() == [1.0, 3.0]
    assert _fitness(f, np.zeros(4)).tolist() == f.tolist()


@pytest.mark.parametrize("budget", [1, 2, 9, 10, 133])
def test_a_run_spends_its_exact_budget(budget: int) -> None:
    result = _run(_sphere(), budget)
    assert result["evaluations"] == budget and result["generation"] == math.ceil((budget - 1) / 8)


def test_ask_and_tell_repeat_the_run() -> None:
    problem = _sphere(constraints=lambda X: 0.6 - X[:, :1], n_constraints=1)
    expected = _run(problem, 3333)

    algorithm = CMAES({"pop_size": 8}, NumPyKernel())
    algorithm.initialize(problem, ("max_evaluations", 3333), seed=1)
    while not algorithm.should_terminate():
        algorithm.tell(SerialEvalBackend().evaluate(algorithm.ask(), problem))
    result = algorithm.result()

    assert expected["restarts"] > 0 and result["restarts"] == expected["restarts"]
    for key in ("X", "F", "G"):
        np.testing.assert_array_equal(result[key], expected[key])
        np.testing.assert_array_equal(result["population"][key], expected["population"][key])


def test_the_ranges_of_the_variables_do_not_change_the_search() -> None:
    scale, shift = np.array([1.0, 1e3, 1e-3, 8.0]), np.array([0.0, 5.0, -2.0, 1.0])
    problem = vamos.make_problem(
        lambda X: np.sum(((X - shift) / scale - 0.3) ** 2, axis=1),
        **{"n_var": 4, "n_obj": 1, "xl": shift - scale, "xu": shift + scale, "vectorized": True, "encoding": "real"},
    )
    np.testing.assert_allclose((_run(problem, 300)["X"] - shift) / scale, _run(_sphere(), 300)["X"], rtol=1e-6)


def test_a_variable_with_one_value_keeps_it() -> None:
    result = _run(_sphere(xl=[-1.0, 0.25, -1.0, -1.0], xu=[1.0, 0.25, 1.0, 1.0]), 2000)
    np.testing.assert_allclose(result["X"], [[0.3, 0.25, 0.3, 0.3]], atol=1e-4)


def test_the_first_solution_can_be_given_and_is_evaluated() -> None:
    start = np.array([[0.3, 0.3, 0.3, 0.3]])
    result = _run(_sphere(), 50, initializer={"type": "custom", "fn": lambda: start}, sigma=1e-3)
    np.testing.assert_array_equal(result["X"], start)

    algorithm = CMAES({"pop_size": 2000, "initializer": {"type": "custom", "fn": lambda: start}, "sigma": 0.01}, NumPyKernel())
    algorithm.initialize(_sphere(), ("max_evaluations", 5000), seed=1)
    X = algorithm.ask()
    # sigma is a fraction of the range of the variables, 2 here.
    np.testing.assert_allclose(X.mean(axis=0), 0.3, atol=2e-3)
    np.testing.assert_allclose(X.std(axis=0), 0.02, rtol=0.05)


# The configuration.


def test_the_default_configuration_is_that_of_the_papers() -> None:
    config = CMAESConfig.default(n_var=30)
    assert (config.pop_size, config.sigma, config.restart_growth) == (14, 0.3, 2.0)
    assert [CMAESConfig.default(n_var=n).pop_size for n in (1, 2, 10, 50, 100)] == [4, 6, 10, 15, 17]
    assert CMAESConfig.default(pop_size=50, n_var=30).pop_size == 50
    with pytest.raises(ConfigurationError, match="depends on the number of variables"):
        CMAESConfig.default()


def test_the_population_comes_from_the_problem_unless_told() -> None:
    sizes = [
        vamos.optimize(_sphere(), algorithm="cmaes", max_evaluations=1 + size, seed=1, **options).data["population"]["F"].shape[0]
        for size, options in ((8, {}), (30, {"pop_size": 30}))
    ]
    assert sizes == [8, 30]
    plan = vamos.plan_study(vamos.StudySpec(problems=["sphere"], algorithms=["cmaes"], seeds=[1], max_evaluations=1000)).plan
    assert plan.tasks[0].resolved_run_spec["algorithm"]["config"]["pop_size"] == 14


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("pop_size", 1, "at least 2"),
        ("sigma", 0.0, "must be positive"),
        ("sigma", float("nan"), "finite number"),
        ("restart_growth", 0.9, "at least 1"),
        ("restart_growth", True, "finite number"),
    ],
)
def test_wrong_settings_are_rejected(field: str, value: object, message: str) -> None:
    with pytest.raises(ConfigurationError, match=message):
        CMAESConfig(**{"pop_size": 20, field: value})


def test_it_needs_one_objective_real_variables_and_no_n_gen() -> None:
    with pytest.raises(ConfigurationError, match="at most 1 objective"):
        vamos.optimize("zdt1", algorithm="cmaes", max_evaluations=100)
    with pytest.raises(ConfigurationError, match="real variables"):
        vamos.optimize("tsp_kroa100", algorithm="cmaes", max_evaluations=100)
    with pytest.raises(ConfigurationError, match="generations of CMA-ES take different numbers of evaluations"):
        CMAES({"pop_size": 20}, NumPyKernel()).run(_sphere(), ("n_gen", 7), seed=1)


@pytest.mark.parametrize(("n", "size"), [(1, 4), (1, 2), (2, 2), (3, 200)])
def test_the_smallest_and_the_largest_populations_run(n: int, size: int) -> None:
    result = _run(_sphere(n_var=n), 4000, pop_size=size)
    assert result["evaluations"] == 4000 and result["F"][0, 0] < 1e-6


def test_the_medians_and_the_quartiles_are_those_of_numpy() -> None:
    rng = np.random.default_rng(1)
    for size in [*range(1, 40), 200]:
        for scale in (1e-9, 1.0, 1e12):
            values = rng.normal(size=size) * scale + rng.normal()
            for sample in (values, np.round(values)):
                assert median(sample.tolist()) == np.median(sample)
                np.testing.assert_array_equal(quartiles(sample.tolist()), np.percentile(sample, [25, 75]))
