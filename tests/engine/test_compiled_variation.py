"""The algorithms for one objective give the same runs with NumPy and with the compiled steps of Numba, bit by bit."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from vamos import make_problem, optimize
from vamos.algorithms import DEConfig, LSHADEConfig, PSOConfig, SHADEConfig
from vamos.engine.variation.differential import donor_places, draw_donors
from vamos.foundation.kernel.registry import resolve_kernel
from vamos.foundation.problem.types import ProblemProtocol

pytest.importorskip("numba")


def _problem(name: str) -> str | ProblemProtocol:
    if name == "constrained":
        # The optimum is on the constraint, and most of the box is infeasible.
        return make_problem(
            lambda X: (X**2).sum(axis=1),
            n_var=6,
            n_obj=1,
            xl=-5.0,
            xu=5.0,
            constraints=lambda X: np.column_stack([1.0 - X[:, 0] - X[:, 1], X[:, 2] - 0.5]),
            n_constraints=2,
            vectorized=True,
            encoding="real",
        )
    if name == "corner":
        # The optimum is at a corner, so many trial vectors leave the bounds.
        return make_problem(
            lambda X: X.sum(axis=1), n_var=8, n_obj=1, xl=np.arange(8) - 3.0, xu=np.arange(8) + 1.0, vectorized=True, encoding="real"
        )
    return name


RUNS: list[tuple[str, Any]] = [
    ("de", DEConfig.builder().pop_size(20).build()),
    ("de", DEConfig.builder().pop_size(21).strategy("best/1/bin").cr(0.3).f(0.7).build()),
    ("de", DEConfig.builder().pop_size(20).strategy("current-to-best/1/bin").build()),
    ("de", DEConfig.builder().pop_size(4).repair("reflect").build()),
    ("de", DEConfig.builder().pop_size(12).cr(0.0).repair("random").build()),
    ("shade", SHADEConfig.builder().pop_size(20).build()),
    ("shade", SHADEConfig.builder().pop_size(15).archive_rate(0.0).repair("random").build()),
    ("lshade", LSHADEConfig.builder().pop_size(30).build()),
    ("pso", PSOConfig.builder().pop_size(10).build()),
    ("pso", PSOConfig.builder().pop_size(11).topology("global").vmax_fraction(0.1).build()),
    ("pso", PSOConfig.builder().pop_size(3).c1(1.5).c2(2.7).build()),
]


@pytest.mark.parametrize("problem", ["rastrigin", "constrained", "corner"])
@pytest.mark.parametrize(("algorithm", "config"), RUNS, ids=[f"{name}-{row}" for row, (name, _) in enumerate(RUNS)])
def test_both_engines_give_the_same_run(algorithm: str, config: Any, problem: str) -> None:
    runs = [
        optimize(_problem(problem), algorithm=algorithm, algorithm_config=config, max_evaluations=1503, seed=7, engine=engine)
        for engine in ("numpy", "numba")
    ]
    for reference, compiled in ((runs[0].data, runs[1].data), (runs[0].data["population"], runs[1].data["population"])):
        for key in ("X", "F", "G"):
            np.testing.assert_array_equal(reference.get(key), compiled.get(key), strict=True)


@pytest.mark.parametrize("count", [1, 2, 3, 4])
@pytest.mark.parametrize("n", [5, 6, 50])
def test_the_compiled_donors_are_those_of_the_reference(n: int, count: int) -> None:
    kernels = resolve_kernel("numba").single_objective_kernels()
    assert kernels is not None
    for seed in range(20):
        donors = kernels.distinct_donors(np.stack(donor_places(n, np.random.default_rng(seed), count)))
        np.testing.assert_array_equal(donors, np.stack(draw_donors(n, np.random.default_rng(seed), count)))


def test_a_variable_crosses_only_when_its_uniform_is_below_the_rate() -> None:
    kernels = resolve_kernel("numba").single_objective_kernels()
    assert kernels is not None
    X = np.arange(12.0).reshape(4, 3)
    base, goal, plus, minus = (np.full(4, row) for row in (1, -1, 2, 3))
    uniforms = np.tile([0.4, 0.5, 0.6], (4, 1))
    bounds = np.full(3, -100.0), np.full(3, 100.0)
    trial = kernels.trial_vectors(
        X, X[:0], base, goal, plus, minus, np.full(4, 0.5), np.full(4, 0.5), np.full(4, 2), uniforms, *bounds, False
    )
    np.testing.assert_array_equal(trial, np.where([True, False, True], X[1] + 0.5 * (X[2] - X[3]), X))


def test_a_variable_with_equal_bounds_stays_there_in_both_engines() -> None:
    problem = make_problem(
        lambda X: (X**2).sum(axis=1), n_var=3, n_obj=1, xl=[-1.0, 2.0, -1.0], xu=[1.0, 2.0, 1.0], vectorized=True, encoding="real"
    )
    for algorithm, config in (RUNS[0], RUNS[5], RUNS[8]):
        rows = [
            optimize(problem, algorithm=algorithm, algorithm_config=config, max_evaluations=500, seed=3, engine=engine).data["population"]
            for engine in ("numpy", "numba")
        ]
        np.testing.assert_array_equal(rows[0]["X"], rows[1]["X"], strict=True)
        assert (rows[1]["X"][:, 1] == 2.0).all()
