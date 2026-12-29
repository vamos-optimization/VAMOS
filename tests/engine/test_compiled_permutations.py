"""The permutation operators give the same children and leave the generator as they do without their compiled versions."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

from vamos import optimize
from vamos.algorithms import GAConfig, NSGAIIConfig
from vamos.engine.operators.impl import permutation as operators
from vamos.engine.operators.impl._permutation_common import many_cut_points, two_cut_points

CROSSOVERS = [
    operators.order_crossover,
    operators.pmx_crossover,
    operators.cycle_crossover,
    operators.position_based_crossover,
    operators.edge_recombination_crossover,
    operators.alternating_edges_crossover,
]
MUTATIONS = [
    operators.swap_mutation,
    operators.insert_mutation,
    operators.inversion_mutation,
    operators.two_opt_mutation,
    operators.scramble_mutation,
    operators.displacement_mutation,
]


@pytest.fixture(scope="module")
def kernels() -> Any:
    pytest.importorskip("numba")
    from vamos.foundation.kernel._numba_permutation import numba_permutation_kernels

    return numba_permutation_kernels()


@pytest.mark.parametrize("operator", [*CROSSOVERS, *MUTATIONS], ids=lambda operator: operator.__name__)
@pytest.mark.parametrize("n", [1, 2, 3, 8, 25])
def test_the_compiled_operator_is_the_reference(kernels: Any, operator: Callable[..., Any], n: int) -> None:
    for seed in range(12):
        # An odd number of parents too, and the two kinds of integers that populations have.
        rows, kind = (1, 2, 7, 20)[seed % 4], (np.int32, np.int64)[seed % 2]
        parents = operators.random_permutation_population(rows, n, np.random.default_rng(seed)).astype(kind)
        for prob in (0.0, 0.6, 1.0):
            children, states = [], []
            for options in ({}, {"kernels": kernels}):
                rng, X = np.random.default_rng(seed + 100), parents.copy()
                made = operator(X, prob, rng, **options)
                children.append(X if made is None else made)
                states.append(rng.bit_generator.state)
            np.testing.assert_array_equal(children[0], children[1], strict=True)
            assert states[0] == states[1]


@pytest.mark.parametrize("wrong", [[0, 1, 1], [0, 1, 3], [0, -1, 2]])
@pytest.mark.parametrize("compiled", [False, True])
def test_the_first_row_that_is_not_a_permutation_is_named(kernels: Any, wrong: list[int], compiled: bool) -> None:
    X = np.array([[2, 0, 1], [0, 1, 2], wrong, wrong])
    with pytest.raises(ValueError, match=r"X row 2 must be a permutation of 0\.\.2"):
        operators.validate_permutation_population(X, label="X", kernels=kernels if compiled else None)


@pytest.mark.parametrize("length", [2, 3, 50])
def test_many_cuts_take_the_numbers_of_the_same_cuts_one_by_one(length: int) -> None:
    rng, other = np.random.default_rng(4), np.random.default_rng(4)
    first, last = many_cut_points(30, length, rng)
    assert list(zip(first.tolist(), last.tolist(), strict=True)) == [two_cut_points(length, other) for _ in range(30)]
    assert rng.bit_generator.state == other.bit_generator.state


@pytest.mark.parametrize("crossover", ["ox", "pmx", "cycle", "position", "edge"])
def test_both_engines_give_the_same_run(crossover: str) -> None:
    pytest.importorskip("numba")
    ga = GAConfig.from_dict({**GAConfig.default(n_var=20, encoding="permutation").to_dict(), "crossover": (crossover, {"prob": 0.9})})
    runs = [optimize("qap_tai20a", algorithm="ga", algorithm_config=ga, max_evaluations=700, seed=2, engine=e) for e in ("numpy", "numba")]
    for key in ("X", "F"):
        np.testing.assert_array_equal(runs[0].data["population"][key], runs[1].data["population"][key], strict=True)


def test_nsgaii_takes_the_compiled_operators_too() -> None:
    pytest.importorskip("numba")
    config = NSGAIIConfig.default(pop_size=20, n_var=6, encoding="permutation")
    runs = [
        optimize("tsp6", algorithm="nsgaii", algorithm_config=config, max_evaluations=400, seed=2, engine=e) for e in ("numpy", "numba")
    ]
    np.testing.assert_array_equal(runs[0].X, runs[1].X, strict=True)
    np.testing.assert_array_equal(runs[0].F, runs[1].F, strict=True)
