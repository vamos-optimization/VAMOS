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


def _edge_recombination(first: np.ndarray, second: np.ndarray, rng: np.random.Generator) -> list[list[int]]:
    """Edge recombination as it is defined: after an item goes the one of its neighbours that has the fewest neighbours left."""
    n = first.size
    edges: list[set[Any]] = [set() for _ in range(n)]
    for parent in (first, second):
        for i in range(n):
            edges[parent[i]].add(parent[(i - 1) % n])
            edges[parent[i]].add(parent[(i + 1) % n])
    children = []
    for one, other in ((first, second), (second, first)):
        left = [set(items) for items in edges]
        child = [one[0] if rng.random() < 0.5 else other[0]]
        while len(child) < n:
            for items in left:
                items.discard(child[-1])
            near = left[child[-1]]
            fewest = min((len(left[item]) for item in near), default=0)
            choices = [item for item in near if len(left[item]) == fewest] or np.setdiff1d(np.arange(n), child)
            child.append(rng.choice(choices))
        children.append(child)
    return children


def _alternating_edges(first: np.ndarray, second: np.ndarray, rng: np.random.Generator) -> list[list[int]]:
    """Alternating edges as it is defined: the successor of the item in each parent in turn, or in the other, or any item left."""
    children = []
    for parents in ((first, second), (second, first)):
        child = [parents[0][0]]
        while len(child) < first.size:
            turn = len(child) - 1
            successors = [np.roll(parent, -1)[parent == child[-1]][0] for parent in (parents[turn % 2], parents[(turn + 1) % 2])]
            free = [item for item in successors if item not in child]
            child.append(free[0] if free else rng.choice(np.setdiff1d(np.arange(first.size), child)))
        children.append(child)
    return children


@pytest.mark.parametrize(
    ("operator", "definition"),
    [(operators.edge_recombination_crossover, _edge_recombination), (operators.alternating_edges_crossover, _alternating_edges)],
)
@pytest.mark.parametrize("n", [2, 3, 5, 9, 30])
def test_the_crossovers_of_edges_do_what_their_definition_says(
    operator: Callable[..., Any], definition: Callable[..., Any], n: int
) -> None:
    for seed in range(15):
        parents = operators.random_permutation_population(6, n, np.random.default_rng(seed))
        if seed % 3 == 0:
            parents[1] = np.roll(parents[0], 1)
        rng, other = np.random.default_rng(seed), np.random.default_rng(seed)
        children = operator(parents, 1.0, rng)
        other.random(3)  # Whether each pair crosses.
        assert children.tolist() == [child for pair in range(3) for child in definition(parents[2 * pair], parents[2 * pair + 1], other)]
        assert rng.bit_generator.state == other.bit_generator.state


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
