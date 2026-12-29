"""The permutation and integer operators give the same children, and leave the generator the same, with their compiled versions."""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from vamos import make_problem, optimize
from vamos.algorithms import GAConfig, NSGAIIConfig
from vamos.engine.operators.impl import permutation as operators
from vamos.engine.operators.impl._permutation_common import many_cut_points, two_cut_points
from vamos.engine.operators.impl.integer import integer_polynomial_mutation, integer_sbx_crossover
from vamos.engine.operators.impl.registry import get_operator_registry
from vamos.engine.variation import VariationPipeline, helpers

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


# The number of variables, the bounds and the index; the third case has a variable with equal bounds.
INTEGER_CASES = [(1, 0, 1, 20.0), (6, -50, 50, 20.0), (4, [0, 3, -7, 0], [10, 3, 7, 1], 2.0), (30, -3, 1000, 0.0), (5, 0, 4, 100.0)]


@pytest.mark.parametrize(("n", "low", "high", "eta"), INTEGER_CASES)
@pytest.mark.parametrize("kind", [np.int32, np.int64])
def test_the_compiled_integer_operators_are_the_references(n: int, low: Any, high: Any, eta: float, kind: Any) -> None:
    pytest.importorskip("numba")
    from vamos.foundation.kernel._numba_integer import numba_integer_kernels

    lower, upper = np.broadcast_to(low, n), np.broadcast_to(high, n)
    for seed in range(20):
        parents = np.random.default_rng(seed).integers(lower, upper + 1, size=(seed % 5 + 1, n)).astype(kind)
        if seed % 4 == 0:
            parents[0] = lower  # On the bounds, and two equal parents.
            parents[-1] = parents[0]
        for operate in (
            lambda X, rng, **options: integer_sbx_crossover(X, 0.8, eta, lower, upper, rng, **options),
            lambda X, rng, **options: integer_polynomial_mutation(X, 0.7, eta, lower, upper, rng, **options),
            lambda X, rng, **options: integer_polynomial_mutation(X, 0.7, eta, lower, upper, rng, min_step=1, **options),
        ):
            children, states = [], []
            for options in ({}, {"kernels": numba_integer_kernels()}):
                rng, X = np.random.default_rng(seed + 50), parents.copy()
                made = operate(X, rng, **options)
                children.append(X if made is None else made)
                states.append(rng.bit_generator.state)
            np.testing.assert_array_equal(children[0], children[1], strict=True)
            assert states[0] == states[1]


def test_both_engines_give_the_same_run_with_integers() -> None:
    pytest.importorskip("numba")
    problem = make_problem(
        lambda X: ((X - 7.0) ** 2).sum(axis=1), n_var=8, n_obj=1, xl=-100, xu=100, vectorized=True, encoding="integer", name="integers"
    )
    config = GAConfig.default(n_var=8, encoding="integer")
    runs = [optimize(problem, algorithm="ga", algorithm_config=config, max_evaluations=1500, seed=5, engine=e) for e in ("numpy", "numba")]
    for key in ("X", "F"):
        np.testing.assert_array_equal(runs[0].data["population"][key], runs[1].data["population"][key], strict=True)


def _reversed_parents(parents: np.ndarray, prob: float, rng: np.random.Generator) -> np.ndarray:
    return parents[:, ::-1].copy()


def _reverse(X: np.ndarray, prob: float, rng: np.random.Generator) -> None:
    X[:] = X[:, ::-1]


def _copied_parents(parents: np.ndarray, prob: float, eta: float, xl: Any, xu: Any, rng: np.random.Generator) -> np.ndarray:
    return parents.copy()


def _one_more(X: np.ndarray, prob: float, eta: float, xl: Any, xu: Any, rng: np.random.Generator, least: int) -> None:
    X[:] = np.clip(X + 1, xl, xu)


@pytest.mark.parametrize(
    ("encoding", "kind", "name", "operator"),
    [
        ("permutation", "crossover", "of_a_program", _reversed_parents),
        ("permutation", "mutation", "of_a_program", _reverse),
        ("permutation", "crossover", "ox", _reversed_parents),
        ("permutation", "mutation", "swap", _reverse),
        ("integer", "crossover", "sbx", _copied_parents),
        ("integer", "mutation", "pm", _one_more),
    ],
)
def test_an_operator_of_a_program_keeps_its_signature_with_both_engines(
    monkeypatch: pytest.MonkeyPatch, encoding: str, kind: str, name: str, operator: Callable[..., Any]
) -> None:
    pytest.importorskip("numba")
    default = GAConfig.default(pop_size=10, n_var=6, encoding=encoding)
    table = getattr(helpers, f"{'PERM' if encoding == 'permutation' else 'INT'}_{kind.upper()}")
    monkeypatch.setitem(table._items, name, operator)
    monkeypatch.setitem(get_operator_registry()._items, name, operator)
    problem = make_problem(
        lambda X: np.abs(np.diff(X, axis=1)).sum(axis=1), n_var=6, n_obj=1, xl=0, xu=5, vectorized=True, encoding=encoding, name="jumps"
    )
    config = dataclasses.replace(default, **{kind: (name, {"prob": 1.0})})
    runs = [optimize(problem, algorithm="ga", algorithm_config=config, max_evaluations=60, seed=3, engine=e) for e in ("numpy", "numba")]
    np.testing.assert_array_equal(runs[0].data["population"]["X"], runs[1].data["population"]["X"], strict=True)


@pytest.mark.parametrize(
    ("encoding", "crossover", "mutation", "called"),
    [
        ("permutation", "ox", "swap", {"order_crossover", "swap_items"}),
        ("permutation", "erx", "displacement", {"invalid_row"}),
        ("integer", "sbx", "pm", {"sbx_crossover", "polynomial_mutation"}),
        ("integer", "sbx", "polynomial", {"sbx_crossover", "polynomial_mutation"}),
    ],
)
def test_the_pipeline_gives_the_operators_of_vamos_their_compiled_versions(
    encoding: str, crossover: str, mutation: str, called: set[str]
) -> None:
    pytest.importorskip("numba")
    from vamos.foundation.kernel._numba_integer import numba_integer_kernels
    from vamos.foundation.kernel._numba_permutation import numba_permutation_kernels

    used: set[str] = set()

    class Spy:
        def __init__(self, compiled: Any) -> None:
            self._compiled = compiled

        def __getattr__(self, name: str) -> Any:
            used.add(name)
            return getattr(self._compiled, name)

    spies = SimpleNamespace(permutations=Spy(numba_permutation_kernels()), integers=Spy(numba_integer_kernels()))
    pipeline = VariationPipeline(
        encoding=encoding,
        cross_method=crossover,
        cross_params={"prob": 1.0},
        mut_method=mutation,
        mut_params={"prob": 1.0},
        xl=np.zeros(8, dtype=int),
        xu=np.full(8, 7),
        workspace=None,
        variation_kernels=spies,
    )
    rng = np.random.default_rng(1)
    pipeline.produce_offspring(operators.random_permutation_population(8, 8, rng), rng)
    assert called <= used


@pytest.mark.parametrize("wrong", [[0, 1, 1], [0, 1, 3], [0, -1, 2], [0, 1, -1]])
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
