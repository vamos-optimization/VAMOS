"""``min_step`` of the integer polynomial mutation: a mutated variable that rounding would leave as it was moves."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np
import pytest

from vamos import make_problem_selection, optimize
from vamos.algorithms import NSGAIIConfig
from vamos.engine.algorithm.catalog import ENABLED_ALGORITHMS, encoding_violation
from vamos.engine.algorithm.config.defaults import build_default_algorithm_config
from vamos.engine.operators.impl.integer import IntegerPolynomialMutation, integer_polynomial_mutation
from vamos.engine.operators.policies.spea2 import build_variation_operators
from vamos.engine.tuning import config_from_assignment
from vamos.engine.tuning.grammar import builtin_parameter_space
from vamos.engine.variation import VariationPipeline
from vamos.exceptions import ConfigurationError


def _mutated(X: np.ndarray, lower: Any, upper: Any, *, prob: float = 1.0, eta: float = 20.0, seed: int = 0, **options: Any) -> np.ndarray:
    mutated = X.copy()
    integer_polynomial_mutation(mutated, prob, eta, lower, upper, np.random.default_rng(seed), **options)
    return mutated


@pytest.mark.parametrize("top", [1, 2, 4, 10, 1000])
def test_every_mutated_variable_moves_and_stays_within_the_bounds(top: int) -> None:
    lower, upper = np.full(8, -3), np.full(8, top - 3)
    X = np.random.default_rng(1).integers(lower, upper + 1, size=(500, 8))
    mutated = _mutated(X, lower, upper, min_step=1)

    assert (mutated != X).all()
    assert mutated.min() >= -3 and mutated.max() <= top - 3


def test_it_only_changes_what_rounding_leaves_alone() -> None:
    lower, upper = np.zeros(6, dtype=int), np.full(6, 10)
    X = np.random.default_rng(2).integers(0, 11, size=(2000, 6))
    plain, moved = (_mutated(X, lower, upper, prob=0.4, min_step=step) for step in (0, 1))
    chosen = np.random.default_rng(0).random(X.shape) <= 0.4

    np.testing.assert_array_equal(moved[plain != X], plain[plain != X])
    np.testing.assert_array_equal(np.abs(moved - X)[chosen & (plain == X)], 1)
    np.testing.assert_array_equal(moved[~chosen], X[~chosen])


def test_the_step_has_the_direction_of_the_mutation_except_at_a_bound() -> None:
    X = np.tile(np.array([0, 5, 10]), (4000, 1))
    change = _mutated(X, np.zeros(3), np.full(3, 10.0), eta=1000.0, min_step=1) - X  # Every step rounds to 0.

    np.testing.assert_array_equal(change[:, 0], 1)
    np.testing.assert_array_equal(change[:, 2], -1)
    assert set(change[:, 1].tolist()) == {-1, 1} and abs(change[:, 1].mean()) < 0.05


def test_a_larger_step_ends_at_the_bound() -> None:
    X = np.tile(np.array([0, 1, 4, 5]), (200, 1))
    mutated = _mutated(X, np.zeros(4), np.full(4, 5.0), eta=1000.0, min_step=3)

    assert [set(column.tolist()) for column in mutated.T] == [{3}, {0, 4}, {1, 5}, {2}]


def test_a_variable_with_one_value_keeps_it() -> None:
    X = np.full((50, 2), 7)
    np.testing.assert_array_equal(_mutated(X, np.array([7, 7]), np.array([7, 8]), min_step=1), np.tile([7, 8], (50, 1)))


def test_without_the_option_the_mutation_is_that_of_vamos_1() -> None:
    X = np.random.default_rng(3).integers(0, 11, size=(300, 5))
    lower, upper = np.zeros(5), np.full(5, 10.0)

    np.testing.assert_array_equal(_mutated(X, lower, upper), _mutated(X, lower, upper, min_step=0))
    assert (_mutated(X, lower, upper) == X).mean() > 0.5


@pytest.mark.parametrize("name", ["pm", "polynomial"])
def test_every_way_of_building_the_operator_passes_the_option(name: str) -> None:
    lower, upper = np.zeros(4), np.full(4, 3.0)
    X = np.random.default_rng(4).integers(0, 4, size=(200, 4))
    params = {"prob": 1.0, "eta": 20.0, "min_step": 1}
    expected = _mutated(X, lower, upper, seed=9, min_step=1)

    config = {"crossover": ("uniform", {"prob": 0.9}), "mutation": (name, params)}
    mutate = [part for part in build_variation_operators(config, "integer", 4, lower, upper, np.random.default_rng(1)) if callable(part)][1]
    np.testing.assert_array_equal(mutate(X.copy(), np.random.default_rng(9)), expected)

    pipeline = VariationPipeline(
        encoding="integer",
        cross_method="uniform",
        cross_params={"prob": 0.0},
        mut_method=name,
        mut_params=params,
        xl=lower,
        xu=upper,
        workspace=None,
        problem=None,
    )
    np.testing.assert_array_equal(pipeline.mutation_op(X.copy(), np.random.default_rng(9)), expected)

    direct = X.copy()
    IntegerPolynomialMutation(**params)(direct, np.random.default_rng(9), lower=lower, upper=upper)
    np.testing.assert_array_equal(direct, expected)


@pytest.mark.parametrize("step", [-1, 0.5, True, "1"])
def test_a_step_must_be_an_integer_of_at_least_0(step: Any) -> None:
    config = NSGAIIConfig.builder().pop_size(10).crossover("sbx").mutation("polynomial", min_step=step).build()
    with pytest.raises(ConfigurationError, match="min_step must be an integer of at least 0"):
        optimize("int_alloc", algorithm="nsgaii", algorithm_config=config, max_evaluations=20)


@pytest.mark.parametrize("algorithm", [name for name in ENABLED_ALGORITHMS if encoding_violation(name, "integer") is None])
def test_the_default_mutation_of_integer_problems_has_a_step_of_1(algorithm: str) -> None:
    config = build_default_algorithm_config(algorithm, pop_size=20, n_var=20, n_obj=2, encoding="integer")
    name, params = config.to_dict()["mutation"]
    assert name in ("pm", "polynomial") and params == {"prob": 0.05, "eta": 20.0, "min_step": 1}


def test_the_default_search_is_better_on_integers_of_few_values() -> None:
    problem = make_problem_selection("int_alloc", n_var=20).instantiate()
    default = NSGAIIConfig.default(pop_size=60, n_var=20, encoding="integer")
    old = replace(default, mutation=("pm", {"prob": 0.05, "eta": 20.0}))
    lowest = [
        np.mean(
            [
                optimize(problem, algorithm="nsgaii", algorithm_config=config, max_evaluations=3000, seed=seed).F[:, 1].min()
                for seed in range(3)
            ]
        )
        for config in (default, old)
    ]
    assert lowest[0] < lowest[1]


def test_an_integer_tuning_space_tunes_the_step_and_its_earlier_assignments_have_none() -> None:
    space = builtin_parameter_space("nsgaii_integer")
    values = {**space.default_values(), "pop_size": 20, "n_obj": 2}
    assert config_from_assignment("nsgaii_integer", values).mutation == ("polynomial", {"eta": 20.0, "min_step": 1})

    # An assignment that VAMOS 1.x saved builds the mutation it built.
    del values["polynomial_mutation_min_step"]
    assert config_from_assignment("nsgaii_integer", values).mutation == ("polynomial", {"eta": 20.0})
