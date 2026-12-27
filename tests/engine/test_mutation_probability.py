"""A mutation without a probability, and one with ``prob_factor``, mean the same in every algorithm."""

from __future__ import annotations

import dataclasses
import inspect
from typing import Any

import numpy as np
import pytest

import vamos.algorithms as algorithms
from vamos import make_problem_selection, optimize
from vamos.engine.variation.helpers import REAL_MUTATION_METHODS, apply_mutation_prob_factor, prepare_mutation_params
from vamos.engine.variation.pipeline import VariationPipeline

REAL_ONLY = ("PPS", "ToP")
CONFIGS = {
    name: getattr(algorithms, f"{name}Config")
    for name in (
        *("NSGAII", "MOEAD", "SMSEMOA", "NSGAIII", "SPEA2", "IBEA", "AGEMOEA", "RVEA"),
        *("CCMO", "CTAEA", "CMOEAMS", "PESA2", "PAES", "SMPSO", *REAL_ONLY),
    )
}
# Problem, its number of variables and a mutation other than the default one of the encoding where there is another.
PROBLEMS = {
    "real": ("dtlz2", 12, "polynomial"),
    "binary": ("bin_knapsack", 50, "segment_inversion"),
    "integer": ("int_alloc", 20, "reset"),
    "permutation": ("kroa100", 100, "insert"),
    "mixed": ("mixed_design", 9, "mixed"),
}
PAIRS = [(name, encoding) for name in CONFIGS for encoding in PROBLEMS if encoding == "real" or name not in (*REAL_ONLY, "SMPSO")]
PAIRS.append(("SMPSO", "mixed"))


def _run(name: str, encoding: str, **params: Any) -> np.ndarray[Any, Any]:
    """The variables that ``name`` ends with, when its mutation has these parameters."""
    problem = make_problem_selection(PROBLEMS[encoding][0]).instantiate()
    default = CONFIGS[name].default
    wanted = {"pop_size": 20, "encoding": encoding, "n_obj": problem.n_obj, "n_var": problem.n_var}
    if name == "PAES":
        del wanted["pop_size"]
    config = default(**{key: value for key, value in wanted.items() if key in inspect.signature(default).parameters})
    config = dataclasses.replace(config, mutation=(PROBLEMS[encoding][2], params))
    result = optimize(problem, algorithm=name.lower(), algorithm_config=config, max_evaluations=150, seed=2, engine="numpy")
    return np.asarray(result.X)


@pytest.mark.parametrize(("name", "encoding"), PAIRS)
def test_a_mutation_without_a_probability_mutates(name: str, encoding: str) -> None:
    n_var = PROBLEMS[encoding][1]
    expected: object = "1/n"
    if encoding == "permutation":
        # A swap or an insertion changes the whole solution, so NSGA-II and IBEA use 2/n and PAES, which only mutates, 1.
        expected = 1.0 if name == "PAES" else "1/n" if name in ("MOEAD", "SMSEMOA", "NSGAIII", "SPEA2") else "2/n"
    found = _run(name, encoding)
    np.testing.assert_array_equal(found, _run(name, encoding, prob=expected))
    np.testing.assert_array_equal(found, _run(name, encoding, prob=None))
    assert make_problem_selection(PROBLEMS[encoding][0]).instantiate().n_var == n_var


@pytest.mark.parametrize("key", ["prob_factor", "mutation_prob_factor"])
@pytest.mark.parametrize(("name", "encoding"), PAIRS)
def test_the_factor_of_a_mutation_sets_its_probability(name: str, encoding: str, key: str) -> None:
    probability = 3.0 / PROBLEMS[encoding][1]
    np.testing.assert_array_equal(_run(name, encoding, **{key: 3.0}), _run(name, encoding, prob=probability))
    # The factor wins over a probability, as `mutation_prob_factor` of the configuration does.
    np.testing.assert_array_equal(_run(name, encoding, **{key: 3.0}, prob=0.9), _run(name, encoding, prob=probability))


def test_the_operators_own_name_of_the_probability_still_sets_it() -> None:
    np.testing.assert_array_equal(_run("RVEA", "real", prob_mutation=0.4), _run("RVEA", "real", prob=0.4))


@pytest.mark.parametrize("method", REAL_MUTATION_METHODS)
def test_every_real_mutation_takes_the_same_default(method: str) -> None:
    X = np.full((2000, 20), 0.5)
    for prob in ({}, {"prob": None}):
        pipeline = VariationPipeline(
            encoding="real",
            cross_method=None,
            cross_params={},
            mut_method=method,  # type: ignore[arg-type]
            mut_params=dict(prob),
            xl=np.zeros(20),
            xu=np.ones(20),
            workspace=None,
        )
        changed = pipeline.mutate(X.copy(), np.random.default_rng(1)) != X
        assert changed.mean() == pytest.approx(1 / 20, abs=0.01)


def test_the_factor_of_the_configuration_wins_over_the_one_of_the_mutation() -> None:
    params = {"prob_factor": 1.0, "mutation_prob_factor": 2.0, "eta": 5.0}
    assert apply_mutation_prob_factor(params, 10, 3.0) == {"eta": 5.0, "prob": pytest.approx(0.3)}
    assert apply_mutation_prob_factor(params, 10, None) == {"eta": 5.0, "prob": pytest.approx(0.1)}
    assert apply_mutation_prob_factor({"prob": 0.7}, 10, None) == {"prob": 0.7}


def test_an_empty_probability_counts_as_a_missing_one() -> None:
    assert prepare_mutation_params({"prob": None}, "real", 10) == {"prob": 0.1}
    assert prepare_mutation_params({"prob": None}, "permutation", 10) == {"prob": 0.2}
