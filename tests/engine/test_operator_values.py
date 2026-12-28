"""Values that an operator cannot use: every one raises instead of running as another value."""

from __future__ import annotations

import dataclasses
from typing import Any

import numpy as np
import pytest

from vamos.algorithms import MOEADConfig, NSGAIIConfig
from vamos.engine.algorithm.smpso import build_mutation_operator as build_smpso_mutation
from vamos.engine.operators.impl import real
from vamos.engine.operators.impl._mixed_spec import resolve_probability
from vamos.engine.operators.impl.mixed import mixed_crossover, mixed_mutation
from vamos.engine.operators.policies.moead import build_variation_operators as build_moead_operators
from vamos.engine.variation import VariationPipeline
from vamos.exceptions import ConfigurationError
from vamos.foundation.checks import check_finite

NAN, INF = float("nan"), float("inf")
BOUNDS = {"lower": np.zeros(4), "upper": np.ones(4)}
# Valid and impossible values of each kind of number.
FRACTION = ((0.0, 0.5, 1, np.float32(1.0)), (NAN, INF, -0.1, 1.1, "0.5", True))
NOT_NEGATIVE = ((0.0, 0.5, 3, np.int64(3)), (NAN, INF, -0.1, "0.5", True))
POSITIVE = ((0.5, 3, np.float32(3.0)), (NAN, INF, -0.1, 0.0, "0.5", True))
ANY = ((-0.5, 0.0, 3), (NAN, INF, "0.5", True))
COUNT = ((1, 3, np.int64(3)), (NAN, INF, -1, 0, 1.5, "1", True))

REAL = {
    ("SBXCrossover", "prob_var"): FRACTION,
    ("BLXAlphaCrossover", "alpha"): NOT_NEGATIVE,
    ("BLXAlphaBetaCrossover", "alpha"): NOT_NEGATIVE,
    ("BLXAlphaBetaCrossover", "beta"): NOT_NEGATIVE,
    ("WholeArithmeticCrossover", "alpha"): FRACTION,
    ("LaplaceCrossover", "a"): ANY,
    ("LaplaceCrossover", "b"): NOT_NEGATIVE,
    ("FuzzyCrossover", "d"): NOT_NEGATIVE,
    ("DifferentialCrossover", "F"): NOT_NEGATIVE,
    ("DEMatingCrossover", "F"): NOT_NEGATIVE,
    ("PCXCrossover", "sigma_eta"): NOT_NEGATIVE,
    ("PCXCrossover", "sigma_zeta"): NOT_NEGATIVE,
    ("UNDXCrossover", "zeta"): NOT_NEGATIVE,
    ("SPXCrossover", "epsilon"): NOT_NEGATIVE,
    ("GaussianMutation", "sigma"): NOT_NEGATIVE,
    ("NonUniformMutation", "perturbation"): NOT_NEGATIVE,
    ("UniformMutation", "perturb"): FRACTION,
    ("CauchyMutation", "gamma"): NOT_NEGATIVE,
    ("LevyFlightMutation", "beta"): ((0.5, 1.5, 2), (NAN, INF, -0.5, 0.0, 2.1, 5.0, "1.5", True)),
    ("LevyFlightMutation", "scale"): NOT_NEGATIVE,
    ("PowerLawMutation", "index"): POSITIVE,
}
DISCRETE = {
    ("integer", "crossover", "sbx", "eta"): NOT_NEGATIVE,
    ("integer", "mutation", "pm", "eta"): NOT_NEGATIVE,
    ("integer", "mutation", "creep", "step"): COUNT,
    ("integer", "mutation", "gaussian", "sigma"): NOT_NEGATIVE,
    ("mixed", "crossover", "mixed", "perm_crossover_prob"): FRACTION,
    ("mixed", "crossover", "mixed", "real_crossover_prob"): FRACTION,
    ("mixed", "crossover", "mixed", "int_crossover_prob"): FRACTION,
    ("mixed", "crossover", "mixed", "cat_crossover_prob"): FRACTION,
    ("mixed", "crossover", "mixed", "int_crossover_eta"): NOT_NEGATIVE,
    ("mixed", "mutation", "mixed", "perm_mutation_prob"): FRACTION,
    ("mixed", "mutation", "mixed", "real_mutation_prob"): FRACTION,
    ("mixed", "mutation", "mixed", "int_mutation_prob"): FRACTION,
    ("mixed", "mutation", "mixed", "cat_mutation_prob"): FRACTION,
    ("mixed", "mutation", "mixed", "real_mutation_sigma"): NOT_NEGATIVE,
    ("mixed", "mutation", "mixed", "real_mutation_sigma_factor"): NOT_NEGATIVE,
    ("mixed", "mutation", "mixed", "real_mutation_eta"): POSITIVE,
    ("mixed", "mutation", "mixed", "int_mutation_eta"): POSITIVE,
    ("mixed", "mutation", "mixed", "int_mutation_step"): COUNT,
}


def _cases(table: dict[Any, tuple[tuple[Any, ...], tuple[Any, ...]]], which: int) -> list[Any]:
    return [pytest.param(*key, value, id=f"{'-'.join(key)}-{value!r}") for key, values in table.items() for value in values[which]]


def _real(name: str, option: str, value: object) -> Any:
    required = {"prob_mutation": 0.5} if name.endswith("Mutation") else {}
    return getattr(real, name)(**required, **BOUNDS, **{option: value})


@pytest.mark.parametrize(("name", "option", "value"), _cases(REAL, 1))
def test_a_real_operator_rejects_an_impossible_value(name: str, option: str, value: object) -> None:
    with pytest.raises(ConfigurationError, match=rf"{name} {option} must be .*; got "):
        _real(name, option, value)


@pytest.mark.parametrize(("name", "option", "value"), _cases(REAL, 0))
def test_a_real_operator_takes_the_whole_domain(name: str, option: str, value: Any) -> None:
    operator = _real(name, option, value)
    assert float(getattr(operator, option)) == float(value)
    parents = np.random.default_rng(0).random((6, 4) if name.endswith("Mutation") or name == "DifferentialCrossover" else (2, 3, 4))
    if parents.ndim == 3 and name not in {"DEMatingCrossover", "PCXCrossover", "UNDXCrossover", "SPXCrossover"}:
        parents = parents[:, :2]
    assert np.isfinite(operator(parents, np.random.default_rng(1))).all()


def test_the_gaussian_mutation_checks_every_sigma() -> None:
    _real("GaussianMutation", "sigma", [0.1, 0.0, 0.2, 0.3])
    for wrong in ([0.1, NAN, 0.2, 0.3], [0.1, -0.1, 0.2, 0.3], [0.1, INF, 0.2, 0.3]):
        with pytest.raises(ConfigurationError, match="GaussianMutation sigma must be finite and >= 0; got "):
            _real("GaussianMutation", "sigma", wrong)
    with pytest.raises(ValueError, match="scalar or 1-D"):
        _real("GaussianMutation", "sigma", [[0.1]])


class _Problem:
    n_var, n_obj = 5, 2
    mixed_spec = {
        "perm_idx": np.array([], dtype=int),
        "real_idx": np.array([0, 1]),
        "int_idx": np.array([2, 3]),
        "cat_idx": np.array([4]),
        "real_lower": np.zeros(2),
        "real_upper": np.ones(2),
        "int_lower": np.array([0, 0]),
        "int_upper": np.array([5, 5]),
        "cat_cardinality": np.array([3]),
    }


def _pipeline(encoding: str, crossover: Any, mutation: Any) -> None:
    VariationPipeline(
        encoding=encoding,
        cross_method=crossover[0],
        cross_params=crossover[1],
        mut_method=mutation[0],
        mut_params=mutation[1],
        xl=np.zeros(5),
        xu=np.full(5, 5.0),
        workspace=None,
        problem=_Problem(),
    )


def _discrete_builder(encoding: str, crossover: Any, mutation: Any) -> None:
    config = {"crossover": crossover, "mutation": mutation}
    build_moead_operators(config, encoding, 5, np.zeros(5), np.full(5, 5.0), np.random.default_rng(0), mixed_spec=_Problem.mixed_spec)


def _build(build: Any, encoding: str, kind: str, name: str, params: dict[str, Any]) -> None:
    pairs = {"crossover": ("uniform", {"prob": 0.5}), "mutation": ("reset", {"prob": 0.5})}
    if encoding == "mixed":
        pairs = {"crossover": ("mixed", {"prob": 0.5}), "mutation": ("mixed", {"prob": 0.5})}
    pairs[kind] = (name, {"prob": 0.5, **params})
    build(encoding, pairs["crossover"], pairs["mutation"])


@pytest.mark.parametrize("build", [_pipeline, _discrete_builder])
@pytest.mark.parametrize(("encoding", "kind", "name", "option", "value"), _cases(DISCRETE, 1))
def test_a_discrete_operator_rejects_an_impossible_value(
    build: Any, encoding: str, kind: str, name: str, option: str, value: object
) -> None:
    with pytest.raises(ConfigurationError, match=rf"{name} {kind} {option} must be .*; got "):
        _build(build, encoding, kind, name, {option: value})


@pytest.mark.parametrize("build", [_pipeline, _discrete_builder])
@pytest.mark.parametrize(("encoding", "kind", "name", "option", "value"), _cases(DISCRETE, 0))
def test_a_discrete_operator_takes_the_whole_domain(build: Any, encoding: str, kind: str, name: str, option: str, value: object) -> None:
    _build(build, encoding, kind, name, {option: value})


def test_the_mixed_mutation_takes_one_sigma_per_variable() -> None:
    _build(_pipeline, "mixed", "mutation", "mixed", {"real_mutation_sigma": [0.1, 0.2]})
    _build(_pipeline, "mixed", "mutation", "mixed", {"real_mutation_sigma": None})
    with pytest.raises(ConfigurationError, match="real_mutation_sigma must be finite"):
        _build(_pipeline, "mixed", "mutation", "mixed", {"real_mutation_sigma": [0.1, NAN]})


@pytest.mark.parametrize("value", [NAN, -0.1, 1.1, 7, "1/n", None])
def test_a_problem_s_segment_probability_must_be_a_probability(value: object) -> None:
    """A problem can put the settings in its ``mixed_spec``, which no configuration checks."""
    X = np.array([[0.5, 0.5, 1, 1, 1], [0.1, 0.9, 2, 3, 0]])
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError, match=r"'real_mutation_prob' must be a real number in \[0,1\]"):
        mixed_mutation(X.copy(), 0.5, {**_Problem.mixed_spec, "real_mutation_prob": value}, rng)
    with pytest.raises(ValueError, match=r"'int_crossover_prob' must be a real number in \[0,1\]"):
        mixed_crossover(X.copy(), 0.5, {**_Problem.mixed_spec, "int_crossover_prob": value}, rng)


def test_a_segment_without_probability_takes_the_operator_s() -> None:
    assert resolve_probability({}, "real_mutation_prob", 0.3) == 0.3
    assert [resolve_probability({"p": value}, "p", 0.3) for value in (0, 1, 0.25)] == [0.0, 1.0, 0.25]


def test_smpso_checks_the_values_of_its_mixed_mutation() -> None:
    bounds = (np.zeros(5), np.full(5, 5.0))
    with pytest.raises(ConfigurationError, match="mixed mutation int_mutation_step must be a positive integer; got 0"):
        build_smpso_mutation({"mutation": ("mixed", {"int_mutation_step": 0})}, "mixed", 5, *bounds, problem=_Problem())  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("config", "problem", "changes", "message"),
    [
        (NSGAIIConfig, "zdt1", {"crossover": ("blx_alpha", {"alpha": -1.0})}, "alpha must be finite and >= 0; got -1.0"),
        (NSGAIIConfig, "zdt1", {"mutation": ("uniform", {"perturb": 2.0})}, r"perturb must be in \[0, 1\]; got 2.0"),
        (MOEADConfig, "zdt1", {"crossover": ("sbx", {"prob_var": NAN})}, r"prob_var must be in \[0, 1\]; got nan"),
        (MOEADConfig, "zdt1", {"mutation": ("levy_flight", {"beta": 5.0})}, r"beta must be in \(0, 2\]; got 5.0"),
    ],
)
def test_a_run_reports_the_impossible_value(config: Any, problem: str, changes: dict[str, Any], message: str) -> None:
    from vamos import optimize

    algorithm = config.__name__.removesuffix("Config").lower()
    configuration = dataclasses.replace(config.default(pop_size=12, n_var=30), **changes)
    with pytest.raises(ConfigurationError, match=message):
        optimize(problem, algorithm=algorithm, algorithm_config=configuration, max_evaluations=24, seed=1, engine="numpy")


@pytest.mark.parametrize(
    ("bounds", "domain"),
    [
        ({"minimum": 0.0}, "finite and >= 0"),
        ({"minimum": 0.0, "strict": True}, "finite and > 0"),
        ({"minimum": 0.0, "maximum": 1.0}, r"in \[0, 1\]"),
        ({"minimum": 0.0, "maximum": 2.0, "strict": True}, r"in \(0, 2\]"),
        ({"minimum": -INF}, "finite"),
    ],
)
def test_the_message_states_the_domain(bounds: dict[str, Any], domain: str) -> None:
    with pytest.raises(ConfigurationError, match=f"x must be {domain}; got nan"):
        check_finite("x", NAN, **bounds)
