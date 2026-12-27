"""Misspelt options and names: every one raises instead of running with the default."""

from __future__ import annotations

import dataclasses
from typing import Any

import numpy as np
import pytest

from vamos import algorithms
from vamos.algorithms import MOEADConfig, SMPSOConfig, SMSEMOAConfig
from vamos.engine.algorithm.components.population import initialize_population
from vamos.engine.algorithm.moead.aggregation import resolve_aggregation
from vamos.engine.algorithm.smpso import build_mutation_operator as build_smpso_mutation
from vamos.engine.algorithm.smsemoa.helpers import initialize_reference_point
from vamos.engine.operators.policies.moead import build_variation_operators as build_moead_operators
from vamos.exceptions import ConfigurationError

CONFIGS = [
    config
    for name in dir(algorithms)
    if name.endswith("Config") and hasattr(config := getattr(algorithms, name), "default") and "initializer" in config.__dataclass_fields__
]
AGGREGATIONS = ["tchebycheff", "weighted_sum", "pbi", "modified_tchebycheff", "augmented_tchebycheff", "inverted_pbi"]


def _moead(**fields: Any) -> MOEADConfig:
    return dataclasses.replace(MOEADConfig.default(pop_size=20, n_var=10), **fields)


@pytest.mark.parametrize("name", AGGREGATIONS)
def test_an_aggregation_rejects_a_parameter_that_it_does_not_take(name: str) -> None:
    with pytest.raises(ConfigurationError, match=f"aggregation '{name}' takes .*; got 'tetha'"):
        _moead(aggregation=(name, {"tetha": 50.0}))


@pytest.mark.parametrize("value", [-5.0, float("nan"), float("inf"), None, "50", True])
@pytest.mark.parametrize(("name", "key"), [("pbi", "theta"), ("modified_tchebycheff", "rho")])
def test_an_aggregation_checks_its_parameter(name: str, key: str, value: object) -> None:
    with pytest.raises(ConfigurationError, match=f"aggregation '{name}' parameter {key} must be finite and >= 0"):
        _moead(aggregation=(name, {key: value}))


@pytest.mark.parametrize("value", [50, 50.0, np.int64(50), np.float32(50)])
def test_an_aggregation_takes_any_number(value: object) -> None:
    assert resolve_aggregation("pbi", {"theta": value}).theta == 50.0
    assert resolve_aggregation("modified_tchebycheff", {"rho": value}).rho == 50.0
    assert resolve_aggregation("pbi", {"normalize": True, "epsilon": value}).epsilon == 50.0


@pytest.mark.parametrize("name", ["de", "DE", "differential_evolution"])
def test_moead_rejects_an_option_that_its_de_crossover_does_not_take(name: str) -> None:
    with pytest.raises(ConfigurationError, match="Unsupported .* crossover options: factor; it takes .*f"):
        _moead(crossover=(name, {"cr": 1.0, "factor": 0.9}))


@pytest.mark.parametrize("value", [-0.5, float("nan"), "0.5"])
@pytest.mark.parametrize("key", ["f", "F"])
def test_moead_checks_the_scale_factor_of_its_de_crossover(key: str, value: object) -> None:
    with pytest.raises(ConfigurationError, match=f"crossover 'de' parameter {key} must be finite and >= 0"):
        _moead(crossover=("de", {key: value}))


@pytest.mark.parametrize("name", ["pm", "polynomial"])
def test_smpso_rejects_an_option_that_its_mutation_does_not_take(name: str) -> None:
    base = SMPSOConfig.default(pop_size=20, n_var=10)
    with pytest.raises(ConfigurationError, match=f"Unsupported {name} mutation options: etta; it takes .*eta"):
        dataclasses.replace(base, mutation=(name, {"prob": 0.1, "etta": 5.0}))
    for params in ({"prob": "1/n", "eta": 5.0}, {"prob_factor": 2.0}, {"mutation_prob_factor": 2.0}, {}):
        dataclasses.replace(base, mutation=(name, params))


@pytest.mark.parametrize("config", CONFIGS, ids=lambda config: config.__name__)
@pytest.mark.parametrize(
    ("initializer", "message"),
    [
        ({"type": "nosuch"}, "Unknown initializer 'nosuch'"),
        ({"type": "lsh"}, "Unknown initializer 'lsh'.*Did you mean 'lhs'"),
        ({"type": "scatter", "base_sise": 5}, "Unsupported scatter initializer options: base_sise; it takes base_size"),
        ({"type": "lhs", "scramble": True}, "Unsupported lhs initializer options: scramble; it takes none"),
        ({"typ": "lhs"}, "Unsupported random initializer options: typ"),
        ({"type": "scatter", "base_size": 0}, "base_size must be a positive integer"),
        ({"type": "sobol", "scramble": "no"}, "scramble must be True or False"),
        ({"type": "custom"}, "callable 'fn'"),
        ("lhs", "initializer must be"),
    ],
)
def test_a_configuration_checks_its_initializer(config: Any, initializer: object, message: str) -> None:
    base = config.default(pop_size=20) if "pop_size" in config.__dataclass_fields__ else config.default()
    with pytest.raises(ConfigurationError, match=message):
        dataclasses.replace(base, initializer=initializer)


@pytest.mark.parametrize(
    "initializer",
    [None, {}, {"type": "random"}, {"type": " LHS "}, {"type": "scatter", "base_size": 5}, {"type": "halton", "scramble": False}],
)
def test_a_valid_initializer_builds_a_population(initializer: Any) -> None:
    _moead(initializer=initializer)
    args = (20, 3, np.zeros(3), np.ones(3), "real")
    X = initialize_population(*args, np.random.default_rng(1), initializer=initializer)
    name = str((initializer or {}).get("type", "random")).strip().lower()
    random = initialize_population(*args, np.random.default_rng(1))
    assert X.shape == (20, 3) and np.array_equal(X, random) == (name == "random")


@pytest.mark.parametrize(
    ("reference", "message"),
    [
        ({"ofset": 0.1}, "Unsupported reference_point options: ofset; it takes vector, offset, adaptive, rule"),
        ({"offset": -0.1}, "offset must be finite and >= 0"),
        ({"offset": "far"}, "offset must be finite and >= 0"),
        ({"adaptive": "no"}, "adaptive must be True or False"),
        ({"rule": "jmetal", "offset": 0.5}, "takes no vector, offset or adaptive=False"),
        ({"rule": "jmteal"}, "rule must be"),
    ],
)
def test_smsemoa_checks_its_reference_point(reference: Any, message: str) -> None:
    with pytest.raises(ConfigurationError, match=message):
        dataclasses.replace(SMSEMOAConfig.default(pop_size=20, n_var=10), reference_point=reference)


@pytest.mark.parametrize("offset", [2, np.int64(2), np.float32(2)])
def test_smsemoa_takes_any_number_as_offset(offset: object) -> None:
    dataclasses.replace(SMSEMOAConfig.default(pop_size=20, n_var=10), reference_point={"offset": offset})
    reference, value, _ = initialize_reference_point(np.array([[0.0, 1.0], [1.0, 0.0]]), {"offset": offset})
    assert value == 2.0 and np.allclose(reference, 3.0)


def test_the_operators_check_their_options_without_a_configuration() -> None:
    """A dictionary of settings reaches the operators without passing by a configuration."""
    bounds = (np.zeros(4), np.ones(4))
    with pytest.raises(ConfigurationError, match="crossover options: factor"):
        build_moead_operators({"crossover": ("de", {"factor": 0.9}), "mutation": ("pm", {})}, "real", 4, *bounds, np.random.default_rng(0))
    with pytest.raises(ConfigurationError, match="mutation options: etta"):
        build_smpso_mutation({"mutation": ("pm", {"etta": 5.0})}, "real", 4, *bounds)
    with pytest.raises(ConfigurationError, match="Unknown initializer 'nosuch'"):
        initialize_population(20, 4, *bounds, "real", np.random.default_rng(0), initializer={"type": "nosuch"})
    with pytest.raises(ConfigurationError, match="reference_point options: ofset"):
        initialize_reference_point(np.eye(2), {"ofset": 0.1})
