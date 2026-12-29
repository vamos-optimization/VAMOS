"""The stable ``vamos.parameter_spaces`` facade and ``vamos.algorithms.config_from_values``.

``config_from_values`` reads a space's own parameter names only, validated against the space, and
builds what the tuning bridge builds from them: for every built-in space, the default values give the
configuration that rule G7 (``check_default_configuration``) runs against the algorithm's ``default()``.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

import vamos
import vamos.parameter_spaces as parameter_spaces
from vamos.algorithms import NSGAIIConfig, config_from_values
from vamos.engine.algorithm.config.defaults import build_default_algorithm_config
from vamos.engine.tuning import grammar
from vamos.engine.tuning.racing.bridge_assignments import config_from_assignment
from vamos.exceptions import ConfigurationError
from vamos.parameter_spaces import (
    ParameterConfiguration,
    ParameterSpaceError,
    builtin_parameter_space,
    builtin_parameter_space_names,
    configuration,
    default_configuration,
)


def test_the_facade_exports_the_grammar_objects_themselves() -> None:
    for name in parameter_spaces.__all__:
        assert getattr(parameter_spaces, name) is getattr(grammar, name), name
    assert vamos.algorithms.config_from_values.__module__ == "vamos.algorithms"


def _expected(name: str, n_obj: int) -> tuple[dict[str, Any], int | None]:
    """What rule G7 built for the space's defaults before this function: the bridge on the default assignment."""
    space = builtin_parameter_space(name)
    reference = build_default_algorithm_config(space.algorithm, pop_size=None, n_var=12, n_obj=n_obj, encoding=space.encoding)
    assert reference is not None
    size = reference.to_dict().get("pop_size")  # ILS, VNS, simulated annealing and tabu search have none
    assignment = grammar.default_assignment(space, pop_size=size or 100, n_obj=n_obj)
    return dict(config_from_assignment(space.variant, assignment).to_dict()), size


@pytest.mark.parametrize("name", builtin_parameter_space_names())
@pytest.mark.parametrize("n_obj", [2, 3])
def test_the_default_values_of_every_builtin_space_give_the_configuration_of_rule_g7(name: str, n_obj: int) -> None:
    expected, size = _expected(name, n_obj)
    space = builtin_parameter_space(name)
    defaults = default_configuration(space)

    from_name = config_from_values(name, defaults.to_values(), n_obj=n_obj, pop_size=size)
    from_space = config_from_values(space, defaults, n_obj=n_obj, pop_size=size)

    assert repr(dict(from_name.to_dict())) == repr(expected)
    assert repr(dict(from_space.to_dict())) == repr(expected)


def test_a_value_reaches_the_configuration_and_runs() -> None:
    values = default_configuration(builtin_parameter_space("nsgaii")).to_values()
    values["sbx_distribution_index"] = 15.0

    config = config_from_values("nsgaii", values, n_obj=2, pop_size=20)

    assert isinstance(config, NSGAIIConfig)
    assert config.to_dict()["crossover"] == ("sbx", {"prob": 0.9, "eta": 15.0})
    result = vamos.optimize("zdt1", algorithm="nsgaii", algorithm_config=config, max_evaluations=100, seed=1)
    assert result.data["evaluations"] == 100


def test_moead_runs_the_largest_population_with_weight_vectors() -> None:
    values = default_configuration(builtin_parameter_space("moead")).to_values()

    # VAMOS 1.6.0: 150 has weight vectors with three objectives, the Riesz s-energy set (136 before);
    # above 5000 without a lattice, the largest population that has them.
    assert config_from_values("moead", values, n_obj=3, pop_size=150).to_dict()["pop_size"] == 150
    assert config_from_values("moead", values, n_obj=3, pop_size=5001).to_dict()["pop_size"] == 5000
    assert config_from_values("moead", values, pop_size=150).to_dict()["pop_size"] == 150
    assert config_from_values("moead", values).to_dict()["pop_size"] == 100


def test_rvea_runs_its_population_with_the_lattice_or_the_riesz_set() -> None:
    values = default_configuration(builtin_parameter_space("rvea")).to_values()

    # VAMOS 1.6.0: the lattice of exactly pop_size, or else the Riesz s-energy set (136 before).
    lattice = config_from_values("rvea", values, n_obj=3, pop_size=91).to_dict()
    assert (lattice["pop_size"], lattice["n_partitions"], lattice.get("reference_vectors")) == (91, 12, None)
    riesz = config_from_values("rvea", values, n_obj=3, pop_size=150).to_dict()
    assert riesz["pop_size"] == 150
    assert riesz["reference_vectors"] == {"path": None, "divisions": None, "method": "riesz_energy", "seed": 0}


def _defaults(name: str = "nsgaii") -> dict[str, Any]:
    return dict(default_configuration(builtin_parameter_space(name)).to_values())


@pytest.mark.parametrize(
    ("change", "match"),
    [
        ({"crossover_eta": 20.0}, r"not parameters of 'nsgaii': \['crossover_eta'\]"),  # an earlier name the bridge reads
        ({"pop_size": 40}, r"not parameters of 'nsgaii': \['pop_size'\]"),  # a run setting, given as a keyword
        ({"crossover_alpha": 0.5}, r"inactive for the values given: \['crossover_alpha'\]"),  # BLX-alpha's, not SBX's
        ({"sbx_distribution_index": 1000.0}, "outside the domain"),
        ({"crossover": "no-such-crossover"}, "outside the domain"),
    ],
)
def test_values_that_are_not_a_configuration_of_the_space_are_rejected(change: dict[str, Any], match: str) -> None:
    with pytest.raises(ParameterSpaceError, match=match) as raised:
        config_from_values("nsgaii", {**_defaults(), **change}, n_obj=2)
    assert raised.value.rule == "configuration"
    assert isinstance(raised.value, ValueError)


def test_a_missing_active_parameter_is_rejected() -> None:
    values = _defaults()
    del values["sbx_distribution_index"]
    with pytest.raises(ParameterSpaceError, match="the parameter is active and has no value"):
        config_from_values("nsgaii", values)


def test_a_configuration_of_another_space_is_rejected() -> None:
    other = default_configuration(builtin_parameter_space("spea2"))
    with pytest.raises(ParameterSpaceError, match="the configuration is of"):
        config_from_values("nsgaii", other)
    # The space's identity is its content: a configuration of a modified space does not pass either.
    space = builtin_parameter_space("nsgaii")
    narrower = space.without_values("crossover", ["blx_alpha"])
    with pytest.raises(ParameterSpaceError, match="the configuration is of"):
        config_from_values(space, default_configuration(narrower))
    assert isinstance(default_configuration(space), ParameterConfiguration)


@pytest.mark.parametrize("keyword", ["n_obj", "pop_size"])
@pytest.mark.parametrize("value", [0, -3, 2.5, True])
def test_the_run_settings_must_be_positive_integers(keyword: str, value: object) -> None:
    with pytest.raises(ConfigurationError, match=keyword):
        config_from_values("nsgaii", _defaults(), **{keyword: value})  # type: ignore[arg-type]


def test_a_space_that_names_a_run_setting_cannot_also_take_it_as_a_keyword() -> None:
    document = grammar.parameter_space_document(builtin_parameter_space("nsgaii"))
    document["name"] = "nsgaii_with_population"
    document["parameters"]["pop_size"] = {"type": "int", "default": 100, "range": [10, 200]}
    space = grammar.parameter_space_from_document(document)
    values = {**_defaults(), "pop_size": 60}

    assert config_from_values(space, values).to_dict()["pop_size"] == 60
    with pytest.raises(ConfigurationError, match="both a parameter"):
        config_from_values(space, values, pop_size=40)


def test_an_unknown_builtin_space_raises_key_error() -> None:
    with pytest.raises(KeyError, match="No built-in parameter space"):
        config_from_values("no_such_space", {})


def test_configuration_checks_like_config_from_values() -> None:
    space = builtin_parameter_space("nsgaii")
    built = configuration(space, _defaults())

    assert built == default_configuration(space)
    assert np.isclose(float(dict(built.values)["crossover_probability"]), 0.9)
