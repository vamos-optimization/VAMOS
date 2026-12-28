"""A configuration refuses the operator, or the option of an operator, that no run takes, and says which ones there are."""

from __future__ import annotations

import dataclasses
import inspect
from typing import Any, get_args

import numpy as np
import pytest

import vamos
from vamos import algorithms
from vamos.algorithms import GAConfig, MOEADConfig, NSGAIIConfig, SMPSOConfig, available_crossover_methods, available_mutation_methods
from vamos.engine.algorithm._block_config import configure_algorithm
from vamos.engine.algorithm.config.types import CrossoverName, MutationName
from vamos.engine.operators.impl.registry import get_operator_registry
from vamos.engine.operators.policies.operator_names import OTHER_NAMES, OTHER_OPTIONS, REPAIR_METHODS
from vamos.exceptions import ConfigurationError
from vamos.foundation.problem.registry import make_problem_selection

ENCODINGS = ("real", "binary", "integer", "permutation", "mixed")
METHODS = {"crossover": available_crossover_methods, "mutation": available_mutation_methods}
CONFIGS = {
    name: config
    for name in dir(algorithms)
    if name.endswith("Config") and dataclasses.is_dataclass(config := getattr(algorithms, name)) and hasattr(config, "default")
}


def _fields(config: Any) -> set[str]:
    return {field.name for field in dataclasses.fields(config)}


# Every built-in configuration with each kind of operator that it has.
OPERATORS = [(name, kind) for name, config in CONFIGS.items() for kind in ("crossover", "mutation", "repair") if kind in _fields(config)]


def _with(config: Any, **changes: object) -> Any:
    """The default configuration of the class with these fields."""
    accepted = inspect.signature(config.default).parameters
    return dataclasses.replace(config.default(**{"pop_size": 20} if "pop_size" in accepted else {}), **changes)


def _message(build: Any) -> str:
    with pytest.raises(ConfigurationError) as caught:
        build()
    return str(caught.value)


def test_an_unknown_crossover_offers_only_crossovers() -> None:
    message = _message(lambda: NSGAIIConfig.builder().crossover("simulated_binary").mutation("pm").build())
    assert "Unknown crossover 'simulated_binary'. Did you mean 'sbx'?" in message
    listed = set(message.partition("Crossovers")[2].replace(",", " ").replace(".", " ").split())
    for encoding in ENCODINGS:
        assert set(available_crossover_methods(encoding)) <= listed
    # Of the names it lists, none is only that of a mutation or of a repair.
    crossovers = {name for encoding in ENCODINGS for name in available_crossover_methods(encoding)}
    mutations = {name for encoding in ENCODINGS for name in available_mutation_methods(encoding)}
    assert not listed & ((mutations | set(REPAIR_METHODS)) - crossovers)


@pytest.mark.parametrize(("name", "kind"), OPERATORS)
def test_every_configuration_refuses_an_unknown_operator(name: str, kind: str) -> None:
    config = CONFIGS[name]
    if name in ("PPSConfig", "ToPConfig") and kind == "crossover":
        pytest.skip("its crossover is always 'de'")
    message = _message(lambda: _with(config, **{kind: ("no_such_operator", {})}))
    assert f"Unknown {kind} 'no_such_operator'" in message
    values = _with(config).to_dict() | {kind: ["no_such_operator", {}]}
    assert _message(lambda: config.from_dict(values)) == message


@pytest.mark.parametrize(
    ("kind", "given", "expected"),
    [
        # pymoo's classes, and the names of its earlier factory.
        ("crossover", "SimulatedBinaryCrossover", "sbx"),
        ("crossover", "real_sbx", "sbx"),
        ("crossover", "int_sbx", "sbx"),
        ("crossover", "HalfUniformCrossover", "hux"),
        ("crossover", "bin_ux", "uniform"),
        ("crossover", "OrderCrossover", "order"),
        ("crossover", "perm_erx", "erx"),
        ("crossover", "ParentCentricCrossover", "pcx"),
        ("crossover", "DEX", "de"),
        ("mutation", "PolynomialMutation", "polynomial"),
        ("mutation", "polynomial_mutation", "polynomial"),
        ("mutation", "BFM", "bitflip"),
        ("mutation", "GM", "gaussian"),
        ("mutation", "perm_inv", "inversion"),
        ("repair", "BounceBackOutOfBoundsRepair", "reflect"),
        ("repair", "ToBoundOutOfBoundsRepair", "clip"),
        ("repair", "RoundingRepair", "round"),
        # jMetal's classes and the values of its configurable algorithms.
        ("crossover", "SBXCrossover", "sbx"),
        ("crossover", "IntegerSBXCrossover", "sbx"),
        ("crossover", "BLXAlphaCrossover", "blx_alpha"),
        ("crossover", "wholeArithmetic", "whole_arithmetic"),
        ("crossover", "fuzzyRecombination", "fuzzy"),
        ("crossover", "UnimodalNormalDistributionCrossover", "undx"),
        ("crossover", "differentialEvolutionCrossover", "de"),
        ("crossover", "edgeRecombination", "edge_recombination"),
        ("mutation", "linkedPolynomial", "linked_polynomial"),
        ("mutation", "BitFlipMutation", "bitflip"),
        ("mutation", "PermutationSwapMutation", "swap"),
        ("mutation", "SimpleRandomMutation", "uniform_reset"),
        ("repair", "bounds", "clip"),
        # Misspelt names.
        ("crossover", "blx_alfa", "blx_alpha"),
        ("mutation", "polinomial", "polynomial"),
        ("repair", "clipp", "clip"),
    ],
)
def test_the_name_of_another_library_is_a_suggestion_and_not_an_alias(kind: str, given: str, expected: str) -> None:
    message = _message(lambda: _with(NSGAIIConfig, **{kind: (given, {})}))
    assert f"Unknown {kind} '{given}'. Did you mean '{expected}'?" in message


def test_every_name_of_another_library_leads_to_an_operator() -> None:
    names = {kind: {name for encoding in ENCODINGS for name in METHODS[kind](encoding)} for kind in METHODS}
    names["repair"] = set(REPAIR_METHODS)
    for kind, others in OTHER_NAMES.items():
        for other, name in others.items():
            assert name in names[kind] and other not in names[kind], (kind, other)


@pytest.mark.parametrize(
    ("kind", "given", "actual"),
    [
        ("crossover", "polynomial", "a mutation"),
        ("crossover", "PolynomialMutation", "a mutation"),
        ("crossover", "clip", "a repair"),
        ("mutation", "sbx", "a crossover"),
        ("mutation", "reflect", "a repair"),
        ("repair", "bitflip", "a mutation"),
    ],
)
def test_an_operator_of_another_kind_says_what_it_is(kind: str, given: str, actual: str) -> None:
    message = _message(lambda: _with(NSGAIIConfig, **{kind: (given, {})}))
    assert f"'{given}'" in message and f"it is {actual}" in message
    assert f"{kind.capitalize()}s" in message


def test_the_names_that_an_editor_completes_are_the_operators_that_run() -> None:
    for kind, names in (("crossover", CrossoverName), ("mutation", MutationName)):
        assert set(get_args(names)) == {name for encoding in ENCODINGS for name in METHODS[kind](encoding)}
        assert NSGAIIConfig.available_operators(kind) == {kind: sorted(get_args(names))}  # type: ignore[arg-type]
    assert NSGAIIConfig.available_operators("repair") == {"repair": sorted(REPAIR_METHODS)}


def test_an_unknown_option_fails_when_the_configuration_is_built() -> None:
    message = _message(lambda: NSGAIIConfig.builder().crossover("sbx", prob=0.9, eta_c=15).mutation("pm").build())
    assert (
        message
        == "Unsupported sbx crossover options: eta_c; it takes prob, eta, prob_var (real) or prob, eta (integer). Did you mean 'eta'?"
    )


@pytest.mark.parametrize(("name", "kind"), OPERATORS)
def test_every_configuration_refuses_an_unknown_option(name: str, kind: str) -> None:
    config = CONFIGS[name]
    pair = getattr(_with(config), kind)
    method = "clip" if kind == "repair" else pair[0]
    message = _message(lambda: _with(config, **{kind: (method, {"no_such_option": 1})}))
    assert f"Unsupported {method} {kind} options: no_such_option; it takes" in message
    values = _with(config).to_dict() | {kind: [method, {"no_such_option": 1}]}
    assert _message(lambda: config.from_dict(values)) == message


@pytest.mark.parametrize(
    ("kind", "method", "given", "expected"),
    [
        ("crossover", "sbx", "distribution_index", "eta"),
        ("crossover", "sbx", "distributionIndex", "eta"),
        ("crossover", "sbx", "probability", "prob"),
        ("crossover", "sbx", "crossover_probability", "prob"),
        ("crossover", "de", "cr", "CR"),
        ("crossover", "hux", "prob_hux", "prob"),
        ("mutation", "pm", "eta_m", "eta"),
        ("mutation", "pm", "mutationProbability", "prob"),
        ("mutation", "bitflip", "prob_var", "prob"),
        ("mutation", "gaussian", "sigmaa", "sigma"),
    ],
)
def test_the_option_of_another_library_is_a_suggestion(kind: str, method: str, given: str, expected: str) -> None:
    message = _message(lambda: _with(NSGAIIConfig, **{kind: (method, {given: 0.5})}))
    assert f"options: {given};" in message and message.endswith(f"Did you mean '{expected}'?")


def test_the_probability_per_variable_of_a_crossover_is_not_its_probability() -> None:
    message = _message(lambda: _with(NSGAIIConfig, crossover=("hux", {"prob_var": 0.5})))
    assert message == "Unsupported hux crossover options: prob_var; it takes prob."


def test_every_option_of_another_library_leads_to_an_option() -> None:
    assert set(OTHER_OPTIONS.values()) == {"prob", "eta"}


def test_an_algorithm_with_its_own_operators_says_their_options() -> None:
    assert "it takes cr, f, scheme, base, CR, F." in _message(lambda: _with(MOEADConfig, crossover=("de", {"factor": 0.5})))
    for name in ("de", "differential", "differential_evolution"):
        _with(MOEADConfig, crossover=(name, {"cr": 1.0, "f": 0.5, "scheme": "rand_1_exp"}))
    assert "Unknown crossover 'differential'. Did you mean 'de'?" in _message(lambda: _with(NSGAIIConfig, crossover=("differential", {})))
    for name in ("none", "off", "disabled"):
        assert _with(SMPSOConfig, repair=name).repair == name
    assert "Unknown repair 'none'" in _message(lambda: _with(NSGAIIConfig, repair="none"))


@pytest.mark.parametrize("repair", ["clipp", {"method": "clipp"}, {"name": "clipp"}, ("clipp", {})])
def test_a_repair_is_checked_in_every_form(repair: object) -> None:
    assert "Unknown repair 'clipp'. Did you mean 'clip'?" in _message(lambda: _with(NSGAIIConfig, repair=repair))


def test_a_registered_operator_is_accepted_with_its_options() -> None:
    get_operator_registry().register("_pytest_message_operator", object, override=True)
    for kind in ("crossover", "mutation", "repair"):
        assert _with(NSGAIIConfig, **{kind: ("_pytest_message_operator", {"anything": 1})})


def _block(problem: str, algorithm: str = "nsgaii", **block: object) -> Any:
    return configure_algorithm(algorithm, make_problem_selection(problem).instantiate(), pop_size=20, block=block)


def test_a_configuration_file_knows_the_encoding() -> None:
    """Its message lists the operators of the problem's encoding alone, and the options they take there."""
    message = _message(lambda: _block("zdt1", crossover={"method": "pmx"}))
    assert "Unsupported crossover 'pmx' for real encoding: it is for permutation encoding." in message
    assert message.endswith(f"Crossovers for real encoding: {', '.join(available_crossover_methods('real'))}.")
    message = _message(lambda: _block("tsp6", mutation={"method": "polynomial_mutation"}))
    assert message.endswith(f"Mutations for permutation encoding: {', '.join(available_mutation_methods('permutation'))}.")
    message = _message(lambda: _block("int_alloc", crossover={"method": "sbx", "prob_var": 0.5}))
    assert message == "Unsupported sbx crossover options: prob_var; it takes prob, eta."
    message = _message(lambda: _block("zdt1", repair={"method": "clip", "eta": 3}))
    assert message == "Unsupported clip repair options: eta; it takes none."


@pytest.mark.parametrize("algorithm", ["nsgaii", "smsemoa", "moead", "agemoea"])
def test_a_run_says_which_operators_the_encoding_has(algorithm: str) -> None:
    config = {"nsgaii": "NSGAIIConfig", "smsemoa": "SMSEMOAConfig", "moead": "MOEADConfig", "agemoea": "AGEMOEAConfig"}[algorithm]
    for problem, crossover, encoding in (("zdt1", "pmx", "real"), ("tsp6", "sbx", "permutation"), ("zdt5", "sbx", "binary")):
        with pytest.raises(ConfigurationError) as caught:
            settings = _with(CONFIGS[config], crossover=(crossover, {}))
            vamos.optimize(problem, algorithm=algorithm, algorithm_config=settings, max_evaluations=20, seed=1)
        message = str(caught.value)
        assert f"Unsupported crossover '{crossover}' for {encoding} encoding" in message
        assert f"Crossovers for {encoding} encoding: " in message


@pytest.mark.parametrize("algorithm", ["nsgaii", "smsemoa", "moead"])
def test_a_run_never_writes_out_its_arrays(algorithm: str) -> None:
    """``min_step`` belongs to the integer polynomial mutation: only the run knows that the variables are real."""
    config = {"nsgaii": "NSGAIIConfig", "smsemoa": "SMSEMOAConfig", "moead": "MOEADConfig"}[algorithm]
    settings = _with(CONFIGS[config], mutation=("pm", {"min_step": 1}))
    with pytest.raises(ConfigurationError) as caught:
        vamos.optimize("zdt1", algorithm=algorithm, algorithm_config=settings, max_evaluations=20, seed=1)
    assert str(caught.value) == "Unsupported pm mutation options: min_step; it takes prob, eta."


def test_an_option_without_a_value_keeps_the_default() -> None:
    """An option set to ``None`` was left out before the operator is built, so it is not an error."""
    assert _with(GAConfig, crossover=("sbx", {"prob": 0.9, "eta_c": None}))


def test_the_operators_take_the_options_that_the_messages_list() -> None:
    from vamos.engine.variation.operator_checks import operator_options

    values = {"prob": 0.5, "sigma": 0.2, "epsilon": 1.5, "beta": 1.2, "step": 2, "min_step": 1}
    for encoding, problem in (("real", "zdt1"), ("integer", "int_alloc"), ("binary", "zdt5"), ("permutation", "tsp6")):
        for kind, methods in METHODS.items():
            for method in methods(encoding):
                options = operator_options(kind, method)[encoding]
                assert options[0] == "prob" or method == "de", (method, options)
                settings = _with(NSGAIIConfig, **{kind: (method, {name: values.get(name, 0.5) for name in options})})
                if kind == "crossover":
                    settings = dataclasses.replace(settings, mutation=(available_mutation_methods(encoding)[0], {}))
                else:
                    settings = dataclasses.replace(settings, crossover=(available_crossover_methods(encoding)[0], {}))
                result = vamos.optimize(problem, algorithm="nsgaii", algorithm_config=settings, max_evaluations=40, seed=1)
                assert result.F is not None and np.asarray(result.F).size
