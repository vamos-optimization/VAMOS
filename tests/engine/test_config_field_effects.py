"""The fields of the stable algorithm configurations change the run; VAMOS 2.0 removed those that did not."""

from __future__ import annotations

import copy
import dataclasses
import inspect
import pickle
import warnings

import numpy as np
import pytest

import vamos
from vamos.algorithms import (
    AGEMOEAConfig,
    MOEADConfig,
    NSGAIIConfig,
    NSGAIIIConfig,
    RVEAConfig,
    SMSEMOAConfig,
    SPEA2Config,
)
from vamos.exceptions import ConfigurationError

N_VAR = 10


def _defaults() -> dict[str, object]:
    # Two-objective populations of 20 that every algorithm runs, RVEA's and NSGA-III's lattices included.
    return {
        "nsgaii": NSGAIIConfig.default(pop_size=20, n_var=N_VAR),
        "moead": MOEADConfig.default(pop_size=20, n_var=N_VAR, n_obj=2),
        "nsgaiii": NSGAIIIConfig.default(pop_size=20, n_var=N_VAR, n_obj=2),
        "smsemoa": SMSEMOAConfig.default(pop_size=20, n_var=N_VAR),
        "spea2": SPEA2Config.default(pop_size=20, n_var=N_VAR),
        "agemoea": AGEMOEAConfig.default(pop_size=20, n_var=N_VAR),
        "rvea": RVEAConfig.default(pop_size=20, n_var=N_VAR, n_obj=2),
    }


def _nsgaii():
    return NSGAIIConfig.builder().pop_size(20).crossover("sbx", prob=0.9).mutation("pm", prob=0.1).selection("tournament")


def _final_front(algorithm: str, config: object) -> np.ndarray:
    result = vamos.optimize("zdt1", algorithm=algorithm, algorithm_config=config, max_evaluations=400, seed=3, engine="numpy", n_var=N_VAR)
    return np.asarray(result.F)


@pytest.mark.parametrize("algorithm", ["nsgaii", "moead", "nsgaiii", "smsemoa", "spea2", "agemoea", "rvea"])
def test_mutation_prob_factor_changes_the_run(algorithm: str) -> None:
    # prob = factor / n_var, NSGA-II's and IBEA's rule: 3.0 mutates three genes per child instead of one.
    config = _defaults()[algorithm]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        scaled = dataclasses.replace(config, mutation_prob_factor=3.0)
    baseline = _final_front(algorithm, config)
    changed = _final_front(algorithm, scaled)
    assert baseline.shape != changed.shape or not np.array_equal(baseline, changed)


def _spea2():
    return SPEA2Config.builder().pop_size(20).archive_size(20).crossover("sbx", prob=0.9).mutation("pm", prob=0.1)


REMOVED = [
    ("nsgaii", "replacement_size", 5, "keeps the best pop_size solutions"),
    ("nsgaiii", "pop_size_auto", True, "largest reference-direction lattice"),
    ("nsgaiii", "enforce_ref_dirs", False, "largest reference-direction lattice"),
    ("agemoea", "track_genealogy", True, "records no genealogy"),
    ("rvea", "track_genealogy", True, "records no genealogy"),
    ("spea2", "selection", ["random", {}], "its own binary tournament"),
]


@pytest.mark.parametrize(("algorithm", "field", "value", "reason"), REMOVED)
def test_vamos_2_0_removed_the_fields_without_effect_and_says_why(algorithm: str, field: str, value: object, reason: str) -> None:
    config = _defaults()[algorithm]
    assert field not in config.to_dict()
    with pytest.raises(ConfigurationError, match=rf"VAMOS 2\.0 removed `{field}`: .*{reason}"):
        type(config).from_dict({**config.to_dict(), field: value})
    with pytest.raises(TypeError, match=field):
        dataclasses.replace(config, **{field: value})


@pytest.mark.parametrize(
    ("builder", "method"),
    [
        (NSGAIIConfig.builder, "replacement_size"),
        (NSGAIIIConfig.builder, "pop_size_auto"),
        (NSGAIIIConfig.builder, "enforce_ref_dirs"),
        (SPEA2Config.builder, "selection"),
        (AGEMOEAConfig.builder, "track_genealogy"),
        (RVEAConfig.builder, "track_genealogy"),
    ],
)
def test_the_builders_lose_the_methods_of_the_removed_fields(builder, method: str) -> None:
    with pytest.raises(AttributeError, match=rf"no attribute '{method}'\. VAMOS 2\.0 removed `{method}`: "):
        getattr(builder(), method)


def test_the_builders_say_which_arguments_are_of_optimize() -> None:
    from vamos.engine.algorithm.config.base import _RUN_ARGUMENTS

    assert set(_RUN_ARGUMENTS) < set(inspect.signature(vamos.optimize).parameters)
    for config in _defaults().values():
        builder = type(config).builder()
        for name in _RUN_ARGUMENTS:
            with pytest.raises(AttributeError, match=f"`{name}` is an argument of optimize"):
                getattr(builder, name)


def test_the_builders_copy_and_pickle() -> None:
    builder = _nsgaii()
    for copied in (copy.copy(builder), copy.deepcopy(builder), pickle.loads(pickle.dumps(builder))):
        assert copied.build() == builder.build()
    with pytest.raises(AttributeError, match=r"object has no attribute 'popsize'$") as caught:
        _ = builder.popsize
    # Python reads both to suggest the closest method, pop_size, in the traceback.
    assert (caught.value.name, caught.value.obj) == ("popsize", builder)


def test_no_configuration_warns() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        for config in _defaults().values():
            type(config).from_dict(config.to_dict())
        _spea2().build()
        NSGAIIIConfig.default(pop_size=100)
        for builder in (_nsgaii().steady_state(), _nsgaii().offspring_size(1)):
            NSGAIIConfig.from_dict(builder.build().to_dict())


def test_nsgaiii_default_population_keeps_its_size_without_warning() -> None:
    # The largest lattice that fits in 100 individuals has 91 directions, and NSGA-III runs N >= H.
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        config = NSGAIIIConfig.default(pop_size=100)
        result = vamos.optimize("dtlz2", algorithm="nsgaiii", pop_size=100, max_evaluations=200, seed=1, engine="numpy")
    assert config.pop_size == 100
    assert np.asarray(result.data["population"]["F"]).shape[0] == 100
