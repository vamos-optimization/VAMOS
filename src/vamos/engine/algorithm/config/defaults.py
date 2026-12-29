"""Default config builders for built-in algorithms."""

from __future__ import annotations

import inspect
from collections.abc import Callable
from dataclasses import fields, replace
from typing import Any, cast

from vamos.engine.algorithm.catalog import ALGORITHM_MAX_OBJECTIVES

from .agemoea import AGEMOEAConfig
from .base import ResultMode
from .ccmo import CCMOConfig
from .cmaes import CMAESConfig
from .cmoeams import CMOEAMSConfig
from .cro import CROConfig
from .crosl import CROSLConfig
from .ctaea import CTAEAConfig
from .de import DEConfig
from .ga import GAConfig
from .gde3 import GDE3Config
from .generic import GenericAlgorithmConfig
from .ibea import IBEAConfig
from .ils import ILSConfig
from .moead import MOEADConfig
from .nsgaii import NSGAIIConfig
from .nsgaiii import NSGAIIIConfig
from .paes import PAESConfig
from .pesa2 import PESA2Config
from .pps import PPSConfig
from .pso import PSOConfig
from .rvea import RVEAConfig
from .sa import SAConfig
from .shade import LSHADEConfig, SHADEConfig
from .smpso import SMPSOConfig
from .smsemoa import SMSEMOAConfig
from .spea2 import SPEA2Config
from .tabu import TabuConfig
from .top import ToPConfig
from .types import AlgorithmConfigProtocol
from .vns import VNSConfig

DefaultConfigBuilder = Callable[[int | None, int | None, int | None, str | None], AlgorithmConfigProtocol]

_DEFAULT_FACTORIES: dict[str, Callable[..., AlgorithmConfigProtocol]] = {
    "nsgaii": NSGAIIConfig.default,
    "moead": MOEADConfig.default,
    "smsemoa": SMSEMOAConfig.default,
    "nsgaiii": NSGAIIIConfig.default,
    "spea2": SPEA2Config.default,
    "ibea": IBEAConfig.default,
    "smpso": SMPSOConfig.default,
    "agemoea": AGEMOEAConfig.default,
    "rvea": RVEAConfig.default,
    "ccmo": CCMOConfig.default,
    "ctaea": CTAEAConfig.default,
    "top": ToPConfig.default,
    "cmoeams": CMOEAMSConfig.default,
    "pps": PPSConfig.default,
    "paes": PAESConfig.default,
    "gde3": GDE3Config.default,
    "pesa2": PESA2Config.default,
    "de": DEConfig.default,
    "shade": SHADEConfig.default,
    "lshade": LSHADEConfig.default,
    "ils": ILSConfig.default,
    "sa": SAConfig.default,
    "vns": VNSConfig.default,
    "tabu": TabuConfig.default,
    "cmaes": CMAESConfig.default,
    "pso": PSOConfig.default,
    "ga": GAConfig.default,
    "cro": CROConfig.default,
    "crosl": CROSLConfig.default,
}

# The algorithms for several objectives whose output is not their final population.
_OWN_OUTPUT = ("smpso", "pps")

# The built-in algorithm each configuration class configures.
_CONFIG_ALGORITHMS: dict[type, str] = {
    NSGAIIConfig: "nsgaii",
    MOEADConfig: "moead",
    SMSEMOAConfig: "smsemoa",
    NSGAIIIConfig: "nsgaiii",
    SPEA2Config: "spea2",
    IBEAConfig: "ibea",
    SMPSOConfig: "smpso",
    AGEMOEAConfig: "agemoea",
    RVEAConfig: "rvea",
    CCMOConfig: "ccmo",
    CTAEAConfig: "ctaea",
    ToPConfig: "top",
    CMOEAMSConfig: "cmoeams",
    PPSConfig: "pps",
    PAESConfig: "paes",
    GDE3Config: "gde3",
    PESA2Config: "pesa2",
    DEConfig: "de",
    SHADEConfig: "shade",
    LSHADEConfig: "lshade",
    ILSConfig: "ils",
    SAConfig: "sa",
    VNSConfig: "vns",
    TabuConfig: "tabu",
    CMAESConfig: "cmaes",
    PSOConfig: "pso",
    GAConfig: "ga",
    CROConfig: "cro",
    CROSLConfig: "crosl",
}


#: The built-in algorithms that record the parents of each offspring: those whose configuration has the option.
GENEALOGY_ALGORITHMS = ("nsgaii", "moead", "smsemoa", "nsgaiii", "spea2", "ibea", "smpso")


def config_algorithm(config: object) -> str | None:
    """The built-in algorithm that ``config``'s class configures, or ``None`` for another class."""
    return _CONFIG_ALGORITHMS.get(type(config))


def build_default_algorithm_config(
    algorithm: str,
    *,
    pop_size: int | None,
    n_var: int | None,
    n_obj: int | None,
    encoding: str | None = None,
) -> AlgorithmConfigProtocol | None:
    """The ``default()`` configuration of a built-in algorithm for a problem.

    ``pop_size=None`` leaves the size to the algorithm: 100, the size of its
    reference lattice for MOEA/D, NSGA-III and RVEA, or 18 times ``n_var`` for L-SHADE. ``n_obj`` (3 when unknown)
    reaches the algorithms that use it, and ``encoding`` selects the operators of
    discrete and mixed problems. Returns ``None`` for an algorithm that is not
    built in.
    """
    factory = _DEFAULT_FACTORIES.get(algorithm.lower())
    if factory is None:
        return None
    arguments = {"pop_size": pop_size, "n_var": n_var, "n_obj": 3 if n_obj is None else n_obj, "encoding": encoding}
    accepted = inspect.signature(factory).parameters
    return factory(**{name: value for name, value in arguments.items() if name in accepted})


def default_result_mode(algorithm: str) -> ResultMode:
    """The ``result_mode`` of a run whose caller sets none, for the command line and ``optimize``.

    ``"population"``, except for the algorithms whose output is another set, as in the ``default()`` of their
    configurations: SMPSO, whose swarm is not elitist, gives its leaders archive, and PPS the feasible solutions
    that it keeps apart from its population, the output of its paper. An algorithm for one objective gives its
    best solution. The population stays in ``result.data["population"]``.
    """
    key = algorithm.lower()
    return "non_dominated" if key in _OWN_OUTPUT or ALGORITHM_MAX_OBJECTIVES.get(key) == 1 else "population"


def _with_result_mode(config: AlgorithmConfigProtocol, result_mode: str) -> AlgorithmConfigProtocol:
    """``config`` with ``result_mode``, when it is a dataclass with that field."""
    try:
        names = {field.name for field in fields(cast(Any, config))}
    except TypeError:
        return config
    if "result_mode" not in names:
        return config
    return cast(AlgorithmConfigProtocol, replace(cast(Any, config), result_mode=result_mode))


def plugin_algorithm_config(
    *, pop_size: int | None, n_var: int | None, n_obj: int | None, encoding: str | None, offspring_size: int | None = None
) -> GenericAlgorithmConfig:
    """The configuration of an algorithm that is not built in, for a caller that gives none: the sizes of the run.

    ``offspring_size`` is the population size unless given. A value that is ``None`` is left out.
    """
    sizes = {
        "pop_size": pop_size,
        "offspring_size": pop_size if offspring_size is None else offspring_size,
        "n_var": n_var,
        "n_obj": n_obj,
        "encoding": encoding,
    }
    return GenericAlgorithmConfig({name: value for name, value in sizes.items() if value is not None})


def build_algorithm_config(
    algorithm: str,
    *,
    pop_size: int | None,
    n_var: int | None,
    n_obj: int | None,
    encoding: str | None = None,
    result_mode: ResultMode | None = None,
) -> AlgorithmConfigProtocol:
    """The configuration of a run whose caller gives none: ``optimize``, studies and Studio.

    A built-in algorithm gets its ``default()`` configuration for the problem (see
    :func:`build_default_algorithm_config`) with ``result_mode``, by default that of
    :func:`default_result_mode`; another registered algorithm
    gets the sizes that are given (:func:`plugin_algorithm_config`). An unknown name raises
    ``InvalidAlgorithmError``.

    VAMOS 1.6.0: with ``n_obj``, MOEA/D's and PPS's weight vectors are bound as a run binds them
    (:func:`~vamos.engine.algorithm.components.vector_files.bind_config_vector_files`), so that the configuration
    of a population without a Das-Dennis lattice names the Riesz s-energy set that the run takes.
    """
    from vamos.engine.algorithm.components.vector_files import bind_config_vector_files
    from vamos.engine.algorithm.registry import get_algorithms_registry
    from vamos.foundation.exceptions import InvalidAlgorithmError

    algorithm = algorithm.lower()
    default_config = build_default_algorithm_config(algorithm, pop_size=pop_size, n_var=n_var, n_obj=n_obj, encoding=encoding)
    if default_config is not None:
        configured = _with_result_mode(default_config, default_result_mode(algorithm) if result_mode is None else result_mode)
        return cast(AlgorithmConfigProtocol, bind_config_vector_files(configured, n_obj)) if n_obj is not None else configured

    registry = get_algorithms_registry()
    if algorithm in registry:
        return plugin_algorithm_config(pop_size=pop_size, n_var=n_var, n_obj=n_obj, encoding=encoding)
    raise InvalidAlgorithmError(algorithm, available=sorted(registry.keys()))


__all__ = [
    "GENEALOGY_ALGORITHMS",
    "DefaultConfigBuilder",
    "build_algorithm_config",
    "build_default_algorithm_config",
    "config_algorithm",
    "default_result_mode",
    "plugin_algorithm_config",
]
