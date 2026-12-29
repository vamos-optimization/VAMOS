"""Algorithms, configuration spaces and population rules behind the Studio algorithm forms."""

from __future__ import annotations

from vamos.engine.algorithm.catalog import ENABLED_ALGORITHMS, objective_range
from vamos.engine.algorithm.config.types import AlgorithmConfigProtocol
from vamos.engine.tuning.grammar import ParameterSpace, builtin_parameter_space, builtin_parameter_space_names
from vamos.engine.tuning.racing import bridge_spaces
from vamos.engine.tuning.racing.config_space import AlgorithmConfigSpace
from vamos.foundation.encoding import normalize_encoding
from vamos.ux.studio.services import _build_algorithm_config

ALGORITHM_LABELS: dict[str, str] = {
    "nsgaii": "NSGA-II",
    "moead": "MOEA/D",
    "smsemoa": "SMS-EMOA",
    "nsgaiii": "NSGA-III",
    "spea2": "SPEA2",
    "ibea": "IBEA",
    "smpso": "SMPSO",
    "agemoea": "AGE-MOEA",
    "rvea": "RVEA",
    "ccmo": "CCMO",
    "ctaea": "C-TAEA",
    "top": "ToP",
    "cmoeams": "CMOEA-MS",
    "pps": "PPS",
    "paes": "PAES",
    "gde3": "GDE3",
    "pesa2": "PESA-II",
    "de": "DE",
    "shade": "SHADE",
    "lshade": "L-SHADE",
    "ils": "ILS",
    "sa": "SA",
    "vns": "VNS",
    "tabu": "Tabu search",
    "cmaes": "CMA-ES",
    "pso": "PSO",
    "ga": "GA",
    "cro": "CRO",
    "crosl": "CRO-SL",
}

_SPACE_SUFFIX = {
    "real": "",
    "continuous": "",
    "binary": "_binary",
    "integer": "_integer",
    "permutation": "_permutation",
    "mixed": "_mixed",
}
_ARCHIVE_PARAMETERS = {"external_archive", "use_external_archive", "archive_unbounded", "archive_prune_policy"}
_CROSSOVER_PREFIXES = ("blx", "wa_", "laplace_", "fuzzy_", "pcx_", "undx_", "simplex_", "de_")
_MUTATION_PREFIXES = ("nonuniform_", "gaussian_", "cauchy_", "uniform_", "levy_", "power_", "creep_")
# Algorithms whose default configuration takes its population from its reference directions.
_REFERENCE_DIRECTION_ALGORITHMS = {"nsgaiii"}
# The encodings of the algorithms that move real variables: by differential evolution, or with a swarm that also runs
# mixed problems. The others vary the solutions with the operators of any encoding.
_LIMITED_ENCODINGS = {"smpso": ("real", "mixed"), "top": ("real",), "pps": ("real",), "gde3": ("real",)}


def studio_algorithms() -> tuple[str, ...]:
    """The algorithms Studio offers: those for several objectives, since it compares fronts."""
    return tuple(name for name in ENABLED_ALGORITHMS if objective_range(name).maximum is None)


def algorithm_label(algorithm: str) -> str:
    return ALGORITHM_LABELS.get(algorithm, algorithm.upper())


def contender_label(algorithm: str, contender: str | None) -> str:
    """Studio's name for the runs of a study: a named contender's name as given, else the algorithm's label.

    VAMOS 1.6.0: a study's contenders differ by name only, so their names are never normalized
    (``algorithm_label`` would show "tuned" and "TUNED", or "nsgaii" and "NSGA-II", alike).
    """
    return contender if contender is not None else algorithm_label(algorithm)


def grammar_for(algorithm: str, encoding: str | None) -> ParameterSpace | None:
    """The grammar of ``algorithm``'s tuning space for ``encoding``, if VAMOS defines one."""
    suffix = _SPACE_SUFFIX.get(str(encoding or "real").lower())
    if suffix is None:
        return None
    name = f"{algorithm.lower()}{suffix}"
    return builtin_parameter_space(name) if name in builtin_parameter_space_names() else None


def config_space_for(algorithm: str, encoding: str | None) -> AlgorithmConfigSpace | None:
    """Return the tuning space of ``algorithm`` for ``encoding``, if VAMOS defines one."""
    suffix = _SPACE_SUFFIX.get(str(encoding or "real").lower())
    if suffix is None:
        return None
    builder = getattr(bridge_spaces, f"build_{algorithm.lower()}{suffix}_config_space", None)
    if builder is None:
        return None
    space = builder()
    return space if isinstance(space, AlgorithmConfigSpace) else None


def supports_encoding(algorithm: str, encoding: str | None) -> bool:
    """Whether ``algorithm`` runs problems of ``encoding``, with or without a tuning space for them."""
    return algorithm not in _LIMITED_ENCODINGS or normalize_encoding(encoding) in _LIMITED_ENCODINGS[algorithm]


def algorithms_for_encoding(encoding: str | None) -> tuple[str, ...]:
    return tuple(name for name in studio_algorithms() if supports_encoding(name, encoding))


def population_is_derived(algorithm: str, n_obj: int | None) -> bool:
    """Whether the population size follows from reference directions or weight vectors.

    These algorithms preserve their population/reference-direction cardinality,
    so Studio lets VAMOS choose the population instead of passing its own size.

    VAMOS 1.6.0: only NSGA-III. MOEA/D, PPS and RVEA have vectors for every population from
    ``n_obj`` to 5000, the Riesz s-energy set when no Das-Dennis lattice has it, so Studio passes its own
    population to them; with three or more objectives VAMOS 1.5.3 chose theirs from the lattices.
    """
    return algorithm in _REFERENCE_DIRECTION_ALGORITHMS


def default_algorithm_config(
    algorithm: str,
    *,
    encoding: str | None,
    n_var: int | None,
    n_obj: int | None,
    pop_size: int | None,
) -> AlgorithmConfigProtocol:
    """Build the VAMOS default configuration that Studio runs for ``algorithm``."""
    effective_pop = None if population_is_derived(algorithm, n_obj) else pop_size
    return _build_algorithm_config(algorithm, pop_size=effective_pop, n_var=n_var, n_obj=n_obj, encoding=encoding)


def config_fields_for(parameter: str) -> tuple[str, ...]:
    """Return the configuration fields that a space parameter determines."""
    if parameter in {"repair", "blx_repair"}:
        return ("repair",)
    if parameter in _ARCHIVE_PARAMETERS:
        return ("external_archive",)
    if parameter == "mutation_prob_factor":
        # Configurations without the field take the factor as their mutation probability.
        return ("mutation_prob_factor", "mutation")
    if parameter == "variation":
        # CCMO's and CMOEA-MS's choice between the GA crossovers and differential evolution.
        return ("crossover",)
    if parameter == "offspring_ratio":
        return ("offspring_size",)
    if parameter == "n_partitions":
        return ("n_partitions", "pop_size")
    if parameter == "initializer" or parameter.startswith("scatter_"):
        return ("initializer",)
    if parameter in {"aggregation", "pbi_theta", "mtch_rho", "atch_rho", "ipbi_theta", "normalize_objectives", "normalization_epsilon"}:
        # The aggregation and its parameters, the normalization of the objectives among them.
        return ("aggregation",)
    if parameter == "reference_point_offset":
        # SMSEMOAConfig keeps the offset inside its reference_point mapping.
        return ("reference_point",)
    if parameter.startswith("selection"):
        return ("selection",)
    if parameter in {"de_cr", "de_f"}:
        # DE's rate and scale factor: parameters of the crossover 'de', or GDE3's fields cr and f (VAMOS 1.5.3).
        return ("crossover", parameter[len("de_") :])
    if parameter == "de_variant":
        # CMOEA-MS's DE variant is a field of its own, not a parameter of the crossover.
        return ("de_variant",)
    if "crossover" in parameter or parameter.startswith(_CROSSOVER_PREFIXES):
        return ("crossover",)
    if "mutation" in parameter or parameter.startswith(_MUTATION_PREFIXES):
        return ("mutation",)
    return (parameter,)


__all__ = [
    "ALGORITHM_LABELS",
    "algorithm_label",
    "algorithms_for_encoding",
    "config_fields_for",
    "config_space_for",
    "default_algorithm_config",
    "grammar_for",
    "population_is_derived",
    "studio_algorithms",
    "supports_encoding",
]
