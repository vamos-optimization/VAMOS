"""
Algorithm facade: configuration builders and registry helpers.

Use this module for algorithm config objects and discovery helpers.
For running optimizations, use `vamos.optimize`.

The nine configuration classes of VAMOS 1.1.0, the probability types and the
``available_*`` functions are stable. ``CCMOConfig``, ``CTAEAConfig``, ``ToPConfig`` and
``CMOEAMSConfig`` are new in VAMOS 1.2.0 and not yet covered by the 1.0 compatibility baseline; ``PPSConfig``,
``PAESConfig``, ``GDE3Config`` and ``PESA2Config`` are new in VAMOS 1.5.3. ``GenericAlgorithmConfig``,
``discover_algorithm_plugins`` and ``resolve_algorithm`` serve custom and
plugin algorithms and are experimental. ``moead_populations`` is new in VAMOS
1.5.0 and not yet covered by the 1.0 compatibility baseline.

VAMOS 1.6.0: ``select_subset`` and ``SUBSET_SELECTION_METHODS`` (the final subset of an
external archive), ``read_vector_file`` and ``packaged_vector_files`` (weight and reference vector
files) and ``config_from_values`` (the configuration of a parameter space's values) are new and stable.

Development after 1.6.0: ``objective_range`` and ``ObjectiveRange``, the numbers of objectives that a built-in
algorithm runs with, and ``DEConfig``, ``SHADEConfig``, ``LSHADEConfig``, ``ILSConfig``, ``SAConfig``, ``VNSConfig``,
``TabuConfig``, ``CMAESConfig``, ``PSOConfig``, ``GAConfig``, ``CROConfig`` and ``CROSLConfig``, the configurations of the algorithms for one objective,
are new and not yet covered by the stability policy.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from vamos.engine.algorithm.catalog import ObjectiveRange, objective_range
from vamos.engine.algorithm.config import (
    AGEMOEAConfig,
    CCMOConfig,
    CMAESConfig,
    CMOEAMSConfig,
    CROConfig,
    CROSLConfig,
    CTAEAConfig,
    DEConfig,
    GAConfig,
    GDE3Config,
    GenericAlgorithmConfig,
    IBEAConfig,
    ILSConfig,
    LSHADEConfig,
    MOEADConfig,
    NSGAIIConfig,
    NSGAIIIConfig,
    PAESConfig,
    PESA2Config,
    PPSConfig,
    ProbabilityExpression,
    ProbabilityValue,
    PSOConfig,
    RVEAConfig,
    SAConfig,
    SHADEConfig,
    SMPSOConfig,
    SMSEMOAConfig,
    SPEA2Config,
    TabuConfig,
    ToPConfig,
    VNSConfig,
)
from vamos.engine.archive.final_subset import SUBSET_SELECTION_METHODS, select_subset
from vamos.engine.variation.helpers import operator_names

if TYPE_CHECKING:
    from vamos.engine.algorithm.config.types import AlgorithmConfigProtocol
    from vamos.engine.algorithm.registry import AlgorithmBuilder
    from vamos.engine.tuning.grammar import ParameterConfiguration, ParameterSpace


def available_algorithms() -> tuple[str, ...]:
    """Return the canonical algorithm identifiers supported by the engine."""
    from vamos.engine.algorithm.registry import get_algorithms_registry

    return tuple(sorted(get_algorithms_registry().keys()))


def discover_algorithm_plugins(*, force: bool = False) -> tuple[str, ...]:
    """Load algorithm builders exposed via the ``vamos.algorithms`` entry point group.

    Experimental: plugin discovery is not covered by the 1.x stability policy.
    """
    from vamos.engine.algorithm.registry import discover_algorithm_plugins as _discover_algorithm_plugins

    return _discover_algorithm_plugins(force=force)


def available_crossover_methods(encoding: str = "real") -> tuple[str, ...]:
    """
    Return the available crossover method identifiers for a given encoding.

    Parameters
    ----------
    encoding : str, default ``"real"``
        Variable encoding type.

    Returns
    -------
    tuple[str, ...]
        Supported crossover method identifiers for the encoding.
    """
    return operator_names("crossover", encoding)


def available_mutation_methods(encoding: str = "real") -> tuple[str, ...]:
    """
    Return the available mutation method identifiers for a given encoding.

    Parameters
    ----------
    encoding : str, default ``"real"``
        Variable encoding type.

    Returns
    -------
    tuple[str, ...]
        Supported mutation method identifiers for the encoding.
    """
    return operator_names("mutation", encoding)


def moead_populations(n_obj: int, *, max_pop_size: int = 1000) -> tuple[int, ...]:
    """Return the populations, up to ``max_pop_size``, for which MOEA/D has weight vectors by default.

    MOEA/D gives each individual one weight vector. With one or two objectives every population
    from 2 has them (uniform weights). With three or more, a population has them when a complete
    Das-Dennis lattice has exactly that many vectors (``comb(H + n_obj - 1, n_obj - 1)`` for ``H``
    divisions), and otherwise when it is in the range of the Riesz s-energy set, from ``n_obj`` to
    5000 vectors: every population from ``n_obj`` to 5000, and above 5000 the lattices only.
    ``MOEADConfig.default(pop_size=...)`` and ``optimize`` accept exactly these sizes, and
    ``vamos tune`` runs the largest one up to the sampled population.

    Other populations need explicit weights: ``weight_vectors(path=...)`` with a file, or
    ``weight_vectors(divisions=H1, inner_divisions=H2)`` with Deb and Jain's two-layer lattice of
    ``comb(H1 + n_obj - 1, n_obj - 1) + comb(H2 + n_obj - 1, n_obj - 1)`` vectors.

    **VAMOS 1.5.0:** new.

    **VAMOS 1.6.0:** every population from ``n_obj`` to 5000, whose weights are the
    Riesz s-energy set of seed 0 when no lattice has them; VAMOS 1.5.3 listed the lattices and the
    sizes of the packaged jMetal files ``W{n_obj}D_{size}.dat`` (4, 10, 20, 35, 56, 84, 100, 120 and
    165 with four objectives up to 200).

    Examples
    --------
    >>> moead_populations(4, max_pop_size=10)
    (4, 5, 6, 7, 8, 9, 10)
    >>> moead_populations(10, max_pop_size=6000)[-3:]
    (4999, 5000, 5005)
    """
    from vamos.engine.algorithm.components.weight_vectors import weighted_populations

    return weighted_populations(n_obj, max_pop_size)


def read_vector_file(path: str | os.PathLike[str], n_obj: int) -> NDArray[np.float64]:
    """Read and check a file of weight or reference vectors, one vector of ``n_obj`` components per line.

    It reads a file as a run reads the file that MOEA/D's ``weight_vectors(path=...)``, NSGA-III's
    ``reference_directions(path=...)`` or RVEA's ``reference_vectors(path=...)`` names: components
    separated by whitespace or commas (jMetal's ``W{n_obj}D_{size}.dat`` files and NSGA-III's
    comma-separated files alike), every component non-negative and every row summing to 1, both within
    the rounding of jMetal's files (1e-5). A negative component within that rounding reads as 0; the
    rows are otherwise returned as the file has them, in its order and not renormalized.

    Raises
    ------
    ConfigurationError
        If ``path`` is not an existing file.
    ValueError
        If the file cannot be read as numbers, or its rows do not have ``n_obj`` finite, non-negative
        components that sum to 1.

    **VAMOS 1.6.0:** new.
    """
    from vamos.engine.algorithm.components.vector_files import read_weight_vectors

    return read_weight_vectors(os.fspath(path), n_obj)


def packaged_vector_files(n_obj: int) -> dict[int, Path]:
    """The weight vector files that VAMOS packages for ``n_obj`` objectives, by their number of vectors.

    They are jMetal's ``W{n_obj}D_{size}.dat`` files, ``{size: path}`` in increasing ``size``: for three
    objectives, sizes such as 91, 100 and 120. A run takes one only when a vector option's ``path`` names
    it or this directory; :func:`read_vector_file` reads it. A number of objectives without files gives
    ``{}``. VAMOS 1.6.0: without vector options, MOEA/D and PPS no longer run the file of their
    ``pop_size``, as VAMOS 1.5.3 did when no complete Das-Dennis lattice had that many vectors; they run the
    Riesz s-energy set (see :func:`moead_populations`).

    Raises
    ------
    ConfigurationError
        If ``n_obj`` is not a positive integer.

    **VAMOS 1.6.0:** new.
    """
    from numbers import Integral

    from vamos.foundation.exceptions import ConfigurationError
    from vamos.resources import weight_files

    if isinstance(n_obj, bool) or not isinstance(n_obj, Integral) or n_obj < 1:
        raise ConfigurationError(f"n_obj must be a positive integer; got {n_obj!r}.")
    return weight_files(int(n_obj))


def config_from_values(
    space: str | ParameterSpace,
    values: Mapping[str, object] | ParameterConfiguration,
    *,
    n_obj: int | None = None,
    pop_size: int | None = None,
) -> AlgorithmConfigProtocol:
    """The algorithm configuration that the values of a parameter space give.

    ``space`` is the name of a built-in space (see
    :func:`vamos.parameter_spaces.builtin_parameter_space_names`) or a
    :class:`~vamos.parameter_spaces.ParameterSpace`. ``values`` maps the space's own parameter names to
    values and must hold exactly the parameters that those values make active, each inside its domain,
    as :func:`vamos.parameter_spaces.configuration` checks: an unknown parameter, an inactive one, a
    missing one or a value outside its domain raises
    :class:`~vamos.parameter_spaces.ParameterSpaceError`. ``values`` can also be a
    :class:`~vamos.parameter_spaces.ParameterConfiguration` of this space.
    ``default_configuration(space).to_values()`` gives the defaults to start from.

    ``n_obj`` and ``pop_size`` are the run's settings, which the spaces do not tune. ``pop_size``
    defaults to 100. With ``n_obj`` of three or more (two objectives without it), MOEA/D, PPS and RVEA run
    the largest population up to ``pop_size`` that has weight or reference vectors (see
    :func:`moead_populations`): ``pop_size`` itself from ``n_obj`` to 5000, with the Das-Dennis lattice of
    that size or else the Riesz s-energy set of seed 0, and above 5000 the larger of 5000 and the largest
    lattice that fits. VAMOS 1.6.0: VAMOS 1.5.3 ran the largest population up to ``pop_size``
    with a lattice or, for MOEA/D and PPS, a packaged jMetal file (136 for 150 with three objectives).

    The result is the configuration class of the space's algorithm, such as :class:`NSGAIIConfig` for
    the ``nsgaii`` spaces, which ``optimize(..., algorithm_config=...)`` runs.

    Raises
    ------
    KeyError
        If ``space`` names no built-in space.
    ParameterSpaceError
        If ``values`` is not a configuration of the space (a ``ValueError``).
    ConfigurationError
        If ``n_obj`` or ``pop_size`` is not a positive integer.

    **VAMOS 1.6.0:** new.
    """
    from vamos.engine.tuning.grammar.algorithm_config import config_from_values as build

    return build(space, values, n_obj=n_obj, pop_size=pop_size)


def resolve_algorithm(name: str) -> AlgorithmBuilder:
    """Return the registered builder for a named algorithm.

    Experimental: the builder is an internal type, and this function is not
    covered by the 1.x stability policy. Run algorithms through ``vamos.optimize``.
    """
    from vamos.engine.algorithm.registry import resolve_algorithm as _resolve_algorithm

    return _resolve_algorithm(name)


__all__ = [
    "NSGAIIConfig",
    "NSGAIIIConfig",
    "MOEADConfig",
    "SMSEMOAConfig",
    "SMPSOConfig",
    "SPEA2Config",
    "IBEAConfig",
    "AGEMOEAConfig",
    "RVEAConfig",
    "CCMOConfig",
    "CTAEAConfig",
    "ToPConfig",
    "CMOEAMSConfig",
    "PPSConfig",
    "PAESConfig",
    "GDE3Config",
    "PESA2Config",
    "DEConfig",
    "SHADEConfig",
    "LSHADEConfig",
    "ILSConfig",
    "SAConfig",
    "VNSConfig",
    "TabuConfig",
    "CMAESConfig",
    "PSOConfig",
    "GAConfig",
    "CROConfig",
    "CROSLConfig",
    "GenericAlgorithmConfig",
    "ProbabilityExpression",
    "ProbabilityValue",
    "available_algorithms",
    "discover_algorithm_plugins",
    "available_crossover_methods",
    "available_mutation_methods",
    "moead_populations",
    "ObjectiveRange",
    "objective_range",
    "resolve_algorithm",
    "SUBSET_SELECTION_METHODS",
    "select_subset",
    "read_vector_file",
    "packaged_vector_files",
    "config_from_values",
]
