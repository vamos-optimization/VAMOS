"""Assignment -> config builders for tuning."""

from __future__ import annotations

from typing import Any, cast

from vamos.engine.algorithm.config.types import AlgorithmConfigProtocol

from ._bridge_assignment_builders import (
    MOEAD_NAMES,
    RVEA_NAMES,
    _moead_pop_size,
    _rvea_population,
    build_moead_permutation_config,
    config_builders,
)
from ._bridge_assignment_shared import sanitize_assignment
from .parameter_names import bridge_assignment


def config_from_assignment(algorithm_name: str, assignment: dict[str, Any]) -> AlgorithmConfigProtocol:
    """Build a concrete algorithm config dataclass from a sampled assignment.

    The tuning spaces do not know the problem, so the caller adds its number of objectives as
    ``assignment["n_obj"]`` for the algorithms that depend on it. RVEA runs ``pop_size`` for ``n_obj``
    (two objectives without it) with the Das-Dennis lattice of exactly that size, or else the Riesz
    s-energy set of seed 0, from ``n_obj`` to 5000 vectors; above 5000 without a lattice, the population
    MOEA/D runs; and the lattice of ``n_partitions`` when the assignment has one. Development after
    1.5.3: VAMOS 1.5.3 ran RVEA's largest complete lattice with at most ``pop_size`` directions.
    MOEA/D with ``n_obj`` runs the
    largest population, at most the sampled ``pop_size``, that has weight vectors, and so does PPS
    (VAMOS 1.5.3): with three or more objectives every population from ``n_obj`` to 5000, whose weights
    are a complete Das-Dennis lattice or else the Riesz s-energy set, and above 5000 the lattices (see
    :func:`~vamos.engine.algorithm.components.weight_vectors.largest_weighted_population`);
    without it, exactly ``pop_size``. Development after 1.5.3: so a sampled population up to 5000 runs as
    it is; VAMOS 1.5.3 ran the largest size up to it with a lattice or a packaged jMetal file.

    The assignment may name its parameters as the spaces do, after Evolver's names
    (``sbx_distribution_index``), or with the earlier names (``crossover_eta``); see
    :mod:`vamos.engine.tuning.racing.parameter_names`.
    """
    algo = algorithm_name.lower()
    assignment = sanitize_assignment(bridge_assignment(assignment))

    if algo == "moead_permutation":
        return build_moead_permutation_config(assignment)

    for base_name, (names, builder) in config_builders().items():
        if algo == f"{base_name}_mixed":
            return cast(AlgorithmConfigProtocol, builder(assignment, mixed=True))
        if algo in names:
            return cast(AlgorithmConfigProtocol, builder(assignment))

    raise ValueError(f"Unsupported algorithm for config construction: {algorithm_name}")


def assignment_adjustments(algorithm_name: str, assignment: dict[str, Any]) -> dict[str, Any]:
    """The values :func:`config_from_assignment` runs in place of sampled ones; ``{}`` when it runs them all.

    Only the populations of MOEA/D, PPS and RVEA change: with ``n_obj`` of three or more in the assignment,
    a sampled ``pop_size`` without weight or reference vectors runs the largest population up to it that
    has them. Development after 1.5.3: every population from ``n_obj`` to 5000 has them, so only a
    sampled population above 5000 without a lattice changes (6000 runs the 5995 vectors of the lattice of
    108 divisions with three objectives); VAMOS 1.5.3 ran 136 for a sampled 150. RVEA is new here: VAMOS
    1.5.3 ran the largest lattice up to the sampled population without recording it. An RVEA assignment
    with ``n_partitions`` runs that lattice's population. A population smaller than any with vectors
    gives ``{}``: ``config_from_assignment`` rejects it.
    """
    algo = algorithm_name.lower()
    assignment = sanitize_assignment(assignment)
    if "pop_size" not in assignment:
        return {}
    try:
        if algo in RVEA_NAMES:
            effective = _rvea_population(assignment)[0]
        elif algo in MOEAD_NAMES or algo in {"moead_permutation", "pps"}:  # MOEAD_NAMES leaves out the permutation space
            effective = _moead_pop_size(assignment)
        else:
            return {}
    except ValueError:
        return {}
    return {} if effective == int(assignment["pop_size"]) else {"pop_size": effective}


__all__ = ["assignment_adjustments", "config_from_assignment"]
