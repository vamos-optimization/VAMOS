"""Assignment -> config builders for tuning."""

from __future__ import annotations

from typing import Any, cast

from vamos.engine.algorithm.config.types import AlgorithmConfigProtocol

from ._bridge_assignment_builders import MOEAD_NAMES, _moead_pop_size, build_moead_permutation_config, config_builders
from ._bridge_assignment_shared import sanitize_assignment
from .parameter_names import bridge_assignment


def config_from_assignment(algorithm_name: str, assignment: dict[str, Any]) -> AlgorithmConfigProtocol:
    """Build a concrete algorithm config dataclass from a sampled assignment.

    The tuning spaces do not know the problem, so the caller adds its number of objectives as
    ``assignment["n_obj"]`` for the algorithms that depend on it. RVEA runs the largest complete
    Das-Dennis lattice with at most ``pop_size`` directions for ``n_obj`` (two objectives without
    it), or the lattice of ``n_partitions`` when the assignment has one. MOEA/D with ``n_obj`` runs the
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

    Only MOEA/D's and PPS's populations change: with ``n_obj`` of three or more in the assignment, a sampled
    ``pop_size`` without weight vectors runs the largest population up to it that has them. Development
    after 1.5.3: every population from ``n_obj`` to 5000 has them, so only a sampled population above
    5000 without a lattice changes (6000 runs the 5995 vectors of the lattice of 108 divisions with three
    objectives); VAMOS 1.5.3 ran 136 for a sampled 150. A population smaller than any with weights gives
    ``{}``: ``config_from_assignment`` rejects it.
    """
    algo = algorithm_name.lower()
    assignment = sanitize_assignment(assignment)
    if (algo not in MOEAD_NAMES and algo not in {"moead_permutation", "pps"}) or "pop_size" not in assignment:
        return {}
    try:
        effective = _moead_pop_size(assignment)
    except ValueError:
        return {}
    return {} if effective == int(assignment["pop_size"]) else {"pop_size": effective}


__all__ = ["assignment_adjustments", "config_from_assignment"]
