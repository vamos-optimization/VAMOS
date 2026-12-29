"""Assignment -> configuration of the algorithms for one objective.

Development after 1.6.0. An assignment without a parameter of its space leaves the configuration's default,
and ``pop_size`` is the run's, 100 without it, for the algorithms that have a population: CMA-ES's and
L-SHADE's own defaults depend on the number of variables, which an assignment does not know.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from vamos.engine.algorithm.config import (
    CMAESConfig,
    CROConfig,
    CROSLConfig,
    DEConfig,
    GAConfig,
    ILSConfig,
    LSHADEConfig,
    PSOConfig,
    SAConfig,
    SHADEConfig,
    TabuConfig,
    VNSConfig,
)
from vamos.engine.algorithm.config.de import DEStrategy
from vamos.engine.algorithm.variants import ALGORITHM_VARIANT_GROUPS

from ._bridge_assignment_shared import (
    apply_initializer,
    apply_mutation_prob_factor,
    apply_optional_repair,
    extend_crossover_params,
    extend_mutation_params,
    offspring_size,
    run_pop_size,
)

# (parameter of the space, method of the builder, its type), for the parameters that are one setting each.
_Setting = tuple[str, str, Callable[[Any], Any]]
_REEF: tuple[_Setting, ...] = (
    ("occupancy", "occupancy", float),
    ("spawning_fraction", "spawning_fraction", float),
    ("settlement_attempts", "attempts", int),
    ("budding_fraction", "budding_fraction", float),
    ("depredation_fraction", "depredation_fraction", float),
    ("depredation_probability", "depredation_probability", float),
    ("depredation_schedule", "depredation_schedule", str),
)
_HISTORY: tuple[_Setting, ...] = (
    ("memory_size", "memory_size", int),
    ("archive_rate", "archive_rate", float),
    ("archive_stores", "archive_stores", str),
)
# The names of a space have no strokes, as those of MOEA/D's de_scheme.
_STRATEGIES: dict[str, DEStrategy] = {
    "rand_1_bin": "rand/1/bin",
    "best_1_bin": "best/1/bin",
    "current_to_best_1_bin": "current-to-best/1/bin",
}


def _apply(builder: Any, assignment: dict[str, Any], *settings: _Setting) -> None:
    for name, method, convert in settings:
        if name in assignment:
            getattr(builder, method)(convert(assignment[name]))


def _population(builder: Any, assignment: dict[str, Any]) -> int:
    """The run's population and its initial solutions."""
    pop_size = run_pop_size(assignment)
    builder.pop_size(pop_size)
    if "initializer" in assignment:
        apply_initializer(builder, assignment, pop_size)
    return pop_size


def _crossover(assignment: dict[str, Any], mixed: bool) -> tuple[str, dict[str, Any]]:
    name = str(assignment["crossover"])
    params: dict[str, Any] = {}
    if "crossover_prob" in assignment:
        params["prob"] = float(assignment["crossover_prob"])
    extend_crossover_params(name, assignment, params, mixed=mixed)
    return name, params


def _mutation(builder: Any, assignment: dict[str, Any], mixed: bool) -> None:
    name = str(assignment["mutation"])
    params: dict[str, Any] = {}
    if "mutation_prob" in assignment:
        params["prob"] = assignment["mutation_prob"]
    apply_mutation_prob_factor(builder, assignment, params, factor_field=False)
    extend_mutation_params(name, assignment, params, mixed=mixed)
    builder.mutation(name, **params)


def build_de_config(assignment: dict[str, Any]) -> DEConfig:
    builder = DEConfig.builder()
    _population(builder, assignment)
    _apply(builder, assignment, ("de_cr", "cr", float), ("de_f", "f", float))
    if "de_strategy" in assignment:
        builder.strategy(_STRATEGIES[str(assignment["de_strategy"])])
    apply_optional_repair(builder, assignment)
    return builder.build()


def build_shade_config(assignment: dict[str, Any]) -> SHADEConfig:
    builder = SHADEConfig.builder()
    _population(builder, assignment)
    _apply(builder, assignment, *_HISTORY)
    apply_optional_repair(builder, assignment)
    return builder.build()


def build_lshade_config(assignment: dict[str, Any]) -> LSHADEConfig:
    builder = LSHADEConfig.builder()
    _population(builder, assignment)
    _apply(builder, assignment, *_HISTORY, ("p_best_rate", "p", float))
    apply_optional_repair(builder, assignment)
    return builder.build()


def build_pso_config(assignment: dict[str, Any]) -> PSOConfig:
    builder = PSOConfig.builder()
    _population(builder, assignment)
    _apply(
        builder,
        assignment,
        ("topology", "topology", str),
        ("c1", "c1", float),
        ("c2", "c2", float),
        ("vmax_fraction", "vmax_fraction", float),
    )
    return builder.build()


def build_cmaes_config(assignment: dict[str, Any]) -> CMAESConfig:
    builder = CMAESConfig.builder()
    _population(builder, assignment)
    _apply(builder, assignment, ("sigma", "sigma", float), ("restart_growth", "restart_growth", float))
    return builder.build()


def build_ga_config(assignment: dict[str, Any], *, mixed: bool = False) -> GAConfig:
    builder = GAConfig.builder()
    pop_size = _population(builder, assignment)
    builder.offspring_size(offspring_size(assignment, pop_size))
    name, params = _crossover(assignment, mixed)
    builder.crossover(name, **params)
    _mutation(builder, assignment, mixed)
    _apply(builder, assignment, ("replacement", "replacement", str))
    if "elites" in assignment:  # A space gives them with the generational replacement alone.
        builder.elites(min(int(assignment["elites"]), pop_size - 1))  # so that a child can enter
    if assignment.get("selection", "tournament") == "tournament":
        builder.selection("tournament", size=int(assignment.get("selection_size", 2)))
    else:
        builder.selection(str(assignment["selection"]))
    apply_optional_repair(builder, assignment)
    return builder.build()


def build_cro_config(assignment: dict[str, Any], *, mixed: bool = False) -> CROConfig:
    builder = CROConfig.builder()
    _population(builder, assignment)
    _apply(builder, assignment, *_REEF)
    name, params = _crossover(assignment, mixed)
    builder.crossover(name, **params)
    _mutation(builder, assignment, mixed)
    apply_optional_repair(builder, assignment)
    return builder.build()


def _on(assignment: dict[str, Any], name: str) -> bool:
    """Whether the choice ``name`` of the space, ``"true"`` or ``"false"``, is taken; without it, no."""
    return str(assignment.get(name, "false")).strip().lower() == "true"


def _gaussian(assignment: dict[str, Any], prefix: str, start: float, end: float) -> dict[str, float]:
    return {"start": float(assignment.get(f"{prefix}_start", start)), "end": float(assignment.get(f"{prefix}_end", end))}


def _substrates(assignment: dict[str, Any]) -> tuple[tuple[str, dict[str, Any]], ...]:
    """The substrates of the reef, in the order of :class:`CROSLConfig`; the two-point crossover alone when the assignment has none."""
    chosen: list[tuple[str, dict[str, Any]]] = []
    if _on(assignment, "harmony_substrate"):
        settings = (
            ("memory_rate", "harmony_memory_rate", 0.95),
            ("adjust_rate", "harmony_adjust_rate", 0.1),
            ("width", "harmony_width", 0.01),
        )
        chosen.append(("harmony", {field: float(assignment.get(name, default)) for field, name, default in settings}))
    if _on(assignment, "differential_substrate"):
        chosen.append(("differential", {"f": float(assignment.get("de_f", 0.6))}))
    if _on(assignment, "two_point_substrate"):
        chosen.append(("two_point", {}))
    if _on(assignment, "falling_gaussian_substrate"):
        chosen.append(("gaussian", _gaussian(assignment, "falling_gaussian", 0.2, 0.02)))
    if _on(assignment, "multi_point_substrate"):
        chosen.append(("multi_point", {"points": int(assignment.get("multi_point_cuts", 4))}))
    if _on(assignment, "growing_gaussian_substrate"):
        chosen.append(("gaussian", _gaussian(assignment, "growing_gaussian", 0.02, 0.2)))
    if _on(assignment, "crossover_substrate"):
        chosen.append(_crossover(assignment, mixed=False))
    return tuple(chosen) or (("two_point", {}),)


def build_crosl_config(assignment: dict[str, Any]) -> CROSLConfig:
    builder = CROSLConfig.builder()
    _population(builder, assignment)
    _apply(builder, assignment, *_REEF)
    for name, params in _substrates(assignment):
        builder.substrate(name, **params)
    _mutation(builder, assignment, mixed=False)
    if _on(assignment, "local_search"):
        builder.local_search(int(assignment.get("local_search_interval", 5)), step=float(assignment.get("local_search_step", 0.1)))
    else:
        builder.local_search(None)
    if _on(assignment, "reef_restart"):
        builder.restart(int(assignment.get("restart_steps", 5)), diversity=float(assignment.get("restart_diversity", 0.02)))
    else:
        builder.restart(None)
    apply_optional_repair(builder, assignment)
    return builder.build()


def _moves(builder: Any, assignment: dict[str, Any]) -> None:
    """The neighbourhood of a space for permutations; ``auto``, and a binary space, leave it to the problem."""
    if assignment.get("neighborhood", "auto") != "auto":
        builder.neighborhood(str(assignment["neighborhood"]))


def build_ils_config(assignment: dict[str, Any]) -> ILSConfig:
    builder = ILSConfig.builder()
    _moves(builder, assignment)
    _apply(builder, assignment, ("improvement", "improvement", str), ("acceptance", "acceptance", str))
    # The binary space has no choice of perturbation, only the strength of the change of bits.
    name = str(assignment.get("perturbation", "bit_flip" if "perturbation_strength" in assignment else "auto"))
    if name in {"swap", "bit_flip"}:
        builder.perturbation(name, strength=int(assignment.get("perturbation_strength", 3)))
    elif name != "auto":
        builder.perturbation(name)
    return builder.build()


def build_vns_config(assignment: dict[str, Any]) -> VNSConfig:
    builder = VNSConfig.builder()
    _moves(builder, assignment)
    _apply(builder, assignment, ("improvement", "improvement", str), ("k_step", "k_step", int))
    if assignment.get("shaking", "auto") != "auto":
        builder.shaking(str(assignment["shaking"]))
    if assignment.get("largest_shaking") == "limited":
        builder.k_max(int(assignment.get("k_max", 10)))
    return builder.build()


def build_sa_config(assignment: dict[str, Any]) -> SAConfig:
    builder = SAConfig.builder()
    _moves(builder, assignment)
    _apply(builder, assignment, *((name, name, float) for name in ("initial_acceptance", "cooling", "size_factor", "min_acceptance")))
    return builder.build()


def build_tabu_config(assignment: dict[str, Any]) -> TabuConfig:
    builder = TabuConfig.builder()
    _moves(builder, assignment)
    if assignment.get("tenure") == "given":
        shortest = int(assignment.get("tenure_min", 10))
        builder.tenure(shortest, shortest + int(assignment.get("tenure_spread", 10)))
    if assignment.get("aspiration_age") == "given":
        builder.aspiration_age(int(assignment.get("aspiration_moves", 1000)))
    return builder.build()


def single_objective_builders() -> dict[str, tuple[set[str], Any]]:
    builders: dict[str, Any] = {
        "de": build_de_config,
        "shade": build_shade_config,
        "lshade": build_lshade_config,
        "pso": build_pso_config,
        "cmaes": build_cmaes_config,
        "ga": build_ga_config,
        "cro": build_cro_config,
        "crosl": build_crosl_config,
        "ils": build_ils_config,
        "vns": build_vns_config,
        "sa": build_sa_config,
        "tabu": build_tabu_config,
    }
    return {name: (ALGORITHM_VARIANT_GROUPS[name], builder) for name, builder in builders.items()}


__all__ = ["single_objective_builders"]
