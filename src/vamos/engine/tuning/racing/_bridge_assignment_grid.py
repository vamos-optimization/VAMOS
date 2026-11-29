"""The configuration bridge of PESA-II (development after 1.5.2), whose archive has PAES's adaptive grid."""

from __future__ import annotations

from typing import Any

from vamos.engine.algorithm.config import PESA2Config
from vamos.engine.algorithm.config.pesa2 import PESA2_DEFAULT_BISECTIONS, PESA2_DEFAULT_INTERNAL_POPULATION_SIZE

from ._bridge_assignment_shared import (
    apply_initializer,
    apply_mutation_prob_factor,
    apply_optional_external_archive,
    apply_optional_repair,
    extend_crossover_params,
    extend_mutation_params,
    run_pop_size,
)


def build_pesa2_config(assignment: dict[str, Any], *, mixed: bool = False) -> PESA2Config:
    """PESA-II's configuration: an archive of ``pop_size``, the internal population, the grid's ``bisections`` and the variation.

    ``PESA2Config`` has no ``mutation_prob_factor`` field, so the factor reaches it as the
    probability ``"<factor>/n"``. A missing ``bisections`` gets 5 and a missing
    ``internal_population_size`` 10, the papers'; an assignment without an initializer, as those of
    the discrete spaces, leaves PESA-II's. The internal population is at most ``pop_size``: tuning
    budgets cover twice the population, which the opposition-based initializer evaluates, so they
    cover the initial internal population with any initializer. The scatter initializer's base size
    is a fraction of the internal population, which is the population it initializes.
    """
    builder = PESA2Config.builder()
    pop_size = run_pop_size(assignment)
    builder.pop_size(pop_size)
    internal_size = min(int(assignment.get("internal_population_size", PESA2_DEFAULT_INTERNAL_POPULATION_SIZE)), pop_size)
    builder.internal_population_size(internal_size)
    builder.bisections(int(assignment.get("bisections", PESA2_DEFAULT_BISECTIONS)))
    if "initializer" in assignment:
        apply_initializer(builder, assignment, internal_size)
    cross = str(assignment["crossover"])
    cross_params: dict[str, Any] = {}
    if "crossover_prob" in assignment:
        cross_params["prob"] = float(assignment["crossover_prob"])
    extend_crossover_params(cross, assignment, cross_params, mixed=mixed)
    builder.crossover(cross, **cross_params)
    mut = str(assignment["mutation"])
    mut_params: dict[str, Any] = {}
    if "mutation_prob" in assignment:
        mut_params["prob"] = float(assignment["mutation_prob"])
    apply_mutation_prob_factor(builder, assignment, mut_params, factor_field=False)
    extend_mutation_params(mut, assignment, mut_params, mixed=mixed)
    builder.mutation(mut, **mut_params)
    apply_optional_repair(builder, assignment)
    apply_optional_external_archive(builder, assignment, pop_size)
    return builder.build()


__all__ = ["build_pesa2_config"]
