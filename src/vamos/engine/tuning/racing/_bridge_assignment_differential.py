"""Assignment -> configuration builder of GDE3 (development after 1.5.2), whose variation is DE/rand/1/bin alone."""

from __future__ import annotations

from typing import Any

from vamos.engine.algorithm.config import GDE3Config
from vamos.engine.algorithm.config.gde3 import GDE3_DEFAULT_CR, GDE3_DEFAULT_F

from ._bridge_assignment_shared import apply_initializer, apply_optional_external_archive, apply_optional_repair, run_pop_size


def build_gde3_config(assignment: dict[str, Any], *, mixed: bool = False) -> GDE3Config:
    """GDE3's configuration: NP = ``pop_size``, CR = ``de_cr``, F = ``de_f``, the initializer, the repair and the archive.

    GDE3 has no crossover or mutation operator to choose. A missing ``de_cr`` or ``de_f`` gets 0.5,
    the value of jMetal's GDE3 runner and of ``GDE3Config.default()``.
    """
    _ = mixed
    builder = GDE3Config.builder()
    pop_size = run_pop_size(assignment)
    builder.pop_size(pop_size)
    apply_initializer(builder, assignment, pop_size)
    builder.cr(float(assignment.get("de_cr", GDE3_DEFAULT_CR)))
    builder.f(float(assignment.get("de_f", GDE3_DEFAULT_F)))
    apply_optional_repair(builder, assignment)
    apply_optional_external_archive(builder, assignment, pop_size)
    return builder.build()


__all__ = ["build_gde3_config"]
