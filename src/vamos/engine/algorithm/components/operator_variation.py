"""The variation of the single-objective algorithms whose configuration names a crossover, a mutation and a repair."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

from vamos.engine.algorithm.components.utils import resolve_bounds_array
from vamos.engine.config.variation import ensure_operator_tuple
from vamos.engine.variation.helpers import ensure_supported_operator_names, ensure_supported_repair_name
from vamos.engine.variation.pipeline import VariationPipeline
from vamos.foundation.encoding import normalize_encoding

if TYPE_CHECKING:
    from vamos.engine.variation.protocol import CrossoverName, MutationName, RepairConfigValue
    from vamos.foundation.kernel.backend import VariationKernels
    from vamos.foundation.problem.types import ProblemProtocol


def build_operator_variation(
    config: dict[str, Any], problem: ProblemProtocol, variation_kernels: VariationKernels | None
) -> VariationPipeline:
    """The crossover, if ``config`` has one, the mutation and the repair, for the encoding of ``problem``."""
    encoding = normalize_encoding(getattr(problem, "encoding", "real"))
    mutation, mutation_params = ensure_operator_tuple(config["mutation"], key="mutation")
    crossover_name: CrossoverName | None = None
    crossover_params: dict[str, Any] = {}
    if "crossover" in config:
        crossover, crossover_params = ensure_operator_tuple(config["crossover"], key="crossover")
        crossover_name, mutation_name = ensure_supported_operator_names(encoding, crossover, mutation)
    else:
        mutation_name = cast("MutationName", mutation)
    repair: RepairConfigValue = "auto"
    if config["repair"] not in (None, "auto"):
        repair_name, repair_params = ensure_operator_tuple(config["repair"], key="repair")
        repair = (ensure_supported_repair_name(encoding, repair_name), repair_params)
    xl, xu = resolve_bounds_array(problem, encoding)
    return VariationPipeline(
        encoding=encoding,
        cross_method=crossover_name,
        cross_params=dict(crossover_params),
        mut_method=mutation_name,
        mut_params=dict(mutation_params),
        xl=xl,
        xu=xu,
        workspace=None,
        repair_cfg=repair,
        problem=problem,
        variation_kernels=variation_kernels,
    )


__all__ = ["build_operator_variation"]
