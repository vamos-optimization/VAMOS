"""Internal builders for the population-based algorithms for one objective that are not differential evolution."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

from vamos.engine.algorithm._builder_common import (
    apply_operator_config,
    apply_optional_operator_config,
    finalize_algorithm,
    resolve_problem_encoding,
    resolve_variation_config,
)
from vamos.engine.algorithm.catalog import check_encoding
from vamos.engine.algorithm.config import AlgorithmConfigProtocol, CMAESConfig, GAConfig, PSOConfig
from vamos.foundation.kernel.backend import KernelBackend
from vamos.foundation.problem.types import ProblemProtocol

if TYPE_CHECKING:
    from vamos.engine.algorithm.cmaes import CMAES
    from vamos.engine.algorithm.ga import GA
    from vamos.engine.algorithm.pso import PSO


def build_cmaes_algorithm(
    *,
    kernel: KernelBackend,
    problem: ProblemProtocol,
    pop_size: int,
    cmaes_variation: dict[str, Any] | None,
) -> tuple[CMAES, AlgorithmConfigProtocol]:
    """CMA-ES with a population of ``pop_size``, and the defaults of :class:`CMAESConfig` for what its block does not set."""
    check_encoding("cmaes", resolve_problem_encoding(problem))
    built = finalize_algorithm(
        algorithm_name="cmaes", builder=CMAESConfig.builder().pop_size(pop_size), kernel=kernel, block=cmaes_variation or {}
    )
    return cast("tuple[CMAES, AlgorithmConfigProtocol]", built)


def build_pso_algorithm(
    *,
    kernel: KernelBackend,
    problem: ProblemProtocol,
    pop_size: int,
    pso_variation: dict[str, Any] | None,
) -> tuple[PSO, AlgorithmConfigProtocol]:
    """PSO with ``pop_size`` particles, and the defaults of :class:`PSOConfig` for what its block does not set."""
    check_encoding("pso", resolve_problem_encoding(problem))
    built = finalize_algorithm(
        algorithm_name="pso", builder=PSOConfig.builder().pop_size(pop_size), kernel=kernel, block=pso_variation or {}
    )
    return cast("tuple[PSO, AlgorithmConfigProtocol]", built)


def build_ga_algorithm(
    *,
    kernel: KernelBackend,
    problem: ProblemProtocol,
    pop_size: int,
    selection_pressure: int,
    ga_variation: dict[str, Any] | None,
) -> tuple[GA, AlgorithmConfigProtocol]:
    """GA with ``pop_size`` solutions, and the defaults of :class:`GAConfig` for the problem's encoding for what its block does not set."""
    encoding = resolve_problem_encoding(problem)
    default = GAConfig.default(n_var=problem.n_var, encoding=encoding)
    defaults = {"crossover": default.crossover, "mutation": default.mutation}
    operators = resolve_variation_config(encoding=encoding, overrides=ga_variation, defaults=defaults)
    selection = operators.get("selection", ("tournament", {"size": selection_pressure}))
    builder = GAConfig.builder().pop_size(pop_size)
    apply_operator_config(builder, method_name="crossover", operator_cfg=operators["crossover"], key="crossover")
    apply_operator_config(builder, method_name="mutation", operator_cfg=operators["mutation"], key="mutation")
    apply_operator_config(builder, method_name="selection", operator_cfg=selection, key="selection")
    apply_optional_operator_config(builder, method_name="repair", operator_cfg=operators.get("repair"), key="repair", encoding=encoding)
    built = finalize_algorithm(algorithm_name="ga", builder=builder, kernel=kernel, block=ga_variation)
    return cast("tuple[GA, AlgorithmConfigProtocol]", built)


__all__ = ["build_cmaes_algorithm", "build_ga_algorithm", "build_pso_algorithm"]
