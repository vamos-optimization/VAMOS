"""Internal builders for the population-based algorithms for one objective that are not differential evolution."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

from vamos.engine.algorithm._builder_common import finalize_algorithm, resolve_problem_encoding
from vamos.engine.algorithm.catalog import check_encoding
from vamos.engine.algorithm.config import AlgorithmConfigProtocol, CMAESConfig, PSOConfig
from vamos.foundation.kernel.backend import KernelBackend
from vamos.foundation.problem.types import ProblemProtocol

if TYPE_CHECKING:
    from vamos.engine.algorithm.cmaes import CMAES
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


__all__ = ["build_cmaes_algorithm", "build_pso_algorithm"]
