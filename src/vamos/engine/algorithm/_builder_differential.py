"""Internal builders for GDE3, DE, SHADE and L-SHADE, differential evolution without crossover or mutation operators."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

from vamos.engine.algorithm._builder_common import apply_optional_operator_config, finalize_algorithm, resolve_problem_encoding
from vamos.engine.algorithm.catalog import check_encoding
from vamos.engine.algorithm.config import AlgorithmConfigProtocol, DEConfig, GDE3Config, LSHADEConfig, SHADEConfig
from vamos.foundation.kernel.backend import KernelBackend
from vamos.foundation.problem.types import ProblemProtocol

if TYPE_CHECKING:
    from vamos.engine.algorithm.de import DE
    from vamos.engine.algorithm.gde3 import GDE3
    from vamos.engine.algorithm.shade import LSHADE, SHADE


def build_gde3_algorithm(
    *,
    kernel: KernelBackend,
    problem: ProblemProtocol,
    pop_size: int,
    gde3_variation: dict[str, Any] | None,
) -> tuple[GDE3, AlgorithmConfigProtocol]:
    """GDE3 with NP = ``pop_size`` and jMetal's CR = 0.5 and F = 0.5, unless the ``gde3`` block sets them.

    GDE3's variation is DE/rand/1/bin alone, for real variables: the block's ``repair`` is its only
    operator, and ``cr``, ``f`` and the other fields of :class:`GDE3Config` apply as given.
    """
    encoding = resolve_problem_encoding(problem)
    check_encoding("gde3", encoding)
    block = gde3_variation or {}
    builder = GDE3Config.builder()
    builder.pop_size(pop_size)
    repair = block.get("repair")
    apply_optional_operator_config(
        builder, method_name="repair", operator_cfg=None if repair == "auto" else repair, key="repair", encoding=encoding
    )
    return cast(
        "tuple[GDE3, AlgorithmConfigProtocol]",
        finalize_algorithm(algorithm_name="gde3", builder=builder, kernel=kernel, block=block),
    )


def build_de_algorithm(
    *,
    kernel: KernelBackend,
    problem: ProblemProtocol,
    pop_size: int,
    de_variation: dict[str, Any] | None,
) -> tuple[DE, AlgorithmConfigProtocol]:
    """DE with NP = ``pop_size`` and the defaults of :class:`DEConfig` for what the ``de`` block does not set."""
    built = _build_with_repair("de", DEConfig.builder(), kernel=kernel, problem=problem, pop_size=pop_size, block=de_variation or {})
    return cast("tuple[DE, AlgorithmConfigProtocol]", built)


def build_shade_algorithm(
    *,
    kernel: KernelBackend,
    problem: ProblemProtocol,
    pop_size: int,
    shade_variation: dict[str, Any] | None,
) -> tuple[SHADE, AlgorithmConfigProtocol]:
    """SHADE with N = ``pop_size`` and the defaults of :class:`SHADEConfig` for what the ``shade`` block does not set."""
    built = _build_with_repair(
        "shade", SHADEConfig.builder(), kernel=kernel, problem=problem, pop_size=pop_size, block=shade_variation or {}
    )
    return cast("tuple[SHADE, AlgorithmConfigProtocol]", built)


def build_lshade_algorithm(
    *,
    kernel: KernelBackend,
    problem: ProblemProtocol,
    pop_size: int,
    lshade_variation: dict[str, Any] | None,
) -> tuple[LSHADE, AlgorithmConfigProtocol]:
    """L-SHADE from ``pop_size`` vectors, with the defaults of :class:`LSHADEConfig` for what the ``lshade`` block does not set."""
    built = _build_with_repair(
        "lshade", LSHADEConfig.builder(), kernel=kernel, problem=problem, pop_size=pop_size, block=lshade_variation or {}
    )
    return cast("tuple[LSHADE, AlgorithmConfigProtocol]", built)


def _build_with_repair(
    algorithm_name: str, builder: Any, *, kernel: KernelBackend, problem: ProblemProtocol, pop_size: int, block: dict[str, Any]
) -> tuple[Any, AlgorithmConfigProtocol]:
    """An algorithm whose only operator is the block's ``repair``; ``"auto"`` is the algorithm's own rule."""
    encoding = resolve_problem_encoding(problem)
    check_encoding(algorithm_name, encoding)
    builder.pop_size(pop_size)
    repair = block.get("repair")
    apply_optional_operator_config(
        builder,
        method_name="repair",
        operator_cfg=None if repair == "auto" else repair,
        key="repair",
        encoding=encoding,
    )
    return finalize_algorithm(algorithm_name=algorithm_name, builder=builder, kernel=kernel, block=block)


__all__ = ["build_de_algorithm", "build_gde3_algorithm", "build_lshade_algorithm", "build_shade_algorithm"]
