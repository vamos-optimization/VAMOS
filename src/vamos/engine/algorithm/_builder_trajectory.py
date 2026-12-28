"""Internal builder for the algorithms that follow one solution and have no population."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

from vamos.engine.algorithm._builder_common import finalize_algorithm, resolve_problem_encoding
from vamos.engine.algorithm.catalog import check_encoding
from vamos.engine.algorithm.config import AlgorithmConfigProtocol
from vamos.engine.algorithm.config.defaults import build_default_algorithm_config
from vamos.engine.config.variation import ensure_operator_tuple
from vamos.foundation.kernel.backend import KernelBackend
from vamos.foundation.problem.types import ProblemProtocol

if TYPE_CHECKING:
    from vamos.engine.algorithm.components.trajectory import TrajectoryAlgorithm

# The settings written as a pair (name, parameters).
_OPERATORS = ("perturbation",)


class _Default:
    """The default configuration of an encoding, as the builder that ``finalize_algorithm`` expects."""

    def __init__(self, config: AlgorithmConfigProtocol) -> None:
        self._config = config

    def build(self) -> AlgorithmConfigProtocol:
        return self._config


def build_trajectory_algorithm(
    algorithm: str, *, kernel: KernelBackend, problem: ProblemProtocol, variation: dict[str, Any] | None
) -> tuple[TrajectoryAlgorithm[Any], AlgorithmConfigProtocol]:
    """``algorithm`` with the default configuration of the problem's encoding for what its block does not set."""
    encoding = resolve_problem_encoding(problem)
    check_encoding(algorithm, encoding)
    block = dict(variation or {})
    for key in _OPERATORS:
        if block.get(key) is not None:
            block[key] = ensure_operator_tuple(block[key], key=key)
    default = build_default_algorithm_config(
        algorithm, pop_size=None, n_var=None, n_obj=1, encoding=encoding if encoding == "binary" else "permutation"
    )
    assert default is not None
    return cast(
        "tuple[TrajectoryAlgorithm[Any], AlgorithmConfigProtocol]",
        finalize_algorithm(algorithm_name=algorithm, builder=_Default(default), kernel=kernel, block=block),
    )


__all__ = ["build_trajectory_algorithm"]
