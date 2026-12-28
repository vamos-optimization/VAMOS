"""Internal builder for ILS, which follows one solution and has no population."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

from vamos.engine.algorithm._builder_common import finalize_algorithm, resolve_problem_encoding
from vamos.engine.algorithm.catalog import check_encoding
from vamos.engine.algorithm.config import AlgorithmConfigProtocol, ILSConfig
from vamos.engine.config.variation import ensure_operator_tuple
from vamos.foundation.kernel.backend import KernelBackend
from vamos.foundation.problem.types import ProblemProtocol

if TYPE_CHECKING:
    from vamos.engine.algorithm.ils import ILS


class _DefaultILS:
    """The default configuration of an encoding, as the builder that ``finalize_algorithm`` expects."""

    def __init__(self, config: ILSConfig) -> None:
        self._config = config

    def build(self) -> ILSConfig:
        return self._config


def build_ils_algorithm(
    *, kernel: KernelBackend, problem: ProblemProtocol, ils_variation: dict[str, Any] | None
) -> tuple[ILS, AlgorithmConfigProtocol]:
    """ILS with the default configuration of the problem's encoding for what the ``ils`` block does not set."""
    encoding = resolve_problem_encoding(problem)
    check_encoding("ils", encoding)
    block = dict(ils_variation or {})
    if block.get("perturbation") is not None:
        block["perturbation"] = ensure_operator_tuple(block["perturbation"], key="perturbation")
    default = ILSConfig.default(encoding if encoding == "binary" else "permutation")
    return cast(
        "tuple[ILS, AlgorithmConfigProtocol]",
        finalize_algorithm(algorithm_name="ils", builder=_DefaultILS(default), kernel=kernel, block=block),
    )


__all__ = ["build_ils_algorithm"]
