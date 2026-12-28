"""The compiled steps of the algorithms for one objective, exposed through ``KernelBackend.single_objective_kernels``.

- :func:`settle_larvae`: the settlement of a coral reef, compiled from its Python reference in ``settlement``.
"""

from __future__ import annotations

from functools import cache

from . import settlement
from .numba_ops import njit

settle_larvae = njit(cache=True)(settlement.settle_larvae)


class NumbaSingleObjectiveKernels:
    """The compiled steps of the algorithms for one objective."""

    name = "numba"
    settle_larvae = staticmethod(settle_larvae)


@cache
def numba_single_objective_kernels() -> NumbaSingleObjectiveKernels:
    """Shared compiled kernels (created on first use, not at import)."""
    return NumbaSingleObjectiveKernels()


__all__ = ["NumbaSingleObjectiveKernels", "numba_single_objective_kernels", "settle_larvae"]
