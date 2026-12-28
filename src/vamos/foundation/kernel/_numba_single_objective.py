"""The compiled steps of the algorithms for one objective, exposed through ``KernelBackend.single_objective_kernels``.

The settlement is the plain Python function of the reference, compiled as it is; the others are in ``_numba_differential``. Both engines
take the same decisions.
"""

from __future__ import annotations

from functools import cache

from ._numba_differential import best_ring_neighbors, distinct_donors, move_swarm, trial_vectors
from .numba_ops import njit
from .settlement import settle_larvae


class NumbaSingleObjectiveKernels:
    """The compiled steps of the algorithms for one objective."""

    name = "numba"

    def __init__(self) -> None:
        self.settle_larvae = njit(cache=True)(settle_larvae)
        self.distinct_donors = distinct_donors
        self.trial_vectors = trial_vectors
        self.best_ring_neighbors = best_ring_neighbors
        self.move_swarm = move_swarm


@cache
def numba_single_objective_kernels() -> NumbaSingleObjectiveKernels:
    """Shared compiled kernels (created on first use, not at import)."""
    return NumbaSingleObjectiveKernels()


__all__ = ["NumbaSingleObjectiveKernels", "numba_single_objective_kernels"]
