"""The compiled steps of the algorithms for one objective, which a backend may offer. Development after 1.6.0: new."""

from __future__ import annotations

from collections.abc import Callable
from typing import Protocol

import numpy as np
from numpy.typing import NDArray


class SingleObjectiveKernels(Protocol):
    """The compiled steps of the algorithms for one objective, with the results of their Python or NumPy references.

    They take the random numbers already drawn, so they leave the generator of the run as the reference does.
    """

    name: str
    #: The larvae of CRO and CRO-SL: ``vamos.foundation.kernel.settlement``.
    settle_larvae: Callable[..., None]
    #: The donors of DE and the trial vectors of DE, SHADE and L-SHADE: ``vamos.engine.variation.differential``.
    distinct_donors: Callable[..., NDArray[np.int64]]
    trial_vectors: Callable[..., NDArray[np.float64]]
    #: The step of the swarm of PSO: ``vamos.engine.algorithm.pso.pso``.
    best_ring_neighbors: Callable[..., NDArray[np.int64]]
    move_swarm: Callable[..., tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.int64]]]


__all__ = ["SingleObjectiveKernels"]
