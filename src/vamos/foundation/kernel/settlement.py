"""The settlement of larvae in a coral reef, one after another: what a larva takes changes what the next one finds.

:func:`settle_larvae` is plain Python over lists, which Numba also compiles over arrays (see
``KernelBackend.single_objective_kernels``), so both engines settle the same larvae in the same squares. Development
after 1.6.0: new.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]
BoolArray = NDArray[np.bool_]


class SingleObjectiveKernels(Protocol):
    """The compiled steps of the algorithms for one objective, with the results of their Python or NumPy references."""

    name: str
    settle_larvae: Callable[..., None]


def settle_larvae(
    attempts: Any, violation: Any, objective: Any, reef_violation: Any, reef_objective: Any, occupied: Any, owner: Any
) -> None:
    """Let each larva try the squares of its row of ``attempts``, in order, until it settles in one.

    A larva takes an empty square, or an occupied one when it is better than its coral by the feasibility rule: less
    violation or, at the same violation, a lower objective. ``owner`` receives, for each square, the last larva that
    settled there; the squares that no larva takes keep their value. The arrays of the reef are updated.
    """
    for larva in range(len(violation)):
        for square in attempts[larva]:
            if (
                not occupied[square]
                or violation[larva] < reef_violation[square]
                or (violation[larva] == reef_violation[square] and objective[larva] < reef_objective[square])
            ):
                occupied[square] = True
                reef_violation[square] = violation[larva]
                reef_objective[square] = objective[larva]
                owner[square] = larva
                break


def settled(
    attempts: IntArray,
    violation: FloatArray,
    objective: FloatArray,
    reef_violation: FloatArray,
    reef_objective: FloatArray,
    occupied: BoolArray,
    kernels: SingleObjectiveKernels | None,
) -> IntArray:
    """The larva that ends in each square of the reef, -1 where none does. No argument changes."""
    if kernels is not None:
        owner = np.full(occupied.shape[0], -1, dtype=np.int64)
        kernels.settle_larvae(attempts, violation, objective, reef_violation.copy(), reef_objective.copy(), occupied.copy(), owner)
        return owner
    # Lists, whose elements Python reads several times faster than those of an array.
    owners = [-1] * occupied.shape[0]
    larvae = (attempts.tolist(), violation.tolist(), objective.tolist())
    settle_larvae(*larvae, reef_violation.tolist(), reef_objective.tolist(), occupied.tolist(), owners)
    return np.array(owners, dtype=np.int64)


__all__ = ["SingleObjectiveKernels", "settle_larvae", "settled"]
