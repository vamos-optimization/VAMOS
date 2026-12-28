"""The compiled permutation operators that a backend may offer. Development after 1.6.0: new."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray


class PermutationKernels(Protocol):
    """The changes of the permutation operators, in place, from random numbers already drawn.

    They give what the functions of ``vamos.engine.operators.impl.permutation`` do without them.
    """

    #: The first row that is not a permutation, or -1.
    invalid_row: Callable[[NDArray[np.integer[Any]]], int]
    #: Crossovers: the pairs of parents, the rows of those that cross and the numbers of each one.
    order_crossover: Callable[..., None]
    partially_mapped_crossover: Callable[..., None]
    cycle_crossover: Callable[..., None]
    position_crossover: Callable[..., None]
    #: Mutations: the population, the rows that change and the numbers of each one.
    swap_items: Callable[..., None]
    move_items: Callable[..., None]
    reverse_segments: Callable[..., None]


__all__ = ["PermutationKernels"]
