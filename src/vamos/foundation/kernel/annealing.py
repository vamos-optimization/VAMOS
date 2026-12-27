"""Random moves accepted by the Metropolis rule at one temperature, over moves with an incremental objective.

:func:`annealing_loop` builds the loop from the functions of the problem and of the neighbourhood. It is plain Python
that Numba also compiles (see ``KernelBackend.move_loop``), so both engines take the same decisions. Development after
1.6.0: new.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]

# Entries of the float record: the best objective of the run, the best one of the current annealing and the sum of the
# increases of the worsening moves evaluated at this temperature.
BEST, CHAMPION, RISE = 0, 1, 2
RECORD_LENGTH = 3
# Entries of the counts of a temperature: the moves evaluated, those made, those that worsen the solution, those of
# them that were made, and the times that the champion improved.
TRIED, ACCEPTED, WORSE, CLIMBED, IMPROVED = 0, 1, 2, 3, 4
COUNTS_LENGTH = 5


class Annealing(Protocol):
    """The loop that :func:`annealing_loop` builds."""

    def __call__(
        self,
        x: IntArray,
        state: FloatArray,
        best_x: IntArray,
        counts: IntArray,
        record: FloatArray,
        temperature: float,
        gain: float,
        draws: FloatArray,
        data: Any,
        log_at: IntArray,
        log_f: FloatArray,
        /,
    ) -> tuple[int, int]: ...


def metropolis(change: float, temperature: float, draw: float) -> bool:
    """Whether to make a move that changes the objective by ``change``, with ``draw`` uniform in [0, 1).

    An improving or neutral move is always made and a worsening one with probability exp(-change / temperature).
    """
    return bool(change <= 0.0 or draw < math.exp(-change / temperature))


def annealing_loop(
    value: Callable[..., Any], update: Callable[..., Any], random_move: Callable[..., Any], apply: Callable[..., Any]
) -> Annealing:
    """The Metropolis loop with these functions: two of the incremental objective and two of the neighbourhood."""

    def anneal(
        x: IntArray,
        state: FloatArray,
        best_x: IntArray,
        counts: IntArray,
        record: FloatArray,
        temperature: float,
        gain: float,
        draws: FloatArray,
        data: Any,
        log_at: IntArray,
        log_f: FloatArray,
    ) -> tuple[int, int]:
        """Evaluate one random move of ``x`` for each row of ``draws`` and make those that :func:`metropolis` accepts.

        A row holds the two numbers that choose the move and the one that decides whether to make it. ``x``, ``state``,
        ``best_x``, ``counts`` and ``record`` hold the whole search, so consecutive calls give the result of a single one.

        A solution improves the champion when it is better by more than ``gain``. Every evaluation below
        ``record[BEST]`` updates it and ``best_x`` and is logged: ``log_at`` gets its number within this call, from 1, and
        ``log_f`` its objective.

        Returns the number of evaluations and of logged improvements.
        """
        n = x.shape[0]
        logged = 0
        for row in range(draws.shape[0]):
            i, j = random_move(n, draws[row, 0], draws[row, 1])
            f = value(x, state, i, j, data)
            if f - f != 0.0:  # NaN or infinite.
                raise FloatingPointError("the incremental objective of a move is not finite")
            change = f - state[0]
            counts[TRIED] += 1
            if change > 0.0:  # The rule of ``metropolis``, written out for the compiled loop.
                counts[WORSE] += 1
                record[RISE] += change
                if draws[row, 2] >= math.exp(-change / temperature):
                    continue
                counts[CLIMBED] += 1
            counts[ACCEPTED] += 1
            update(x, state, i, j, data)
            apply(x, i, j)
            state[0] = f
            if f < record[CHAMPION] - gain:
                record[CHAMPION] = f
                counts[IMPROVED] += 1
            if f < record[BEST]:
                record[BEST] = f
                best_x[:] = x
                log_at[logged] = row + 1
                log_f[logged] = f
                logged += 1
        return draws.shape[0], logged

    return anneal


__all__ = ["COUNTS_LENGTH", "RECORD_LENGTH", "Annealing", "annealing_loop", "metropolis"]
