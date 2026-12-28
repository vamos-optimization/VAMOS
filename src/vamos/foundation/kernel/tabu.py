"""The best move that a short-term memory allows, again and again, over moves with an incremental objective.

:func:`tabu_loop` builds the loop from the functions of the problem and of the neighbourhood. It is plain Python that
Numba also compiles (see ``KernelBackend.move_loop``), so both engines take the same decisions. Development after 1.6.0:
new.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]

# Entries of the integer cursor: the next move, the moves scanned in this iteration, the move chosen so far with its rank
# and the oldest of its attributes, the clock of the memory, from 1, and the moves made.
NEXT_I, NEXT_J, SCANNED, PICK_I, PICK_J, PICK_RANK, PICK_LEFT, CLOCK, MADE = 0, 1, 2, 3, 4, 5, 6, 7, 8
CURSOR_LENGTH = 9
# Entries of the float record: the best objective of the run, the objective of the move chosen so far, and the one below
# which a tabu move is made.
BEST, PICK, LEVEL = 0, 1, 2
RECORD_LENGTH = 3
# The ranks of a move, and the one of no move. A higher rank goes first, whatever the objectives.
NONE, TABU, ALLOWED, ASPIRED = -1, 0, 1, 2


class Tabu(Protocol):
    """The loop that :func:`tabu_loop` builds."""

    def __call__(
        self,
        x: IntArray,
        state: FloatArray,
        best_x: IntArray,
        cursor: IntArray,
        record: FloatArray,
        memory: IntArray,
        tenure: int,
        age: int,
        size: int,
        budget: int,
        gain: float,
        data: Any,
        log_at: IntArray,
        log_f: FloatArray,
        /,
    ) -> tuple[int, int]: ...


def tabu_rank(memory: IntArray, a: int, b: int, c: int, d: int, clock: int, tenure: int, age: int) -> tuple[int, int]:
    """The rank of a move that gives a solution the attributes ``(a, b)`` and ``(c, d)``, and when the older one left it.

    ``memory`` has the time of the ``clock`` when each attribute left the solution last, 0 when it never did. The move is
    tabu when both left it within the last ``tenure`` times. It is aspired when neither was in it for the last ``age``
    ones; 0 is no limit.
    """
    first, second = memory[a, b], memory[c, d]
    oldest, newest = (first, second) if first < second else (second, first)
    if age > 0 and clock - newest > age:
        return 2, oldest
    if oldest > 0 and clock - oldest <= tenure:
        return 0, oldest
    return 1, oldest


def goes_before(rank: int, left: int, f: float, pick_rank: int, pick_left: int, pick_f: float) -> bool:
    """Whether a move is a better choice than the one chosen so far: a higher rank and then a lower objective.

    Among tabu moves, the one whose attributes left the solution first goes before. The first one stays on a tie.
    """
    if rank != pick_rank:
        return rank > pick_rank
    if rank == 0 and left != pick_left:
        return left < pick_left
    return f < pick_f


def tabu_loop(
    value: Callable[..., Any],
    update: Callable[..., Any],
    next_move: Callable[..., Any],
    apply: Callable[..., Any],
    lost: Callable[..., Any],
    gained: Callable[..., Any],
    rank_of: Callable[..., Any],
    before: Callable[..., Any],
) -> Tabu:
    """The loop with these functions: two of the incremental objective, four of the neighbourhood and the two above."""

    def search(
        x: IntArray,
        state: FloatArray,
        best_x: IntArray,
        cursor: IntArray,
        record: FloatArray,
        memory: IntArray,
        tenure: int,
        age: int,
        size: int,
        budget: int,
        gain: float,
        data: Any,
        log_at: IntArray,
        log_f: FloatArray,
    ) -> tuple[int, int]:
        """Evaluate ``budget`` moves of ``x``, and make the best one of each whole neighbourhood of ``size`` moves.

        The best one has the highest rank and then the lowest objective, which may be worse than the one of ``x``. A move
        below ``record[LEVEL]``, the best objective when the iteration began minus ``gain``, is aspired even if it is
        tabu. When every move is tabu, the clock runs until the first one stops being so, and that one is made.

        ``x``, ``state``, ``best_x``, ``cursor``, ``record`` and ``memory`` hold the whole search, so consecutive calls
        give the result of a single one.

        Every evaluation below ``record[BEST]`` updates it and ``best_x``, whether or not the move is made, and is
        logged: ``log_at`` gets its number within this call, from 1, and ``log_f`` its objective.

        Returns the number of evaluations and of logged improvements.
        """
        n = x.shape[0]
        logged = 0
        i, j = cursor[NEXT_I], cursor[NEXT_J]
        for used in range(1, budget + 1):
            f = value(x, state, i, j, data)
            if f - f != 0.0:  # NaN or infinite.
                raise FloatingPointError("the incremental objective of a move is not finite")
            if f < record[BEST]:
                record[BEST] = f
                best_x[:] = x
                apply(best_x, i, j)
                log_at[logged] = used
                log_f[logged] = f
                logged += 1
            # With an allowed move already chosen and no age, a worse one cannot be the choice, whatever its rank.
            if age > 0 or cursor[PICK_RANK] < ALLOWED or f < record[PICK]:
                a, b, c, d = gained(x, i, j)
                rank, left = rank_of(memory, a, b, c, d, cursor[CLOCK], tenure, age)
                if f < record[LEVEL]:
                    rank = ASPIRED
                if before(rank, left, f, cursor[PICK_RANK], cursor[PICK_LEFT], record[PICK]):
                    record[PICK] = f
                    cursor[PICK_I], cursor[PICK_J] = i, j
                    cursor[PICK_RANK], cursor[PICK_LEFT] = rank, left
            cursor[SCANNED] += 1
            if cursor[SCANNED] == size:
                p, q = cursor[PICK_I], cursor[PICK_J]
                if cursor[PICK_RANK] == TABU:
                    cursor[CLOCK] = cursor[PICK_LEFT] + tenure + 1
                a, b, c, d = lost(x, p, q)
                memory[a, b] = cursor[CLOCK]
                memory[c, d] = cursor[CLOCK]
                update(x, state, p, q, data)
                apply(x, p, q)
                state[0] = record[PICK]
                record[PICK] = np.inf
                record[LEVEL] = record[BEST] - gain
                cursor[PICK_RANK] = NONE
                cursor[SCANNED] = 0
                cursor[CLOCK] += 1
                cursor[MADE] += 1
            i, j = next_move(n, i, j)
        cursor[NEXT_I], cursor[NEXT_J] = i, j
        return budget, logged

    return search


__all__ = ["CURSOR_LENGTH", "RECORD_LENGTH", "Tabu", "goes_before", "tabu_loop", "tabu_rank"]
