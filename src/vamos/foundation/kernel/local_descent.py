"""The descent of a local search over moves with an incremental objective, in slices of any length.

:func:`descend` is the reference. It is plain Python that Numba also compiles, together with the functions of the
problem and of the neighbourhood, so both engines take the same decisions. Development after 1.6.0: new.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, NamedTuple, Protocol

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]

# Entries of the integer cursor: the next move, the moves scanned since the last change, and the move that a
# steepest descent will make.
NEXT_I, NEXT_J, SCANNED, PICK_I, PICK_J = 0, 1, 2, 3, 4
CURSOR_LENGTH = 5
# Entries of the float record: the best objective of the run and the objective of the move of PICK_I and PICK_J.
BEST, PICK = 0, 1
RECORD_LENGTH = 2


def descend(
    x: IntArray,
    state: FloatArray,
    best_x: IntArray,
    cursor: IntArray,
    record: FloatArray,
    size: int,
    budget: int,
    gain: float,
    steepest: bool,
    data: Any,
    log_at: IntArray,
    log_f: FloatArray,
    value: Callable[..., Any],
    update: Callable[..., Any],
    next_move: Callable[..., Any],
    apply: Callable[..., Any],
) -> tuple[int, int]:
    """Evaluate up to ``budget`` moves of ``x`` and make those that lower its objective by more than ``gain``.

    It stops early at a local optimum, when a whole neighbourhood (``size`` moves) holds no such move. First
    improvement (``steepest`` false) makes a move as soon as it finds it and goes on with the next one; steepest
    descent evaluates the whole neighbourhood and makes its best move, the first one on a tie. ``x``, ``state``,
    ``best_x``, ``cursor`` and ``record`` hold the whole search, so consecutive calls give the result of a single one.

    Every evaluation below ``record[BEST]`` updates it and ``best_x``, whether or not the move is made, and is
    logged: ``log_at`` gets its number within this call, from 1, and ``log_f`` its objective.

    Returns the number of evaluations and of logged improvements.
    """
    n = x.shape[0]
    used = 0
    logged = 0
    i, j = cursor[NEXT_I], cursor[NEXT_J]
    while used < budget and cursor[SCANNED] < size:
        f = value(x, state, i, j, data)
        used += 1
        cursor[SCANNED] += 1
        if f - f != 0.0:  # NaN or infinite.
            raise FloatingPointError("the incremental objective of a move is not finite")
        if f < record[BEST]:
            record[BEST] = f
            best_x[:] = x
            apply(best_x, i, j)
            log_at[logged] = used
            log_f[logged] = f
            logged += 1
        if steepest:
            if f < record[PICK]:
                record[PICK] = f
                cursor[PICK_I] = i
                cursor[PICK_J] = j
            if cursor[SCANNED] == size and record[PICK] < state[0] - gain:
                f = record[PICK]
                update(x, state, cursor[PICK_I], cursor[PICK_J], data)
                apply(x, cursor[PICK_I], cursor[PICK_J])
                state[0] = f
                cursor[SCANNED] = 0
                record[PICK] = np.inf
        elif f < state[0] - gain:
            update(x, state, i, j, data)
            apply(x, i, j)
            state[0] = f
            cursor[SCANNED] = 0
        i, j = next_move(n, i, j)
    cursor[NEXT_I] = i
    cursor[NEXT_J] = j
    return used, logged


def no_update(x: IntArray, state: FloatArray, i: int, j: int, data: Any) -> None:
    """The update of an objective that keeps nothing but its value."""


class DescentFunctions(NamedTuple):
    """The functions of :func:`descend`: two of the incremental objective and two of the neighbourhood."""

    value: Callable[..., Any]
    update: Callable[..., Any]
    next_move: Callable[..., Any]
    apply: Callable[..., Any]


class Descent(Protocol):
    """:func:`descend` with the functions of one problem and neighbourhood already in place."""

    def __call__(
        self,
        x: IntArray,
        state: FloatArray,
        best_x: IntArray,
        cursor: IntArray,
        record: FloatArray,
        size: int,
        budget: int,
        gain: float,
        steepest: bool,
        data: Any,
        log_at: IntArray,
        log_f: FloatArray,
        /,
    ) -> tuple[int, int]: ...


def reference_descent(functions: DescentFunctions) -> Descent:
    """The Python reference of :func:`descend` for these functions."""

    def run(
        x: IntArray,
        state: FloatArray,
        best_x: IntArray,
        cursor: IntArray,
        record: FloatArray,
        size: int,
        budget: int,
        gain: float,
        steepest: bool,
        data: Any,
        log_at: IntArray,
        log_f: FloatArray,
    ) -> tuple[int, int]:
        return descend(x, state, best_x, cursor, record, size, budget, gain, steepest, data, log_at, log_f, *functions)

    return run


__all__ = ["CURSOR_LENGTH", "RECORD_LENGTH", "Descent", "DescentFunctions", "descend", "no_update", "reference_descent"]
