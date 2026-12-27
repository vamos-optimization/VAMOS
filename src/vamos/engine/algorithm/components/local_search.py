"""Descent of one solution to a local optimum of a neighbourhood. Development after 1.6.0: new."""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from vamos.foundation.constraints.utils import compute_violation
from vamos.foundation.eval import EvaluationBackend
from vamos.foundation.exceptions import ConfigurationError
from vamos.foundation.kernel.backend import KernelBackend
from vamos.foundation.kernel.local_descent import (
    CURSOR_LENGTH,
    NEXT_I,
    NEXT_J,
    PICK,
    PICK_I,
    PICK_J,
    RECORD_LENGTH,
    SCANNED,
    descent_loop,
)
from vamos.foundation.kernel.local_moves import Neighborhood

from .move_search import FloatArray, IntArray, MoveSearch

# Evaluations of one call of the loop: long enough to hide the call, short enough for its logs to stay small.
_SLICE = 4096


class LocalSearch(MoveSearch):
    """Descent of one solution over the moves of a neighbourhood, by first or best improvement.

    With an incremental objective (:class:`~vamos.foundation.problem.incremental.IncrementalObjective`), :meth:`run`
    evaluates moves in a kernel, compiled when ``kernel`` offers it. Otherwise each move is evaluated as a whole solution
    through ``eval_strategy``, and constraints follow the feasibility rule: less violation first, then a lower objective.

    A move must lower the objective by more than a fraction 1e-12 of it. Rounding makes the sum of the changes around a
    cycle of moves differ from zero, so a descent that took any decrease could go round forever.

    :meth:`ask` and :meth:`tell` do the same from outside, one or more neighbours at a time. One at a time, both ways
    evaluate the same moves and make the same ones, up to the rounding of the incremental objective.

    ``validate=True`` compares every incremental objective with the full evaluation, in Python: use it to test a problem.
    """

    def __init__(
        self,
        problem: Any,
        neighborhood: str | Neighborhood,
        *,
        improvement: Literal["first", "best"] = "first",
        kernel: KernelBackend | None = None,
        eval_strategy: EvaluationBackend | None = None,
        validate: bool = False,
    ) -> None:
        if improvement not in ("first", "best"):
            raise ConfigurationError(f"improvement must be 'first' or 'best', got {improvement!r}.")
        super().__init__(
            problem,
            neighborhood,
            descent_loop,
            lambda moves: (moves.next_move, moves.apply),
            slice_size=_SLICE,
            record_length=RECORD_LENGTH,
            kernel=kernel,
            eval_strategy=eval_strategy,
            validate=validate,
        )
        self._steepest = improvement == "best"
        self._cursor = np.zeros(CURSOR_LENGTH, dtype=np.int64)
        self._pick_violation = np.inf
        self._pick_constraints: FloatArray | None = None
        self._asked: list[tuple[int, int]] = []

    @property
    def at_optimum(self) -> bool:
        """Whether every move of the current solution has been evaluated and none improves it."""
        return self._x is not None and int(self._cursor[SCANNED]) >= self.size

    def start(self, x: NDArray[np.generic], objective: float | None = None, constraints: FloatArray | None = None) -> None:
        """Begin a descent from ``x``. Without its ``objective``, evaluate it, which costs one evaluation.

        ``constraints`` are the constraint values that come with a given ``objective``.
        """
        super().start(x, objective, constraints)
        self._cursor[:] = 0
        self._cursor[NEXT_I], self._cursor[NEXT_J] = self.neighborhood.first
        self._record[PICK] = self._pick_violation = np.inf
        self._asked = []

    def run(self, budget: int, *, batch_size: int = 1) -> int:
        """Go on with the descent for at most ``budget`` evaluations; stop before at a local optimum. Return those used.

        ``batch_size`` is the number of neighbours evaluated together without an incremental objective. With first
        improvement, those after an improving one in its batch are evaluated, and counted, but not used.
        """
        self._current()
        if self._asked:
            raise ConfigurationError("tell() the evaluation of the asked neighbours before run().")
        used = 0
        while used < budget and not self.at_optimum:
            if self._loop is None:
                X = self.ask(min(int(batch_size), budget - used))
                result = self.eval_strategy.evaluate(X, self.problem)
                self._take(result.F, result.G)
                used += X.shape[0]
            else:
                used += self._descend(min(_SLICE, budget - used))
        return used

    def ask(self, size: int = 1) -> IntArray:
        """The next neighbours to evaluate, one per row: ``size`` of them, or those left in the neighbourhood."""
        x = self._current()
        if size < 1:
            raise ConfigurationError("size must be at least 1.")
        if self._asked:
            raise ConfigurationError("tell() the evaluation of the asked neighbours before asking for more.")
        count = min(int(size), self.size - int(self._cursor[SCANNED]))
        X = np.repeat(x[None, :], count, axis=0)
        i, j = int(self._cursor[NEXT_I]), int(self._cursor[NEXT_J])
        for row in X:
            self.neighborhood.apply(row, i, j)
            self._asked.append((i, j))
            i, j = self.neighborhood.next_move(x.shape[0], i, j)
        return X

    def tell(self, eval_result: Any) -> None:
        """Take the evaluation of the neighbours of the last :meth:`ask`: ``F``, or a result with ``F`` and ``G``.

        Evaluate them with ``eval_strategy`` for the tracker of the run to see them.
        """
        self._take(*self._evaluated(eval_result, len(self._asked)))

    def _descend(self, budget: int) -> int:
        used, logged = self._call(
            self._x,
            self._state,
            self._best_x,
            self._cursor,
            self._record,
            self.size,
            budget,
            self._gain(),
            self._steepest,
            self._data,
            self._log_at,
            self._log_f,
        )
        self._count(used, logged)
        if self.at_optimum:
            self.settle()
        return int(used)

    def _take(self, F: FloatArray, G: FloatArray | None) -> None:
        """Scan evaluated neighbours in order, as the kernel does, and make the move that the improvement rule chooses."""
        n = self._current().shape[0]
        moves, self._asked = self._asked, []
        violations = compute_violation(G, n=len(moves))
        self._see_moves(moves, F, G, violations)
        gain = self._gain()
        self.evaluations += len(moves)
        rows = [None] * len(moves) if G is None else list(G)
        for move, f, violation, row in zip(moves, F[:, 0].tolist(), violations.tolist(), rows, strict=True):
            self._cursor[SCANNED] += 1
            self._cursor[NEXT_I], self._cursor[NEXT_J] = self.neighborhood.next_move(n, *move)
            if self._steepest:
                if (violation, f) < (self._pick_violation, self._record[PICK]):
                    self._pick_violation, self._record[PICK] = violation, f
                    self._cursor[PICK_I], self._cursor[PICK_J] = move
                    self._pick_constraints = row
                if not self.at_optimum:
                    continue
                move = (int(self._cursor[PICK_I]), int(self._cursor[PICK_J]))
                violation, f, row = self._pick_violation, float(self._record[PICK]), self._pick_constraints
            if violation < self._violation or (violation == self._violation and f < self._state[0] - gain):
                self._move(move, f, violation, row)
                self._cursor[SCANNED] = 0
                self._record[PICK] = self._pick_violation = np.inf
                return


__all__ = ["LocalSearch"]
