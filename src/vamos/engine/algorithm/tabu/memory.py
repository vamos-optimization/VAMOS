"""The best allowed move of one solution, again and again. Development after 1.6.0: new."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from vamos.engine.algorithm.components.move_search import FloatArray, IntArray, MoveSearch
from vamos.foundation.constraints.utils import compute_violation
from vamos.foundation.eval import EvaluationBackend
from vamos.foundation.exceptions import ConfigurationError
from vamos.foundation.kernel.backend import KernelBackend
from vamos.foundation.kernel.local_moves import Neighborhood
from vamos.foundation.kernel.tabu import (
    ASPIRED,
    CLOCK,
    CURSOR_LENGTH,
    LEVEL,
    MADE,
    NEXT_I,
    NEXT_J,
    NONE,
    PICK,
    PICK_I,
    PICK_J,
    PICK_LEFT,
    PICK_RANK,
    RECORD_LENGTH,
    SCANNED,
    TABU,
    goes_before,
    tabu_loop,
    tabu_rank,
)

# Evaluations of one call of the loop: long enough to hide the call, short enough for its logs to stay small.
_SLICE = 4096
# Neighbours evaluated together without an incremental objective.
_ROWS = 1024
# Whole solutions evaluated between two checks of the stop conditions of a run: as many as a small population, together.
_STOP_ROWS = 64


class TabuSearch(MoveSearch):
    """A search that evaluates the whole neighbourhood of its solution and makes the best move that its memory allows.

    That move may worsen the solution, so the search leaves its local optima. The memory keeps it from going back: a move
    is *tabu* when both attributes that it gives the solution (see
    :class:`~vamos.foundation.kernel.local_moves.Neighborhood`) left it within the last ``tenure`` moves. Each tenure is
    a random integer of ``tenures`` and lasts ``period`` moves, twice the largest one.

    A tabu move is made all the same, the *aspiration*, when its solution is better than every one evaluated before. With
    ``age``, so is any move that gives attributes that the solution did not have for that many moves, before the others.
    When every move is tabu, the first that will stop being so is made, as if the search had waited for it.

    With constraints, less violation comes first and then a lower objective, both to choose a move and for the aspiration.
    """

    def __init__(
        self,
        problem: Any,
        neighborhood: str | Neighborhood,
        tenures: tuple[int, int],
        *,
        age: int | None = None,
        kernel: KernelBackend | None = None,
        eval_strategy: EvaluationBackend | None = None,
        validate: bool = False,
    ) -> None:
        super().__init__(
            problem,
            neighborhood,
            tabu_loop,
            lambda moves: (moves.next_move, moves.apply, moves.lost, moves.gained, tabu_rank, goes_before),
            slice_size=_SLICE,
            record_length=RECORD_LENGTH,
            kernel=kernel,
            eval_strategy=eval_strategy,
            validate=validate,
        )
        if not 0 <= tenures[0] <= tenures[1]:
            raise ConfigurationError(f"tenures must be two integers, 0 <= first <= second; got {tenures!r}.")
        self.tenures = tenures
        self.period = max(1, 2 * tenures[1])
        self.tenure = tenures[0]
        self._age = 0 if age is None else int(age)
        self._cursor = np.zeros(CURSOR_LENGTH, dtype=np.int64)
        self._memory = np.zeros(self.neighborhood.memory_shape(int(problem.n_var)), dtype=np.int64)
        self._pick_violation = np.inf
        self._pick_constraints: FloatArray | None = None
        self._level_violation = np.inf
        self._drawn = 0
        self._asked: list[tuple[int, int]] = []

    @property
    def stop_interval(self) -> int:
        """The evaluations that a run makes between two checks of its stop conditions."""
        return _STOP_ROWS if self._loop is None else super().stop_interval

    @property
    def moves(self) -> int:
        """The moves made since :meth:`start`."""
        return int(self._cursor[MADE])

    @property
    def left_in_period(self) -> int:
        """The evaluations until the next change of tenure."""
        return (self.period - self.moves % self.period) * self.size - int(self._cursor[SCANNED])

    def start(self, x: NDArray[np.generic], objective: float | None = None, constraints: FloatArray | None = None) -> None:
        """Begin at ``x`` with an empty memory. Without its ``objective``, evaluate it, which costs one evaluation."""
        super().start(x, objective, constraints)
        self._cursor[:] = 0
        self._cursor[NEXT_I], self._cursor[NEXT_J] = self.neighborhood.first
        self._cursor[PICK_RANK], self._cursor[CLOCK] = NONE, 1
        self._memory[:] = 0
        self._drawn, self._asked = 0, []
        self._begin_iteration()

    def run(self, budget: int, rng: np.random.Generator) -> int:
        """Evaluate ``budget`` moves and return how many they were."""
        self._current()
        if self._asked:
            raise ConfigurationError("tell() the evaluation of the asked neighbours before run().")
        used = 0
        while used < budget:
            if self._loop is None:
                X = self.ask(rng, budget - used)
                result = self.eval_strategy.evaluate(X, self.problem)
                self._take(result.F, result.G)
                used += X.shape[0]
            else:
                self._draw_tenure(rng)
                used += self._search(min(_SLICE, budget - used, self.left_in_period))
        return used

    def ask(self, rng: np.random.Generator, size: int = _ROWS) -> IntArray:
        """The next neighbours to evaluate, one per row: ``size`` of them, or those left in the neighbourhood, up to 1024."""
        x = self._current()
        if size < 1:
            raise ConfigurationError("size must be at least 1.")
        if self._asked:
            raise ConfigurationError("tell() the evaluation of the asked neighbours before asking for more.")
        self._draw_tenure(rng)
        X = np.repeat(x[None, :], min(int(size), _ROWS, self.size - int(self._cursor[SCANNED])), axis=0)
        i, j = int(self._cursor[NEXT_I]), int(self._cursor[NEXT_J])
        for row in X:
            self.neighborhood.apply(row, i, j)
            self._asked.append((i, j))
            i, j = self.neighborhood.next_move(x.shape[0], i, j)
        self._cursor[NEXT_I], self._cursor[NEXT_J] = i, j
        return X

    def tell(self, eval_result: Any) -> None:
        """Take the evaluation of the neighbours of the last :meth:`ask`: ``F``, or a result with ``F`` and ``G``."""
        self._take(*self._evaluated(eval_result, len(self._asked)))

    def _draw_tenure(self, rng: np.random.Generator) -> None:
        """Choose another tenure when one has lasted its period."""
        due = 1 + self.moves // self.period
        if due > self._drawn:
            self.tenure = int(rng.integers(self.tenures[0], self.tenures[1] + 1))
            self._drawn = due

    def _search(self, budget: int) -> int:
        used, logged = self._call(
            self._x,
            self._state,
            self._best_x,
            self._cursor,
            self._record,
            self._memory,
            self.tenure,
            self._age,
            self.size,
            budget,
            self._gain(),
            self._data,
            self._log_at,
            self._log_f,
        )
        self._count(used, logged)
        return int(used)

    def _take(self, F: FloatArray, G: FloatArray | None) -> None:
        """Compare evaluated neighbours in order, as the loop does, and make the best move once all are evaluated."""
        x = self._current()
        moves, self._asked = self._asked, []
        violations = compute_violation(G, n=len(moves))
        self._see_moves(moves, F, G, violations)
        self.evaluations += len(moves)
        rows = [None] * len(moves) if G is None else list(G)
        cursor, record = self._cursor, self._record
        for move, f, violation, row in zip(moves, F[:, 0].tolist(), violations.tolist(), rows, strict=True):
            gained = self.neighborhood.gained(x, *move)
            rank, left = tabu_rank(self._memory, *gained, int(cursor[CLOCK]), self.tenure, self._age)
            if (violation, f) < (self._level_violation, record[LEVEL]):
                rank = ASPIRED
            pick = int(cursor[PICK_RANK]), int(cursor[PICK_LEFT])
            # The violation decides before the objective, so it takes its place in the comparison when it differs.
            ours, chosen = (f, float(record[PICK])) if violation == self._pick_violation else (violation, self._pick_violation)
            if goes_before(rank, left, ours, *pick, chosen):
                record[PICK], self._pick_violation, self._pick_constraints = f, violation, row
                cursor[PICK_I], cursor[PICK_J] = move
                cursor[PICK_RANK], cursor[PICK_LEFT] = rank, left
        cursor[SCANNED] += len(moves)
        if cursor[SCANNED] == self.size:
            self._make_pick(x)

    def _make_pick(self, x: IntArray) -> None:
        cursor = self._cursor
        move = int(cursor[PICK_I]), int(cursor[PICK_J])
        if cursor[PICK_RANK] == TABU:
            cursor[CLOCK] = cursor[PICK_LEFT] + self.tenure + 1
        a, b, c, d = self.neighborhood.lost(x, *move)
        self._memory[a, b] = self._memory[c, d] = cursor[CLOCK]
        self._move(move, float(self._record[PICK]), self._pick_violation, self._pick_constraints)
        cursor[SCANNED], cursor[PICK_RANK] = 0, NONE
        cursor[CLOCK] += 1
        cursor[MADE] += 1
        self._begin_iteration()

    def _begin_iteration(self) -> None:
        """No move is chosen yet, and the best solution so far is the one to improve for the aspiration."""
        best = self.best
        self._record[PICK] = self._pick_violation = np.inf
        self._record[LEVEL], self._level_violation = best.objective - self._gain(), best.violation


__all__ = ["TabuSearch"]
