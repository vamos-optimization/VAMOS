"""Descent of one solution to a local optimum of a neighbourhood, with an exact evaluation budget.

One evaluation is one move whose objective is computed, made or not and incremental or not; making a move already
evaluated costs none. Every improvement of the best solution of the run reaches the run's
:class:`~vamos.foundation.eval.incumbent.IncumbentTracker` at the evaluation that found it. Development after 1.6.0: new.
"""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from vamos.engine.algorithm.components.evaluation import extract_evaluation_arrays
from vamos.foundation.constraints.utils import compute_violation
from vamos.foundation.encoding import normalize_encoding
from vamos.foundation.eval import EvaluationBackend
from vamos.foundation.eval.backends import SerialEvalBackend
from vamos.foundation.eval.incumbent import IncumbentTracker, TrackingEvalBackend
from vamos.foundation.eval.population import evaluate_population_with_constraints
from vamos.foundation.exceptions import ConfigurationError, EvaluationError
from vamos.foundation.kernel.backend import KernelBackend
from vamos.foundation.kernel.local_descent import (
    BEST,
    CURSOR_LENGTH,
    NEXT_I,
    NEXT_J,
    PICK,
    PICK_I,
    PICK_J,
    RECORD_LENGTH,
    SCANNED,
    Descent,
    DescentFunctions,
    reference_descent,
)
from vamos.foundation.kernel.local_moves import Neighborhood, neighborhoods
from vamos.foundation.problem.incremental import IncrementalObjective, incremental_objective

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]

# A move must lower the objective by more than this fraction of it. Rounding makes the sum of the changes around a
# cycle of moves differ from zero, so a descent that took any decrease could go round forever.
_MIN_GAIN = 1e-12
# An incremental objective may drift from the full one by rounding; beyond this fraction, one of them is wrong.
_DRIFT = 1e-7
# Evaluations of one call of the kernel: long enough to hide the call, short enough for its logs to stay small.
_SLICE = 4096
# Moves evaluated in the kernel between two checks of the stop conditions of a run: some milliseconds.
_STOP_INTERVAL = 65536


class LocalSearch:
    """Descent of one solution over the moves of a neighbourhood, by first or best improvement.

    With an incremental objective (:class:`IncrementalObjective`), :meth:`run` evaluates moves in a kernel, compiled
    when ``kernel`` offers it. Otherwise each move is evaluated as a whole solution through ``eval_strategy``, and
    constraints follow the feasibility rule: less violation first, then a lower objective.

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
        if int(problem.n_obj) != 1:
            raise ConfigurationError(f"A local search needs a problem with one objective; this one has {problem.n_obj}.")
        if improvement not in ("first", "best"):
            raise ConfigurationError(f"improvement must be 'first' or 'best', got {improvement!r}.")
        self.problem = problem
        self.neighborhood = _resolve_neighborhood(neighborhood, problem)
        self.eval_strategy: EvaluationBackend = SerialEvalBackend() if eval_strategy is None else eval_strategy
        self.size = self.neighborhood.size(int(problem.n_var))
        self.evaluations = 0
        self._steepest = improvement == "best"
        self._tracker: IncumbentTracker | None = self.eval_strategy.tracker if isinstance(self.eval_strategy, TrackingEvalBackend) else None
        self._incremental = incremental_objective(problem, self.neighborhood.name)
        self._descent = None if self._incremental is None else self._build_descent(self._incremental, kernel, validate)
        self._data = () if self._incremental is None else tuple(_as_kernel_data(item) for item in self._incremental.data)
        self._x: IntArray | None = None
        self._state = np.zeros(1)
        self._violation = 0.0
        self._constraints: FloatArray | None = None
        self._cursor = np.zeros(CURSOR_LENGTH, dtype=np.int64)
        self._record = np.full(RECORD_LENGTH, np.inf)
        self._best_x = np.zeros(int(problem.n_var), dtype=np.int64)
        self._pick_violation = np.inf
        self._pick_constraints: FloatArray | None = None
        self._asked: list[tuple[int, int]] = []
        self._log_at = np.zeros(_SLICE, dtype=np.int64)
        self._log_f = np.zeros(_SLICE)

    @property
    def x(self) -> IntArray:
        """A copy of the current solution."""
        return self._current().copy()

    @property
    def objective(self) -> float:
        """The objective of the current solution."""
        return float(self._state[0])

    @property
    def violation(self) -> float:
        """The constraint violation of the current solution, 0 when it is feasible."""
        return self._violation

    @property
    def constraints(self) -> FloatArray | None:
        """The constraint values of the current solution, ``None`` without constraints."""
        return None if self._constraints is None else self._constraints.copy()

    @property
    def stop_interval(self) -> int:
        """The evaluations that a run makes between two checks of its stop conditions.

        Without an incremental objective, each evaluation is a whole solution, which may take any time.
        """
        return 1 if self._descent is None else _STOP_INTERVAL

    @property
    def at_optimum(self) -> bool:
        """Whether every move of the current solution has been evaluated and none improves it."""
        return self._x is not None and int(self._cursor[SCANNED]) >= self.size

    @property
    def pick(self) -> tuple[IntArray, float, FloatArray | None] | None:
        """The best neighbour evaluated since the last move, with its objective and its constraint values.

        It is where a steepest descent would move if its scan ended now; ``None`` with first improvement.
        """
        if not self._steepest or self._record[PICK] == np.inf:
            return None
        x = self.x
        self.neighborhood.apply(x, int(self._cursor[PICK_I]), int(self._cursor[PICK_J]))
        constraints = self._pick_constraints
        return x, float(self._record[PICK]), None if constraints is None else np.array(constraints, dtype=float)

    def start(self, x: NDArray[np.generic], objective: float | None = None, constraints: FloatArray | None = None) -> None:
        """Begin a descent from ``x``. Without its ``objective``, evaluate it, which costs one evaluation.

        ``constraints`` are the constraint values that come with a given ``objective``.
        """
        row = np.array(x, dtype=np.int64).ravel()
        if row.shape[0] != int(self.problem.n_var):
            raise ConfigurationError(f"The solution has {row.shape[0]} variables; the problem has {self.problem.n_var}.")
        if objective is None:
            result = self.eval_strategy.evaluate(row[None, :], self.problem)
            objective, constraints = float(result.F[0, 0]), result.G
            self.evaluations += 1
        self._x = row
        self._constraints = None if constraints is None else np.array(constraints, dtype=float).reshape(-1)
        self._violation = float(compute_violation(None if self._constraints is None else self._constraints[None, :], n=1)[0])
        self._state = np.array([float(objective)]) if self._incremental is None else self._incremental.initial_state(row, objective)
        self._cursor[:] = 0
        self._cursor[NEXT_I], self._cursor[NEXT_J] = self.neighborhood.first
        self._record[PICK] = self._pick_violation = np.inf
        self._asked = []
        if self._tracker is None or self._tracker.best is None:
            self._record[BEST] = min(float(self._record[BEST]), float(objective))
        else:
            self._record[BEST] = self._tracker.best.objective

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
            if self._descent is None:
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
        F, G = extract_evaluation_arrays(
            eval_result,
            "feasibility",
            int(getattr(self.problem, "n_constraints", 0) or 0),
            algorithm="LocalSearch",
            n_rows=len(self._asked),
            n_obj=1,
        )
        if not np.isfinite(F).all():
            raise EvaluationError("The objective of a neighbour is not finite.")
        self._take(F, G)

    def settle(self) -> None:
        """Replace the incremental objective of the current solution by the full one, which is not counted.

        Raises ``EvaluationError`` when they differ by more than rounding. A descent does this at each local optimum.
        """
        if self._incremental is None:
            return
        x = self._current()
        full = _full_objective(self.problem, x)
        _check_same(self.problem, self.neighborhood.name, "the current solution", float(self._state[0]), full)
        self._state = self._incremental.initial_state(x, full)

    def _current(self) -> IntArray:
        if self._x is None:
            raise ConfigurationError("The local search has no solution yet.", suggestion="Call start(x) first.")
        return self._x

    def _gain(self) -> float:
        return _MIN_GAIN * max(1.0, abs(float(self._state[0])))

    def _descend(self, budget: int) -> int:
        assert self._descent is not None and self._x is not None
        try:
            used, logged = self._descent(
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
        except FloatingPointError as exc:
            raise EvaluationError(f"{type(self.problem).__name__}, neighbourhood '{self.neighborhood.name}': {exc}.") from exc
        self.evaluations += used
        if self._tracker is not None:
            self._tracker.observe_moves(used, self._log_at[:logged], self._log_f[:logged], self._best_x)
        if self.at_optimum:
            self.settle()
        return used

    def _take(self, F: FloatArray, G: FloatArray | None) -> None:
        """Scan evaluated neighbours in order, as the kernel does, and make the move that the improvement rule chooses."""
        x = self._current()
        moves, self._asked = self._asked, []
        violations = compute_violation(G, n=len(moves))
        gain = self._gain()
        self.evaluations += len(moves)
<<<<<<< HEAD
        rows = [None] * len(moves) if G is None else list(G)
        for move, f, violation, row in zip(moves, F[:, 0].tolist(), violations.tolist(), rows, strict=True):
=======
        if self._descent is not None and moves:  # What the kernel must improve from now on.
            self._record[BEST] = min(float(self._record[BEST]), float(F.min()))
        for move, f, violation in zip(moves, F[:, 0].tolist(), violations.tolist(), strict=True):
>>>>>>> feat/local-search-moves
            self._cursor[SCANNED] += 1
            self._cursor[NEXT_I], self._cursor[NEXT_J] = self.neighborhood.next_move(x.shape[0], *move)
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
                self._constraints = None if row is None else np.array(row, dtype=float)
                self._move(x, move, f, violation)
                return

    def _move(self, x: IntArray, move: tuple[int, int], objective: float, violation: float) -> None:
        if self._incremental is not None:
            self._incremental.update(x, self._state, *move, self._data)
        self.neighborhood.apply(x, *move)
        self._state[0] = objective
        self._violation = violation
        self._cursor[SCANNED] = 0
        self._record[PICK] = self._pick_violation = np.inf

    def _build_descent(self, incremental: IncrementalObjective, kernel: KernelBackend | None, validate: bool) -> Descent:
        moves = self.neighborhood
        functions = DescentFunctions(incremental.value, incremental.update, moves.next_move, moves.apply)
        if validate:
            return reference_descent(functions._replace(value=self._checked(incremental.value)))
        compiled = None if kernel is None else kernel.local_descent(functions)
        return reference_descent(functions) if compiled is None else compiled

    def _checked(self, value: Any) -> Any:
        def checked(x: IntArray, state: FloatArray, i: int, j: int, data: Any) -> float:
            found = float(value(x, state, i, j, data))
            neighbour = x.copy()
            self.neighborhood.apply(neighbour, i, j)
            _check_same(self.problem, self.neighborhood.name, f"move ({i}, {j})", found, _full_objective(self.problem, neighbour))
            return found

        return checked


def _resolve_neighborhood(neighborhood: str | Neighborhood, problem: Any) -> Neighborhood:
    if isinstance(neighborhood, str):
        if neighborhood not in neighborhoods():
            raise ConfigurationError(f"Unknown neighbourhood '{neighborhood}'.", suggestion=f"Available: {', '.join(neighborhoods())}.")
        neighborhood = neighborhoods()[neighborhood]
    encoding = normalize_encoding(getattr(problem, "encoding", "real"))
    if encoding not in neighborhood.encodings:
        raise ConfigurationError(
            f"Neighbourhood '{neighborhood.name}' moves {' or '.join(neighborhood.encodings)} solutions; the problem is {encoding}."
        )
    return neighborhood


def _as_kernel_data(item: Any) -> Any:
    return np.ascontiguousarray(item) if isinstance(item, np.ndarray) else item


def _full_objective(problem: Any, x: IntArray) -> float:
    F, _ = evaluate_population_with_constraints(problem, x[None, :])
    return float(F[0, 0])


def _check_same(problem: Any, neighborhood: str, what: str, incremental: float, full: float) -> None:
    if abs(incremental - full) > _DRIFT * max(1.0, abs(full)):
        raise EvaluationError(
            f"{type(problem).__name__}: the incremental objective of neighbourhood '{neighborhood}' gives {incremental!r} "
            f"for {what}; the full evaluation gives {full!r}.",
            suggestion="Compare them move by move with LocalSearch(..., validate=True).",
        )


__all__ = ["LocalSearch"]
