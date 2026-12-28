"""What the searches that follow one solution by its moves share, with an exact evaluation budget.

One evaluation is one move whose objective is computed, made or not and incremental or not; making a move already
evaluated costs none. Every improvement of the best solution of the run reaches the run's
:class:`~vamos.foundation.eval.incumbent.IncumbentTracker` at the evaluation that found it. Development after 1.6.0: new.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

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
from vamos.foundation.kernel.local_moves import Neighborhood, neighborhoods
from vamos.foundation.problem.incremental import incremental_objective

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]

# An incremental objective may drift from the full one by rounding; beyond this fraction, one of them is wrong.
_DRIFT = 1e-7
# A change of the objective below this fraction of it may be the rounding of its increments.
_ROUNDING = 1e-12
# Moves evaluated in the loop between two checks of the stop conditions of a run: some milliseconds.
_STOP_INTERVAL = 65536


def _rounding(objective: float) -> float:
    return _ROUNDING * max(1.0, abs(objective))


@dataclass(frozen=True)
class Solution:
    """A solution with its objective, its constraint values and its violation."""

    x: IntArray
    objective: float
    constraints: FloatArray | None = None
    violation: float = 0.0

    def better_than(self, other: Solution) -> bool:
        """By the feasibility rule, less violation first and then a lower objective; a tie is not better."""
        return (self.violation, self.objective) < (other.violation, other.objective)

    def improves(self, other: Solution) -> bool:
        """Like :meth:`better_than`, but by more than the rounding of the objective.

        Two arrays of the same closed tour add its distances in a different order, so their lengths may differ a little.
        """
        return (self.violation, self.objective + _rounding(self.objective)) < (other.violation, other.objective)


class MoveSearch:
    """One solution, the moves of a neighbourhood and how to evaluate and make them.

    With an incremental objective (:class:`~vamos.foundation.problem.incremental.IncrementalObjective`), the moves are
    evaluated in the loop of ``build``, compiled when ``kernel`` offers it. Otherwise each move is evaluated as a whole
    solution through ``eval_strategy``.

    A subclass gives ``build``, a function that takes the value and the update of the incremental objective and the
    functions that ``select`` takes from the neighbourhood, and returns a loop. ``slice_size`` is the largest number of
    evaluations of one call of that loop. ``validate=True`` compares every incremental objective with the full one.
    """

    def __init__(
        self,
        problem: Any,
        neighborhood: str | Neighborhood,
        build: Callable[..., Callable[..., Any]],
        select: Callable[[Neighborhood], tuple[Callable[..., Any], ...]],
        *,
        slice_size: int,
        record_length: int,
        kernel: KernelBackend | None = None,
        eval_strategy: EvaluationBackend | None = None,
        validate: bool = False,
    ) -> None:
        if int(problem.n_obj) != 1:
            raise ConfigurationError(f"A search by moves needs a problem with one objective; this one has {problem.n_obj}.")
        self.problem = problem
        self.neighborhood = _resolve_neighborhood(neighborhood, problem)
        self.eval_strategy: EvaluationBackend = SerialEvalBackend() if eval_strategy is None else eval_strategy
        self.size = self.neighborhood.size(int(problem.n_var))
        self.evaluations = 0
        self._tracker: IncumbentTracker | None = self.eval_strategy.tracker if isinstance(self.eval_strategy, TrackingEvalBackend) else None
        self._incremental = incremental_objective(problem, self.neighborhood.name)
        self._loop: Callable[..., Any] | None = None
        self._data: tuple[Any, ...] = ()
        if self._incremental is not None:
            value = self._checked(self._incremental.value) if validate else self._incremental.value
            functions = (value, self._incremental.update, *select(self.neighborhood))
            compiled = None if kernel is None or validate else kernel.move_loop(build, functions)
            self._loop = build(*functions) if compiled is None else compiled
            self._data = tuple(np.ascontiguousarray(item) if isinstance(item, np.ndarray) else item for item in self._incremental.data)
        self._x: IntArray | None = None
        self._state = np.zeros(1)
        self._violation = 0.0
        self._constraints: FloatArray | None = None
        self._best: Solution | None = None
        # The first entry of the record is the best objective of the run, of the solution ``_best_x``, for the loop; the
        # loop of each subclass defines the others.
        self._record = np.full(record_length, np.inf)
        self._best_x = np.zeros(int(problem.n_var), dtype=np.int64)
        self._log_at = np.zeros(slice_size, dtype=np.int64)
        self._log_f = np.zeros(slice_size)

    @property
    def stop_interval(self) -> int:
        """The evaluations that a run makes between two checks of its stop conditions.

        Without an incremental objective, each evaluation is a whole solution, which may take any time.
        """
        return 1 if self._loop is None else _STOP_INTERVAL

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
    def solution(self) -> Solution:
        """The current solution."""
        return Solution(self.x, self.objective, self.constraints, self.violation)

    @property
    def best(self) -> Solution:
        """The best solution evaluated so far, whether or not the search moved to it."""
        assert self._best is not None
        if self._loop is not None and self._record[0] < self._best.objective:
            self._best = Solution(self._best_x.copy(), float(self._record[0]))
        return self._best

    def start(self, x: NDArray[np.generic], objective: float | None = None, constraints: FloatArray | None = None) -> None:
        """Take ``x`` as the current solution. Without its ``objective``, evaluate it, which costs one evaluation.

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
        self._see(self.solution)
        known = None if self._tracker is None else self._tracker.best
        if self._loop is not None and known is not None and known.objective < self._record[0]:
            # The run has a better solution from elsewhere: only what improves it is an improvement of the run.
            assert self._tracker is not None and self._tracker.X is not None
            self._best_x[:], self._record[0] = self._tracker.X, known.objective

    def settle(self) -> None:
        """Replace the incremental objective of the current solution by the full one, which is not counted.

        Raises ``EvaluationError`` when they differ by more than rounding.
        """
        if self._incremental is None:
            return
        x = self._current()
        full = _full_objective(self.problem, x)
        _check_same(self.problem, self.neighborhood.name, "the current solution", float(self._state[0]), full)
        self._state = self._incremental.initial_state(x, full)

    def _current(self) -> IntArray:
        if self._x is None:
            raise ConfigurationError("The search has no solution yet.", suggestion="Call start(x) first.")
        return self._x

    def _see(self, found: Solution) -> None:
        """Take an evaluated solution as the best one when it is."""
        if self._best is None or found.better_than(self.best):
            self._best = found
            if self._loop is not None:
                self._best_x[:], self._record[0] = found.x, found.objective

    def _see_moves(self, moves: list[tuple[int, int]], F: FloatArray, G: FloatArray | None, violations: FloatArray) -> None:
        """Take the best of some evaluated neighbours of the current solution as the best solution when it is."""
        if not moves:  # The neighbours of a local optimum have all been evaluated.
            return
        row = 0 if len(moves) == 1 else int(np.lexsort((F[:, 0], violations))[0])
        objective, violation = float(F[row, 0]), float(violations[row])
        if (violation, objective) < (self.best.violation, self.best.objective):
            x = self.x
            self.neighborhood.apply(x, *moves[row])
            self._see(Solution(x, objective, None if G is None else np.array(G[row], dtype=float), violation))

    def _gain(self) -> float:
        return _rounding(float(self._state[0]))

    def _call(self, *arguments: Any) -> Any:
        """Call the loop with these arguments."""
        assert self._loop is not None
        try:
            return self._loop(*arguments)
        except FloatingPointError as exc:
            raise EvaluationError(f"{type(self.problem).__name__}, neighbourhood '{self.neighborhood.name}': {exc}.") from exc

    def _count(self, used: int, logged: int) -> None:
        """Count the evaluations of a call of the loop and hand the improvements in its log to the tracker."""
        self.evaluations += used
        if self._tracker is not None:
            self._tracker.observe_moves(used, self._log_at[:logged], self._log_f[:logged], self._best_x)

    def _evaluated(self, eval_result: Any, rows: int) -> tuple[FloatArray, FloatArray | None]:
        """``F`` and ``G`` of the evaluation of ``rows`` neighbours, checked."""
        n_constraints = int(getattr(self.problem, "n_constraints", 0) or 0)
        F, G = extract_evaluation_arrays(eval_result, "feasibility", n_constraints, algorithm=type(self).__name__, n_rows=rows, n_obj=1)
        if not np.isfinite(F).all():
            raise EvaluationError("The objective of a neighbour is not finite.")
        return F, G

    def _move(self, move: tuple[int, int], objective: float, violation: float, constraints: FloatArray | None) -> None:
        """Make an evaluated move."""
        x = self._current()
        if self._incremental is not None:
            self._incremental.update(x, self._state, *move, self._data)
        self.neighborhood.apply(x, *move)
        self._state[0] = objective
        self._violation = violation
        self._constraints = None if constraints is None else np.array(constraints, dtype=float)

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


__all__ = ["MoveSearch", "Solution"]
