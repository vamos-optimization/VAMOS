"""MTS-LS1, a local search that moves one variable at a time.

Reference:
    L.-Y. Tseng and C. Chen, "Multiple Trajectory Search for Large Scale Global Optimization," 2008 IEEE Congress on
    Evolutionary Computation (CEC), pp. 3052-3059, 2008, doi:10.1109/CEC.2008.4631210. Local Search 1.

Development after 1.6.0: new.
"""

from __future__ import annotations

from typing import Any, Generic, Protocol, TypeVar

import numpy as np
from numpy.typing import NDArray

from vamos.engine.algorithm.components.single_objective import better

FloatArray = NDArray[np.float64]

# The shortest move, and the one that follows it, as shares of the range of each variable.
_SHORTEST_STEP = 1e-15
_RESTARTED_STEP = 0.4


class Evaluated(Protocol):
    """One evaluated solution: rows of variables, objectives and violations, the first of each."""

    X: NDArray[Any]
    F: FloatArray
    V: FloatArray


SolutionT = TypeVar("SolutionT", bound=Evaluated)


class CoordinateSearch(Generic[SolutionT]):
    """A solution that improves by moving each variable in turn: a step down and, if it is worse, half a step up.

    A pass over the variables that improves nothing halves the step; below 1e-15 of the range, it starts again from 0.4.
    The step and the variable that comes next last from one solution to another, so a search with few evaluations for each
    solution goes over all the variables too. A move that a bound cancels takes no evaluation.
    """

    solution: SolutionT

    def __init__(self, xl: FloatArray, xu: FloatArray, step: float) -> None:
        self._xl, self._xu = xl, xu
        self._range = xu - xl
        self._first_step = step
        self.reset()

    def reset(self) -> None:
        """Forget what the search has learnt: the step, and the variable that comes next."""
        self.step = self._first_step
        self._variable = 0
        self._upwards = False
        self._improved = False
        self._candidate: FloatArray | None = None

    def start(self, solution: SolutionT) -> None:
        """Search from ``solution``."""
        self.solution = solution
        self._upwards = False
        self._candidate = None

    def candidate(self) -> FloatArray | None:
        """The next solution to evaluate, as one row, the same one until :meth:`receive`; ``None`` when no variable can move."""
        if self._candidate is None:
            self._candidate = self._next()
        return self._candidate

    def receive(self, evaluated: SolutionT) -> None:
        """Take the evaluation of the candidate."""
        f, v = evaluated.F[0, 0], evaluated.V[0]
        best_f, best_v = self.solution.F[0, 0], self.solution.V[0]
        if better(v, f, best_v, best_f):
            self.solution = evaluated
            self._improved = True
            self._advance()
        elif self._upwards or (f == best_f and v == best_v):
            self._advance()
        else:
            self._upwards = True
        self._candidate = None

    def _next(self) -> FloatArray | None:
        x = self.solution.X[0]
        # A step goes from 0.4 to 1e-15 in 49 passes, so after 60 without a move no variable has where to go.
        for _ in range(60 * 2 * x.shape[0]):
            j = self._variable
            move = 0.5 * self.step if self._upwards else -self.step
            value = min(max(x[j] + move * self._range[j], self._xl[j]), self._xu[j])
            if value != x[j]:
                moved = np.array(x, dtype=np.float64)
                moved[j] = value
                return moved.reshape(1, -1)
            if self._upwards:
                self._advance()
            else:
                self._upwards = True
        return None

    def _advance(self) -> None:
        """Go to the next variable and, after the last one, to the next pass."""
        self._upwards = False
        self._variable += 1
        if self._variable == self._range.shape[0]:
            self._variable = 0
            if not self._improved:
                self.step *= 0.5
                if self.step < _SHORTEST_STEP:
                    self.step = _RESTARTED_STEP
            self._improved = False


__all__ = ["CoordinateSearch"]
