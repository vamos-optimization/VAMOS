"""The best solution of a single-objective run and every improvement of it, seen where solutions are evaluated.

Every built-in algorithm evaluates through its :class:`~vamos.foundation.eval.EvaluationBackend`, so a backend that
watches the evaluated rows knows the best solution of the whole run, whatever the algorithm keeps in its population,
and the exact evaluation that found it. Development after 1.6.0: new.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, NamedTuple

import numpy as np
from numpy.typing import NDArray

from vamos.foundation.constraints.utils import compute_violation

from . import EvaluationBackend, EvaluationResult


class Improvement(NamedTuple):
    """An evaluation (counted from 1) whose solution was better than every earlier one."""

    evaluation: int
    objective: float
    violation: float


class IncumbentTracker:
    """The incumbent of a single-objective run, by the feasibility rule: less violation first, then a lower objective.

    The violation of a solution is the sum of the positive parts of its constraint values, 0 exactly when it is feasible.
    A tie keeps the earlier solution.
    """

    def __init__(self) -> None:
        self.evaluations = 0
        self.improvements: list[Improvement] = []
        self.X: NDArray[np.generic] | None = None
        self.G: NDArray[np.float64] | None = None

    @property
    def best(self) -> Improvement | None:
        """The last improvement, which describes the incumbent; ``None`` before the first evaluation."""
        return self.improvements[-1] if self.improvements else None

    def observe(self, X: NDArray[np.generic], F: NDArray[np.float64], G: NDArray[np.float64] | None) -> None:
        """Take a batch of evaluated solutions, in evaluation order."""
        objective = np.asarray(F, dtype=float)[:, 0]
        n = int(objective.shape[0])
        violation = compute_violation(G, n=n)
        best = self.best
        limit = (np.inf, np.inf) if best is None else (best.violation, best.objective)
        # Few rows beat the incumbent of the earlier batches; only among them can the order matter.
        candidates = np.flatnonzero((violation < limit[0]) | ((violation == limit[0]) & (objective < limit[1])))
        found = -1
        for row in candidates.tolist():
            key = (float(violation[row]), float(objective[row]))
            if key < limit:
                limit, found = key, row
                self.improvements.append(Improvement(self.evaluations + row + 1, key[1], key[0]))
        if found >= 0:
            self.X = np.array(np.asarray(X)[found], copy=True)
            self.G = None if G is None else np.array(np.asarray(G, dtype=float)[found], copy=True)
        self.evaluations += n

    def observe_moves(self, evaluations: int, found: NDArray[np.int64], objectives: NDArray[np.float64], X: NDArray[np.generic]) -> None:
        """Take a slice of a local search on a problem without constraints, which evaluated moves instead of solutions.

        ``found`` and ``objectives`` are the improvements of this record in it, each at its evaluation of the slice
        (from 1), and ``X`` is the solution of the last one.
        """
        for offset, objective in zip(found.tolist(), objectives.tolist(), strict=True):
            self.improvements.append(Improvement(self.evaluations + offset, objective, 0.0))
        if len(found):
            self.X = np.array(X, copy=True)
            self.G = None
        self.evaluations += int(evaluations)

    def state(self) -> dict[str, Any]:
        """What a resumed run needs to continue this record exactly."""
        return {
            "evaluations": self.evaluations,
            "improvements": [tuple(item) for item in self.improvements],
            "X": self.X,
            "G": self.G,
        }

    def restore(self, state: Mapping[str, Any]) -> None:
        """Continue the record of :meth:`state`."""
        self.evaluations = int(state["evaluations"])
        self.improvements = [Improvement(int(item[0]), float(item[1]), float(item[2])) for item in state["improvements"]]
        self.X = None if state["X"] is None else np.array(state["X"], copy=True)
        self.G = None if state["G"] is None else np.array(state["G"], dtype=float, copy=True)

    def resume_from_population(self, checkpoint: Mapping[str, Any]) -> None:
        """Start from the population of a checkpoint without a record: its best solution, found by its last evaluation at the latest.

        A checkpoint that does not hold a population leaves the record empty: the algorithm rejects it with its own error.
        """
        F, X, G = checkpoint.get("F"), checkpoint.get("X"), checkpoint.get("G")
        if F is None or X is None or np.ndim(F) != 2 or np.shape(F)[0] == 0 or np.shape(F)[0] != np.shape(X)[0]:
            return
        self.observe(np.asarray(X), np.asarray(F, dtype=float), None if G is None else np.asarray(G, dtype=float))
        used = int(checkpoint.get("n_eval", self.evaluations))
        self.improvements = [item._replace(evaluation=used) for item in self.improvements[-1:]]
        self.evaluations = used


class TrackingEvalBackend(EvaluationBackend):
    """A backend that evaluates with ``inner`` and shows every result to ``tracker``."""

    def __init__(self, inner: EvaluationBackend, tracker: IncumbentTracker) -> None:
        self.inner = inner
        self.tracker = tracker

    def evaluate(self, X: NDArray[np.generic], problem: Any) -> EvaluationResult:
        result = self.inner.evaluate(X, problem)
        self.tracker.observe(X, result.F, result.G)
        return result

    def close(self) -> None:
        self.inner.close()


__all__ = ["Improvement", "IncumbentTracker", "TrackingEvalBackend"]
