"""What a single-objective run records beyond its final rows: its best solution and, on request, its convergence."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, TypedDict

import numpy as np
from numpy.typing import NDArray

from vamos.foundation.constraints.utils import compute_violation
from vamos.foundation.eval.incumbent import IncumbentTracker
from vamos.foundation.exceptions import ResultSelectionError


class Incumbent(TypedDict):
    """The best solution that a single-objective run evaluated.

    ``value`` is its objective, also in ``F`` with shape ``(1,)``; ``violation`` is the sum of the positive parts of
    its constraint values ``G`` (``None`` without constraints), 0 exactly when it is ``feasible``; ``evaluations`` is
    the evaluation, counted from 1, that found it.
    """

    X: NDArray[np.generic]
    F: NDArray[np.float64]
    G: NDArray[np.float64] | None
    value: float
    violation: float
    feasible: bool
    evaluations: int


@dataclass(frozen=True, eq=False)
class SearchTrace:
    """Every improvement of the best solution of a single-objective run, at the exact evaluation that found it.

    ``evaluations``, ``objective`` and ``violation`` have one entry per improvement, in order: the evaluation, counted
    from 1, and the objective and constraint violation of the new best solution. Between two entries the best solution
    does not change, so the trace gives the best value after any number of evaluations up to ``n_evaluations``, the
    evaluations of the run. A solution is better with less violation or, at equal violation, a lower objective, so the
    objective can rise while the violation falls.

    Development after 1.6.0: new.
    """

    evaluations: NDArray[np.int64]
    objective: NDArray[np.float64]
    violation: NDArray[np.float64]
    n_evaluations: int

    def __len__(self) -> int:
        return int(self.evaluations.shape[0])

    def value_at(self, evaluations: int) -> float:
        """The best feasible objective after ``evaluations`` evaluations; ``inf`` while no solution is feasible.

        After ``n_evaluations`` the run says nothing, so a larger number raises ``ResultSelectionError``.
        """
        if evaluations > self.n_evaluations:
            raise ResultSelectionError(f"The run stopped after {self.n_evaluations} evaluations; its value at {evaluations} is unknown.")
        index = int(np.searchsorted(self.evaluations, evaluations, side="right")) - 1
        if index < 0 or self.violation[index] > 0.0:
            return float("inf")
        return float(self.objective[index])

    def evaluations_to(self, target: float) -> int | None:
        """The evaluations the run needed for a feasible solution with an objective of at most ``target``.

        ``None`` when it never reached the target.
        """
        reached = np.flatnonzero((self.violation == 0.0) & (self.objective <= target))
        return int(self.evaluations[reached[0]]) if reached.size else None


def add_search_record(result: dict[str, Any], tracker: IncumbentTracker, *, trace: bool) -> dict[str, Any]:
    """``result`` with the run's ``incumbent``, its ``trace`` on request, and the record in its checkpoint."""
    record = dict(result)
    best = tracker.best
    if best is not None and tracker.X is not None:
        record["incumbent"] = build_incumbent(tracker.X, best.objective, tracker.G, best.evaluation)
    if trace:
        items = tracker.improvements
        record["trace"] = SearchTrace(
            evaluations=np.array([item.evaluation for item in items], dtype=np.int64),
            objective=np.array([item.objective for item in items], dtype=np.float64),
            violation=np.array([item.violation for item in items], dtype=np.float64),
            n_evaluations=tracker.evaluations,
        )
    checkpoint = record.get("checkpoint")
    if isinstance(checkpoint, Mapping):
        record["checkpoint"] = {**checkpoint, "incumbent_record": tracker.state()}
    return record


def build_incumbent(X: NDArray[np.generic], value: float, G: NDArray[np.float64] | None, evaluations: int) -> Incumbent:
    violation = 0.0 if G is None else float(compute_violation(G[None, :])[0])
    return {
        "X": X,
        "F": np.array([value], dtype=np.float64),
        "G": G,
        "value": float(value),
        "violation": violation,
        "feasible": violation == 0.0,
        "evaluations": int(evaluations),
    }


__all__ = ["Incumbent", "SearchTrace", "add_search_record", "build_incumbent"]
