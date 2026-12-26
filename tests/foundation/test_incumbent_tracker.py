"""The record of the best solution of a single-objective run, taken where solutions are evaluated."""

from __future__ import annotations

import numpy as np
import pytest

from vamos.foundation.eval.backends import SerialEvalBackend
from vamos.foundation.eval.incumbent import IncumbentTracker, TrackingEvalBackend
from vamos.foundation.problem.builder import make_problem


def _reference(F: np.ndarray, G: np.ndarray | None) -> list[tuple[int, float, float]]:
    """The improvements by their definition, one evaluation at a time."""
    best = (np.inf, np.inf)
    found = []
    for index, value in enumerate(F[:, 0]):
        violation = 0.0 if G is None else float(np.maximum(G[index], 0.0).sum())
        if (violation, value) < best:
            best = (violation, float(value))
            found.append((index + 1, float(value), violation))
    return found


@pytest.mark.parametrize("constrained", [False, True])
@pytest.mark.parametrize("batch", [1, 7, 200])
def test_the_record_does_not_depend_on_the_batches(constrained: bool, batch: int) -> None:
    rng = np.random.default_rng(3)
    X = rng.random((200, 3))
    F = np.round(rng.random((200, 1)), 2)  # rounded, so that there are ties
    G = np.round(rng.normal(0.8, 0.5, (200, 2)), 1) if constrained else None

    tracker = IncumbentTracker()
    for start in range(0, 200, batch):
        rows = slice(start, start + batch)
        tracker.observe(X[rows], F[rows], None if G is None else G[rows])

    expected = _reference(F, G)
    assert [tuple(item) for item in tracker.improvements] == expected
    assert tracker.evaluations == 200
    row = expected[-1][0] - 1
    np.testing.assert_array_equal(tracker.X, X[row])
    if G is not None:
        np.testing.assert_array_equal(tracker.G, G[row])


def test_less_violation_is_better_than_a_lower_objective() -> None:
    tracker = IncumbentTracker()
    tracker.observe(np.array([[0], [1], [2], [3]]), np.array([[1.0], [0.0], [9.0], [8.0]]), np.array([[2.0], [3.0], [0.0], [-1.0]]))

    assert [tuple(item) for item in tracker.improvements] == [(1, 1.0, 2.0), (3, 9.0, 0.0), (4, 8.0, 0.0)]


def test_the_incumbent_is_a_copy() -> None:
    X = np.zeros((1, 2))
    tracker = IncumbentTracker()
    tracker.observe(X, np.array([[1.0]]), None)
    X[:] = 5.0

    np.testing.assert_array_equal(tracker.X, [0.0, 0.0])


def test_a_restored_record_continues_exactly() -> None:
    rng = np.random.default_rng(1)
    X, F = rng.random((60, 2)), rng.random((60, 1))
    whole, first, second = IncumbentTracker(), IncumbentTracker(), IncumbentTracker()
    whole.observe(X, F, None)
    first.observe(X[:25], F[:25], None)
    second.restore(first.state())
    second.observe(X[25:], F[25:], None)

    assert second.improvements == whole.improvements
    assert second.evaluations == whole.evaluations
    np.testing.assert_array_equal(second.X, whole.X)


def test_the_backend_returns_what_the_inner_one_returns_and_closes_it() -> None:
    class Closing(SerialEvalBackend):
        closed = False

        def close(self) -> None:
            self.closed = True

    problem = make_problem(lambda x: [x[0] ** 2], n_var=1, n_obj=1, bounds=[(-1.0, 1.0)], encoding="real")
    X = np.array([[0.5], [-0.25]])
    inner, tracker = Closing(), IncumbentTracker()
    backend = TrackingEvalBackend(inner, tracker)

    np.testing.assert_array_equal(backend.evaluate(X, problem).F, SerialEvalBackend().evaluate(X, problem).F)
    backend.close()

    assert inner.closed
    assert tracker.best is not None and tracker.best.evaluation == 2
