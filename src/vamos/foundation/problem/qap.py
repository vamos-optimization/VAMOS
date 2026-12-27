"""The quadratic assignment problem, with one objective. Development after 1.6.0: new."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray

from vamos.foundation.exceptions import ConfigurationError
from vamos.foundation.problem._output import objective_output
from vamos.foundation.problem.base import Problem
from vamos.foundation.problem.incremental import IncrementalObjective
from vamos.foundation.problem.optimum import KnownOptimum

FloatArray = NDArray[np.float64]
Matrix = Sequence[Sequence[float]] | NDArray[Any]

# Matrix entries gathered at once to evaluate several assignments.
_CHUNK = 2_000_000

# The best known costs of Taillard's symmetric instances, by size, and whether they are proved optimal.
_TAILLARD_COSTS: dict[int, tuple[int, bool]] = {
    12: (224416, True),
    15: (388214, True),
    17: (491812, True),
    20: (703482, True),
    25: (1167256, True),
    30: (1818146, False),
}


def _symmetric_swap(x: Any, state: Any, i: int, j: int, data: Any) -> Any:
    """The cost after units ``i`` and ``j`` exchange their locations, with two symmetric matrices."""
    flows, distances = data
    p, q = x[i], x[j]
    change = 0.0
    for k in range(x.shape[0]):
        if k != i and k != j:
            change += (flows[i, k] - flows[j, k]) * (distances[q, x[k]] - distances[p, x[k]])
    change = 2.0 * change + (flows[i, i] - flows[j, j]) * (distances[q, q] - distances[p, p])
    return state[0] + change


def _swap(x: Any, state: Any, i: int, j: int, data: Any) -> Any:
    """The cost after units ``i`` and ``j`` exchange their locations, with any two matrices."""
    flows, distances = data
    p, q = x[i], x[j]
    change = (flows[i, i] - flows[j, j]) * (distances[q, q] - distances[p, p])
    change += (flows[i, j] - flows[j, i]) * (distances[q, p] - distances[p, q])
    for k in range(x.shape[0]):
        if k != i and k != j:
            r = x[k]
            change += (flows[i, k] - flows[j, k]) * (distances[q, r] - distances[p, r])
            change += (flows[k, i] - flows[k, j]) * (distances[r, q] - distances[r, p])
    return state[0] + change


class QuadraticAssignmentProblem(Problem):
    """The quadratic assignment problem (Koopmans and Beckmann, 1957): place ``n`` units in ``n`` locations.

    The cost, the only objective, adds ``flows[i][k] * distances[x[i]][x[k]]`` over every ordered pair of units, where
    ``x[i]`` is the location of unit ``i``. With symmetric matrices, each pair of units counts twice, as in QAPLIB. The
    moves of the ``swap`` neighbourhood are evaluated from the rows of the two units they exchange.

    :meth:`taillard` builds the instances of Taillard (1991), which are those of QAPLIB called ``tai12a``, ``tai15a``...

    Development after 1.6.0: new.
    """

    def __init__(self, flows: Matrix, distances: Matrix) -> None:
        self.flows, self.distances = (_matrix(name, given) for name, given in (("flows", flows), ("distances", distances)))
        if self.flows.shape != self.distances.shape:
            raise ConfigurationError(f"flows is {self.flows.shape} and distances {self.distances.shape}; both must have one row per unit.")
        self.n_var = self.flows.shape[0]
        self.n_obj = 1
        self.xl = 0
        self.xu = self.n_var - 1
        self.encoding = "permutation"

    @classmethod
    def taillard(cls, n_var: int) -> QuadraticAssignmentProblem:
        """The random symmetric instance with ``n_var`` units of Taillard (1991), with its best known cost when VAMOS has it.

        Its matrices hold integers from 0 to 99 of the generator of Bratley, Fox and Schrage with the seed 123456789, the
        distances first, so the assignments that QAPLIB publishes, minus one, are solutions of it.
        """
        if isinstance(n_var, bool) or not isinstance(n_var, (int, np.integer)) or n_var < 2:
            raise ConfigurationError(f"A quadratic assignment problem needs at least 2 units; got {n_var!r}.")
        n, seed = int(n_var), 123456789
        distances, flows = np.zeros((2, n, n))
        for matrix in (distances, flows):
            for i in range(n - 1):
                for j in range(i + 1, n):
                    seed = 16807 * seed % (2**31 - 1)
                    matrix[i, j] = matrix[j, i] = 100 * seed // (2**31 - 1)
        problem = cls(flows, distances)
        if n in _TAILLARD_COSTS:
            cost, proven = _TAILLARD_COSTS[n]
            problem.known_optimum = KnownOptimum(cost, f"QAPLIB, tai{n}a", proven)
        return problem

    def evaluate(self, X: np.ndarray[Any, Any], out: dict[str, np.ndarray[Any, Any]]) -> None:
        assignments = _assignments(X, self.n_var)
        F = objective_output(out, len(assignments), 1)
        rows = max(1, _CHUNK // self.n_var**2)
        for first in range(0, len(assignments), rows):
            part = assignments[first : first + rows]
            F[first : first + rows, 0] = np.einsum("ij,nij->n", self.flows, self.distances[part[:, :, None], part[:, None, :]])

    def incremental(self, neighborhood: str) -> IncrementalObjective | None:
        """How to evaluate a ``swap`` move from the rows and columns of its two units."""
        if neighborhood != "swap":
            return None
        symmetric = all(np.array_equal(matrix, matrix.T) for matrix in (self.flows, self.distances))
        return IncrementalObjective(_symmetric_swap if symmetric else _swap, (self.flows, self.distances))


def _matrix(name: str, given: Matrix) -> FloatArray:
    try:
        matrix = np.array(given, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ConfigurationError(f"{name} must be a square matrix of numbers.") from exc
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or matrix.shape[0] == 0 or not np.isfinite(matrix).all():
        raise ConfigurationError(f"{name} must be a square matrix of finite numbers; got the shape {matrix.shape}.")
    return matrix


def _assignments(X: np.ndarray[Any, Any], n: int) -> NDArray[np.int64]:
    rows = np.asarray(X)
    if rows.ndim != 2 or rows.shape[1] != n:
        raise ValueError(f"Expected assignments of shape (N, {n}); got {rows.shape}.")
    if not np.array_equal(np.sort(rows, axis=1), np.broadcast_to(np.arange(n), rows.shape)):
        raise ValueError(f"Each assignment must have every location from 0 to {n - 1} once.")
    return rows.astype(np.int64)


__all__ = ["QuadraticAssignmentProblem"]
