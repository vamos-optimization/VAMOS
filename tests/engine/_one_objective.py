"""A problem for each algorithm that takes one objective, for the tests that run every algorithm."""

from __future__ import annotations

from typing import Any

import numpy as np

from vamos import Problem, make_problem
from vamos.engine.algorithm.catalog import ENABLED_ALGORITHMS, POPULATION_FREE_ALGORITHMS, SUPPORTED_ENCODINGS, objective_range

ONE_OBJECTIVE = tuple(name for name in ENABLED_ALGORITHMS if objective_range(name).maximum == 1)
SEVERAL_OBJECTIVES = tuple(name for name in ENABLED_ALGORITHMS if name not in ONE_OBJECTIVE)
N_VAR = 8


class MixedVariables(Problem):
    """Two real variables, an integer and a category; the best solution is (0.25, 0.25, 7, 2)."""

    mixed_spec = {
        "real_idx": np.array([0, 1]),
        "int_idx": np.array([2]),
        "cat_idx": np.array([3]),
        "real_lower": np.zeros(2),
        "real_upper": np.ones(2),
        "int_lower": np.array([0]),
        "int_upper": np.array([20]),
        "cat_cardinality": np.array([5]),
    }

    def __init__(self) -> None:
        self.n_var, self.n_obj, self.encoding = 4, 1, "mixed"
        self.xl, self.xu = np.zeros(4), np.array([1.0, 1.0, 20.0, 4.0])

    def objectives(self, X: Any) -> Any:
        return np.sum((X[:, :2] - 0.25) ** 2, axis=1) + np.abs(X[:, 2] - 7) + (X[:, 3] != 2)


def one_objective_problem(algorithm: str, least: float | None = None, encoding: str | None = None) -> Any:
    """A linear objective from 0 to 1 over eight variables of an encoding that ``algorithm`` runs, or of ``encoding``.

    With ``least``, the solutions with a lower objective are infeasible: the best ones break the constraint.
    """
    encoding = encoding or SUPPORTED_ENCODINGS.get(algorithm, ("real",))[0]
    top = {"permutation": N_VAR - 1, "binary": 1, "integer": 20}.get(encoding, 1.0)
    weights = np.arange(1.0, N_VAR + 1.0)
    largest = float(np.arange(N_VAR) @ weights) if encoding == "permutation" else float(top * weights.sum())

    def objective(X: np.ndarray) -> np.ndarray:
        return np.asarray(X, dtype=float) @ weights / largest

    constraints = {} if least is None else {"constraints": lambda X: least - objective(X), "n_constraints": 1}
    return make_problem(objective, n_var=N_VAR, n_obj=1, bounds=[(0, top)] * N_VAR, encoding=encoding, vectorized=True, **constraints)


def population(algorithm: str, size: int) -> dict[str, int | None]:
    """The ``pop_size`` of a configuration: ``None`` for an algorithm that follows one solution."""
    return {"pop_size": None if algorithm in POPULATION_FREE_ALGORITHMS else size}
