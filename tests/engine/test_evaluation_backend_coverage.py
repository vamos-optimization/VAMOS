"""Every evaluation of a run goes through its evaluation backend, the initial population included."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

import vamos
from vamos.engine.algorithm.catalog import ENABLED_ALGORITHMS, runs_on
from vamos.foundation.eval import EvaluationResult
from vamos.foundation.eval.backends import SerialEvalBackend

BI_OBJECTIVE = tuple(name for name in ENABLED_ALGORITHMS if runs_on(name, n_obj=2, encoding="real"))


class _Counting(SerialEvalBackend):
    def __init__(self) -> None:
        self.rows = 0

    def evaluate(self, X: np.ndarray, problem: Any) -> EvaluationResult:
        self.rows += X.shape[0]
        return super().evaluate(X, problem)


@pytest.mark.parametrize("engine", ["numpy", "numba"])
@pytest.mark.parametrize("problem", ["zdt1", "mw1"])
@pytest.mark.parametrize("algorithm", BI_OBJECTIVE)
def test_the_backend_evaluates_the_whole_run(algorithm: str, problem: str, engine: str) -> None:
    if engine == "numba":
        pytest.importorskip("numba")
    backend = _Counting()
    result = vamos.optimize(problem, algorithm=algorithm, max_evaluations=130, pop_size=20, seed=1, engine=engine, eval_strategy=backend)

    assert backend.rows == result.data["evaluations"] == 130


@pytest.mark.parametrize("algorithm", ["de", "shade", "lshade", "cmaes", "pso", "ga", "cro", "crosl"])
def test_the_backend_evaluates_the_whole_run_of_one_objective(algorithm: str) -> None:
    problem = vamos.make_problem(
        lambda x: float(x @ x), n_var=5, n_obj=1, xl=-1.0, xu=1.0, encoding="real", constraints=lambda x: [0.5 - x[0]], n_constraints=1
    )
    backend = _Counting()
    result = vamos.optimize(problem, algorithm=algorithm, max_evaluations=130, pop_size=20, seed=1, eval_strategy=backend)

    assert backend.rows == result.data["evaluations"] == 130
