"""Every evaluation of a run goes through its evaluation backend, the initial population included."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

import vamos
from vamos.engine.algorithm.catalog import ENABLED_ALGORITHMS
from vamos.foundation.eval import EvaluationResult
from vamos.foundation.eval.backends import SerialEvalBackend


class _Counting(SerialEvalBackend):
    def __init__(self) -> None:
        self.rows = 0

    def evaluate(self, X: np.ndarray, problem: Any) -> EvaluationResult:
        self.rows += X.shape[0]
        return super().evaluate(X, problem)


@pytest.mark.parametrize("engine", ["numpy", "numba"])
@pytest.mark.parametrize("problem", ["zdt1", "mw1"])
@pytest.mark.parametrize("algorithm", ENABLED_ALGORITHMS)
def test_the_backend_evaluates_the_whole_run(algorithm: str, problem: str, engine: str) -> None:
    if engine == "numba":
        pytest.importorskip("numba")
    backend = _Counting()
    result = vamos.optimize(problem, algorithm=algorithm, max_evaluations=130, pop_size=20, seed=1, engine=engine, eval_strategy=backend)

    assert backend.rows == result.data["evaluations"] == 130
