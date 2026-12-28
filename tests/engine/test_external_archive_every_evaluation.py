"""An unbounded external archive receives every evaluated solution, whether or not it enters the population."""

from __future__ import annotations

import dataclasses
from typing import Any

import numpy as np
import pytest

from vamos import make_problem, optimize
from vamos.algorithms import available_algorithms
from vamos.engine.algorithm.config.defaults import build_algorithm_config
from vamos.engine.algorithm.moead import MOEAD
from vamos.engine.algorithm.registry import resolve_algorithm
from vamos.engine.archive import ExternalArchiveConfig
from vamos.foundation.eval.backends import SerialEvalBackend
from vamos.foundation.kernel.registry import resolve_kernel

N_VAR = 6
WEIGHTS = np.arange(1.0, N_VAR + 1.0)
POP_SIZE = 20
# The last generation is cut short.
BUDGET = 223


class _Recorder:
    """A two-objective problem that keeps every row it evaluates."""

    def __init__(self, constrained: bool = False, encoding: str = "real") -> None:
        self.constrained = constrained
        self.X: list[np.ndarray] = []
        self.F: list[np.ndarray] = []
        top = 1.0 if encoding == "real" else 5

        def objectives(X: np.ndarray) -> np.ndarray:
            Z = np.asarray(X, dtype=float) / top
            F = np.stack([(Z * WEIGHTS).sum(1), ((Z - 1.0) ** 2 * WEIGHTS[::-1]).sum(1)], axis=1)
            self.X.append(np.array(X, dtype=float))
            self.F.append(F.copy())
            return F

        constraints = {"constraints": self._violation, "n_constraints": 1} if constrained else {}
        self.problem = make_problem(
            objectives, n_var=N_VAR, n_obj=2, bounds=[(0, top)] * N_VAR, encoding=encoding, vectorized=True, **constraints
        )

    @staticmethod
    def _violation(X: np.ndarray) -> np.ndarray:
        # Hard enough for the first populations to hold few feasible rows.
        return np.asarray(X[:, :1] - 0.5 * X[:, 1:2], dtype=float)

    def best(self) -> set[tuple[float, ...]]:
        """The feasible non-dominated objective vectors among all the evaluated ones."""
        X, F = np.concatenate(self.X), np.concatenate(self.F)
        if self.constrained:
            F = F[self._violation(X)[:, 0] <= 0.0]
        F = np.unique(F, axis=0)
        dominated = [bool((np.all(F <= row, axis=1) & np.any(F < row, axis=1)).any()) for row in F]
        return {tuple(row) for row in F[~np.array(dominated)]}


def _config(algorithm: str, encoding: str = "real") -> Any:
    config = build_algorithm_config(algorithm, pop_size=POP_SIZE, n_var=N_VAR, n_obj=2, result_mode="non_dominated", encoding=encoding)
    return dataclasses.replace(config, external_archive=ExternalArchiveConfig())


def _rows(F: Any) -> set[tuple[float, ...]]:
    return {tuple(row) for row in np.asarray(F, dtype=float)}


@pytest.mark.parametrize("constrained", [False, True], ids=["free", "constrained"])
@pytest.mark.parametrize("algorithm", sorted(available_algorithms()))
def test_the_archive_holds_the_best_of_all_the_evaluations(algorithm: str, constrained: bool) -> None:
    recorder = _Recorder(constrained)
    result = optimize(
        recorder.problem, algorithm=algorithm, algorithm_config=_config(algorithm), max_evaluations=BUDGET, seed=4, engine="numpy"
    )
    assert sum(len(F) for F in recorder.F) == BUDGET
    assert _rows(result.F) == recorder.best()


@pytest.mark.parametrize("algorithm", sorted(available_algorithms()))
def test_the_archive_of_ask_and_tell_holds_the_best_of_all_the_evaluations(algorithm: str) -> None:
    recorder = _Recorder()
    run = resolve_algorithm(algorithm)(_config(algorithm).to_dict(), resolve_kernel("numpy"))
    run.initialize(recorder.problem, ("max_evaluations", BUDGET), 4)
    backend = SerialEvalBackend()
    while not run.should_terminate():
        run.tell(backend.evaluate(run.ask(), recorder.problem), recorder.problem)
    assert _rows(run.result()["F"]) == recorder.best()


def test_spea2_offers_the_initial_solutions_that_its_smaller_archive_drops() -> None:
    recorder = _Recorder()
    config = dataclasses.replace(_config("spea2"), archive_size=4)
    # The initial population is the whole run.
    result = optimize(recorder.problem, algorithm="spea2", algorithm_config=config, max_evaluations=POP_SIZE, seed=4, engine="numpy")
    assert len(recorder.best()) > 4
    assert _rows(result.F) == recorder.best()


@pytest.mark.parametrize("engine", ["numpy", "numba"])
@pytest.mark.parametrize(
    "changes",
    [
        {},
        {"batch_size": 6},
        {"track_genealogy": True},
        {"crossover": ("sbx", {"prob": 0.9, "eta": 20.0}), "aggregation": ("tchebycheff", {})},
        {"subproblem_update_criterion": ("improved_epsilon", {"tao": 0.1, "feasibility_ratio_threshold": 0.5, "decay_fraction": 0.8})},
    ],
    ids=["one-child", "batch", "genealogy", "sbx", "improved-epsilon"],
)
def test_every_step_of_moead_offers_its_children(changes: dict[str, Any], engine: str) -> None:
    if engine == "numba":
        pytest.importorskip("numba")
    recorder = _Recorder(constrained="subproblem_update_criterion" in changes)
    config = {**_config("moead").to_dict(), **changes}
    result = MOEAD(config, kernel=resolve_kernel(engine)).run(recorder.problem, termination=("max_evaluations", BUDGET), seed=4)
    assert _rows(result["F"]) == recorder.best()
