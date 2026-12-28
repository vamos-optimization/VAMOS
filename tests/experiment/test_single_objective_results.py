"""The best solution, the trace and the optimum gap of a single-objective result."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

import vamos
from vamos.algorithms import objective_range
from vamos.engine.algorithm.catalog import ENABLED_ALGORITHMS
from vamos.exceptions import ConfigurationError, ResultSelectionError
from vamos.problems import KnownOptimum

SINGLE_OBJECTIVE = tuple(name for name in ENABLED_ALGORITHMS if objective_range(name).minimum == 1)


class _Recording(vamos.Problem):
    """A constrained sphere (optimum 1 at the ones) that keeps everything it evaluates."""

    n_constraints = 1
    known_optimum = KnownOptimum(1.0, "analytical")

    def __init__(self) -> None:
        self.n_var, self.n_obj, self.xl, self.xu = 4, 1, -2.0, 2.0
        self.rows: list[tuple[np.ndarray, float, float]] = []

    def objectives(self, X: np.ndarray) -> np.ndarray:
        return np.sum(X**2, axis=1) / self.n_var

    def constraints(self, X: np.ndarray) -> np.ndarray:
        G = self.n_var - np.sum(X, axis=1)
        self.rows += list(zip(X.copy(), self.objectives(X).tolist(), np.maximum(G, 0.0).tolist()))
        return G


@pytest.mark.parametrize("algorithm", SINGLE_OBJECTIVE)
def test_the_incumbent_is_the_best_of_every_evaluation(algorithm: str) -> None:
    problem = _Recording()
    result = vamos.optimize(problem, algorithm=algorithm, max_evaluations=600, pop_size=20, seed=3, trace=True)

    assert len(problem.rows) == result.data["evaluations"] == 600
    order = min(range(600), key=lambda i: (problem.rows[i][2], problem.rows[i][1], i))
    X, value, violation = problem.rows[order]
    incumbent, trace = result.incumbent, result.trace
    assert incumbent is not None and trace is not None
    np.testing.assert_array_equal(incumbent["X"], X)
    assert (incumbent["value"], incumbent["violation"], incumbent["evaluations"]) == (value, violation, order + 1)
    assert incumbent["feasible"] is (violation == 0.0)
    assert (trace.n_evaluations, trace.evaluations[-1], trace.objective[-1]) == (600, order + 1, value)
    assert result.optimum_gap == (value - 1.0 if violation == 0.0 else None)


def test_the_trace_gives_the_value_at_any_evaluation() -> None:
    problem = _Recording()
    trace = vamos.optimize(problem, algorithm="gde3", max_evaluations=400, pop_size=20, seed=1, trace=True).trace

    assert trace is not None and len(trace) == len(trace.evaluations)
    values = np.array([value if violation == 0.0 else np.inf for _, value, violation in problem.rows])
    expected = np.minimum.accumulate(values)
    assert [trace.value_at(n) for n in range(1, 401)] == expected.tolist()
    assert trace.value_at(0) == np.inf
    target = float(expected[250])
    assert trace.evaluations_to(target) == int(np.argmax(expected <= target)) + 1
    assert trace.evaluations_to(0.5) is None
    with pytest.raises(ResultSelectionError, match="400 evaluations"):
        trace.value_at(401)


def test_the_trace_is_optional_and_changes_nothing() -> None:
    runs = [vamos.optimize(_Recording(), algorithm="nsgaii", max_evaluations=300, pop_size=20, seed=1, trace=t) for t in (False, True)]

    assert runs[0].trace is None and runs[1].trace is not None
    np.testing.assert_array_equal(runs[0].F, runs[1].F)
    assert runs[0].meta["run_artifact_resolved_spec"] == runs[1].meta["run_artifact_resolved_spec"]
    assert "trace" not in runs[0].meta["run_artifact_requested_spec"]["defaults"]
    assert runs[1].meta["run_artifact_requested_spec"]["defaults"]["trace"] is True


def test_several_objectives_have_no_incumbent_and_no_trace() -> None:
    result = vamos.optimize("zdt1", algorithm="nsgaii", max_evaluations=40, pop_size=20)

    assert result.incumbent is None and result.trace is None and result.optimum_gap is None
    with pytest.raises(ConfigurationError, match="one objective"):
        vamos.optimize("zdt1", algorithm="nsgaii", max_evaluations=40, pop_size=20, trace=True)


def test_a_study_result_averages_the_best_values() -> None:
    runs = vamos.optimize(_Recording(), algorithm="gde3", max_evaluations=200, pop_size=20, seed=[1, 2, 3])

    assert runs.mean("incumbent.value") == pytest.approx(np.mean([run.incumbent["value"] for run in runs]))


@pytest.mark.parametrize("algorithm", ["nsgaii", "moead"])
def test_a_resumed_run_continues_the_record_exactly(algorithm: str) -> None:
    options: dict[str, Any] = {"algorithm": algorithm, "pop_size": 20, "seed": 5, "trace": True}
    whole = vamos.optimize(_Recording(), max_evaluations=600, **options)
    half = vamos.optimize(_Recording(), max_evaluations=300, **options)
    resumed = vamos.optimize(_Recording(), max_evaluations=600, checkpoint=half.data["checkpoint"], **options)

    np.testing.assert_array_equal(resumed.F, whole.F)
    for name in ("evaluations", "objective", "violation"):
        np.testing.assert_array_equal(getattr(resumed.trace, name), getattr(whole.trace, name))
    np.testing.assert_array_equal(resumed.incumbent["X"], whole.incumbent["X"])


def test_a_checkpoint_without_the_record_resumes_from_its_population() -> None:
    options: dict[str, Any] = {"algorithm": "nsgaii", "pop_size": 20, "seed": 5}
    half = vamos.optimize(_Recording(), max_evaluations=300, **options)
    checkpoint = {key: value for key, value in half.data["checkpoint"].items() if key != "incumbent_record"}  # as VAMOS 1.6.0 wrote it
    whole = vamos.optimize(_Recording(), max_evaluations=600, **options)
    resumed = vamos.optimize(_Recording(), max_evaluations=600, checkpoint=checkpoint, **options)

    assert resumed.incumbent["value"] == whole.incumbent["value"]
    with pytest.raises(ConfigurationError, match="does not record"):
        vamos.optimize(_Recording(), max_evaluations=600, checkpoint=checkpoint, trace=True, **options)
