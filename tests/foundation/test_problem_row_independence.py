"""A solution has one value, whatever its row and however many rows are evaluated with it.

This is what makes a run that evaluates in several processes give the results of the serial one:
the workers get parts of the population. It also keeps equal solutions equal, so that neither
dominates the other.
"""

from __future__ import annotations

import pickle
from typing import Any

import numpy as np
import pytest

import vamos
from vamos.foundation.eval import EvaluationResult
from vamos.foundation.eval.backends import MultiprocessingEvalBackend
from vamos.foundation.eval.population import evaluate_population_with_constraints
from vamos.foundation.problem._rounding import row_sums_by_column, weighted_row_sums
from vamos.foundation.problem.registry import available_problem_names, make_problem_selection

pytestmark = pytest.mark.filterwarnings("ignore:Non-standard:UserWarning")

FITS_A_MODEL_PER_ROW = {"fs_real", "ml_tuning"}


def _solutions(problem: Any, rows: int) -> np.ndarray:
    lower, upper = (np.broadcast_to(np.asarray(bound, dtype=float), (problem.n_var,)) for bound in (problem.xl, problem.xu))
    unit = np.random.default_rng(66).random((rows, problem.n_var))
    if problem.encoding == "permutation":
        return np.argsort(unit, axis=1)
    if problem.encoding in ("binary", "integer"):
        return np.rint(lower + (upper - lower) * unit)
    X = lower + (upper - lower) * unit
    if problem.encoding == "mixed":
        whole = np.setdiff1d(np.arange(problem.n_var), problem.mixed_spec["real_idx"])
        X[:, whole] = np.floor(X[:, whole])
    return X


def _values(problem: Any, X: np.ndarray) -> np.ndarray:
    F, G = evaluate_population_with_constraints(problem, X)
    return F if G is None else np.column_stack([F, G])


def _depends_on_the_block(problem: Any, rows: int) -> bool:
    X = _solutions(problem, rows)
    together = _values(problem, X)
    alone = [(row, row + 1) for row in (*range(0, rows, 3), rows - 1)]
    blocks = (*alone, (0, 2), (1, rows // 2), (rows // 2, rows))
    return any(not np.array_equal(_values(problem, X[start:stop]), together[start:stop], equal_nan=True) for start, stop in blocks)


@pytest.mark.parametrize("n_var", [None, 41, 130])
def test_no_built_in_problem_depends_on_the_block(n_var: int | None) -> None:
    checked, dependent = 0, []
    for name in available_problem_names():
        if name in FITS_A_MODEL_PER_ROW:
            continue
        try:
            problem = make_problem_selection(name, n_var=n_var).instantiate()
        except (ImportError, ValueError):  # An extra that is not installed, or a problem of a fixed size.
            continue
        if n_var is not None and problem.n_var != n_var:
            continue
        checked += 1
        # The HPA problems compute one solution after another, and are the slowest.
        if _depends_on_the_block(problem, rows=6 if name.startswith("hpa") else 70):
            dependent.append(name)

    assert dependent == []
    assert checked > (100 if n_var else 300)


@pytest.mark.parametrize("name", ["bin_feat", "bin_knapsack", "bin_qubo", "int_alloc", "int_jobs"])
def test_equal_solutions_do_not_dominate_one_another(name: str) -> None:
    problem = make_problem_selection(name).instantiate()
    for solution in _solutions(problem, 20):
        for copies in (2, 3, 5, 7):
            values = _values(problem, np.tile(solution, (copies, 1)))
            assert (values == values[0]).all()


class _InTwoHalves:
    """What the workers compute, without the processes."""

    def evaluate(self, X: np.ndarray, problem: Any) -> EvaluationResult:
        half = (len(X) + 1) // 2
        parts = [evaluate_population_with_constraints(problem, part) for part in (X[:half], X[half:]) if len(part)]
        G = None if parts[0][1] is None else np.vstack([part[1] for part in parts])
        return EvaluationResult(F=np.vstack([part[0] for part in parts]), G=G)


@pytest.mark.parametrize("name", ["bin_feat", "bin_knapsack", "int_alloc", "int_jobs", "wfg1"])
def test_a_run_evaluated_in_parts_is_the_serial_run(name: str) -> None:
    problem = make_problem_selection(name).instantiate()
    options: dict[str, Any] = {"algorithm": "nsgaii", "max_evaluations": 3000, "pop_size": 50, "seed": 1}

    serial = vamos.optimize(problem, **options)
    parts = vamos.optimize(problem, eval_strategy=_InTwoHalves(), **options)

    np.testing.assert_array_equal(parts.X, serial.X)
    np.testing.assert_array_equal(parts.F, serial.F)


def test_every_built_in_problem_reaches_the_workers() -> None:
    not_picklable = []
    for name in available_problem_names():
        try:
            problem = make_problem_selection(name).instantiate()
        except ImportError:
            continue
        try:
            pickle.loads(pickle.dumps(problem))
        except Exception as exc:
            not_picklable.append((name, str(exc)))

    assert not_picklable == []


def test_the_tuning_problem_is_evaluated_in_several_processes() -> None:
    pytest.importorskip("sklearn")
    problem = make_problem_selection("ml_tuning").instantiate()
    X = _solutions(problem, 4)

    with MultiprocessingEvalBackend(n_workers=2) as workers:
        F = workers.evaluate(X, problem).F

    np.testing.assert_array_equal(F, _values(problem, X))


@pytest.mark.parametrize("columns", [0, 1, 7, 50, 200])
def test_the_sums_are_right_and_do_not_depend_on_the_block(columns: int) -> None:
    rng = np.random.default_rng(columns)
    table = rng.random((30, 2 * columns)) * 10.0 ** rng.integers(-3, 4, (30, 2 * columns))
    chosen, weights = table[:, np.arange(0, 2 * columns, 2)], rng.random(columns)

    for sums in (row_sums_by_column, lambda block: weighted_row_sums(block, weights)):
        together = sums(chosen)
        exact = [sum(row) for row in (chosen if sums is row_sums_by_column else chosen * weights)]
        np.testing.assert_allclose(together, exact, rtol=1e-13)
        for start, stop in ((0, 1), (29, 30), (0, 2), (3, 10)):
            np.testing.assert_array_equal(sums(table[start:stop, ::2][:, np.arange(columns)]), together[start:stop])
