"""Infinite objectives in ask/tell: ``optimize`` refuses them, and ``tell`` takes them, for example for a failed evaluation."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from vamos.engine.algorithm.components.archive_core import _nondominated_mask
from vamos.engine.algorithm.config.defaults import build_algorithm_config
from vamos.engine.algorithm.registry import resolve_algorithm
from vamos.engine.algorithm.spea2.helpers import environmental_selection_indices
from vamos.engine.archive import ExternalArchiveConfig
from vamos.foundation.kernel.numpy_backend import NumPyKernel
from vamos.foundation.kernel.registry import resolve_kernel
from vamos.foundation.problem.registry import make_problem_selection
from vamos.foundation.quality_indicators.pareto import finite_order

VALUES = {"plus": (np.inf,), "minus": (-np.inf,), "both": (np.inf, -np.inf)}


def _matrices(n_obj: int, values: str) -> list[np.ndarray]:
    """Matrices with ties, repeated rows and infinite values."""
    rng = np.random.default_rng(n_obj)
    found = []
    for _ in range(60):
        F = np.floor(rng.random((int(rng.integers(2, 30)), n_obj)) * 3) / 3
        infinite = rng.random(F.shape) < 0.1
        F[infinite] = rng.choice(VALUES[values], size=int(infinite.sum()))
        found.append(F)
    return found


def _first_nondominated(F: np.ndarray) -> np.ndarray:
    """The rows that no other dominates, each repeated one only the first time."""
    dominated = (np.all(F[:, None] <= F[None], axis=2) & np.any(F[:, None] < F[None], axis=2)).any(axis=0)
    repeated = np.array([any(np.array_equal(F[j], F[i]) for j in range(i)) for i in range(len(F))])
    return np.asarray(~dominated & ~repeated)


@pytest.mark.parametrize("values", VALUES)
@pytest.mark.parametrize("n_obj", [1, 2, 3, 4, 5])
def test_the_archive_filter_orders_infinite_values(n_obj: int, values: str) -> None:
    pytest.importorskip("moocore")
    for F in _matrices(n_obj, values):
        np.testing.assert_array_equal(_nondominated_mask(F), _first_nondominated(F))


@pytest.mark.parametrize("values", VALUES)
@pytest.mark.parametrize("n_obj", [2, 3, 4, 5])
def test_the_moocore_engine_ranks_infinite_values_as_numpy(n_obj: int, values: str) -> None:
    pytest.importorskip("moocore")
    moocore = resolve_kernel("moocore")
    for F in _matrices(n_obj, values):
        with np.errstate(invalid="ignore"):
            np.testing.assert_array_equal(moocore.nsga2_ranking(F)[0], NumPyKernel().nsga2_ranking(F)[0])
            X, half = np.arange(len(F), dtype=float)[:, None], len(F) // 2
            kept = moocore.nsga2_survival(X[:half], F[:half], X[half:], F[half:], half, return_indices=True)[2]
        ranks = NumPyKernel().nsga2_ranking(F)[0]
        np.testing.assert_array_equal(np.sort(ranks[kept]), np.sort(ranks)[:half])


def test_finite_objectives_reach_moocore_as_they_are() -> None:
    F = np.random.default_rng(1).random((10, 3))
    assert finite_order(F) is F


def _tell_all(
    algorithm: str, engine: str, n_obj: int, values: str, archive: ExternalArchiveConfig | None
) -> tuple[dict[str, Any], np.ndarray]:
    """A run through ask and tell in which one objective in ten is infinite, and every objective vector it was told."""
    problem = make_problem_selection("dtlz2", n_obj=n_obj).instantiate()
    built = build_algorithm_config(algorithm, pop_size=20, n_var=problem.n_var, n_obj=n_obj, encoding="real", result_mode="non_dominated")
    run = resolve_algorithm(algorithm)({**built.to_dict(), "external_archive": archive}, resolve_kernel(engine))
    rng, told = np.random.default_rng(0), []
    run.initialize(problem, ("max_evaluations", 400), seed=1)
    while not run.should_terminate():
        X = run.ask()
        out = {"F": np.empty((len(X), n_obj))}
        problem.evaluate(X, out)
        infinite = rng.random(out["F"].shape) < 0.1
        out["F"][infinite] = rng.choice(VALUES[values], size=int(infinite.sum()))
        told.append(out["F"].copy())
        run.tell(out["F"])
    return run.result(), np.concatenate(told)


@pytest.mark.filterwarnings("ignore:invalid value encountered:RuntimeWarning")
@pytest.mark.parametrize("values", VALUES)
@pytest.mark.parametrize("n_obj", [2, 3, 4])
def test_an_external_archive_keeps_the_nondominated_solutions_of_the_run(n_obj: int, values: str) -> None:
    result, told = _tell_all("nsgaii", "numpy", n_obj, values, ExternalArchiveConfig(capacity=None))
    archive = result["archive"]["F"]
    assert _first_nondominated(archive).all()
    # Whatever is told and stays nondominated is in the archive; the initial population is not told.
    front = {tuple(row) for row in np.concatenate([archive, told])[_first_nondominated(np.concatenate([archive, told]))]}
    assert front == {tuple(row) for row in archive}


@pytest.mark.filterwarnings("ignore:invalid value encountered:RuntimeWarning")
@pytest.mark.parametrize("engine", ["numpy", "numba"])
@pytest.mark.parametrize("values", VALUES)
@pytest.mark.parametrize("n_obj", [2, 3, 4])
def test_spea2_takes_infinite_objectives(n_obj: int, values: str, engine: str) -> None:
    result, _ = _tell_all("spea2", engine, n_obj, values, None)
    assert result["evaluations"] == 400
    assert not np.isnan(result["F"]).any()


def test_spea2_does_not_separate_two_solutions_by_an_objective_that_is_infinite_in_both() -> None:
    F = np.array([[np.inf, 0.0, 1.0], [np.inf, 0.1, 0.9], [np.inf, 1.0, 0.0], [0.0, 2.0, 2.0]])
    kept, _, distance = environmental_selection_indices(F, None, 3, None, "none")
    # The first two are the closest pair, and the second one is nearer to the third; the last is infinitely far from all.
    assert kept.tolist() == [0, 2, 3]
    np.testing.assert_allclose(distance, [np.hypot(0.1, 0.1), np.hypot(0.9, 0.9), np.inf])
