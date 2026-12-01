"""``vamos.algorithms.select_subset``: the final selection of an external archive, on any objective matrix.

VAMOS-Studio previews during a run the subset that ``final_selection`` will report. The function must
select exactly what the run selects: the same indices, in the same order, for the same archive.
"""

from __future__ import annotations

import typing
from typing import Any

import numpy as np
import pytest

import vamos
from vamos.algorithms import SUBSET_SELECTION_METHODS, NSGAIIConfig, select_subset
from vamos.engine.archive import final_subset
from vamos.engine.archive.config import FinalSelection
from vamos.exceptions import ConfigurationError

SEED = 4


class _LastArchive:
    """Keeps the external archive of the last generation, as a live view in ``population_archive`` mode sees it."""

    archive: dict[str, np.ndarray]

    def on_start(self, ctx: Any = None) -> None:
        return None

    def on_generation(self, generation: int, F: Any = None, X: Any = None, stats: Any = None) -> None:
        self.archive = stats["archive"]

    def on_end(self, final_F: Any = None, final_stats: Any = None) -> None:
        return None


def _run(method: str, *, size: int = 8, rng_seed: int | None = None) -> tuple[Any, _LastArchive]:
    archive: dict[str, Any] = {"capacity": None, "final_selection": method, "final_size": size}
    if rng_seed is not None:
        archive["rng_seed"] = rng_seed
    config = (
        NSGAIIConfig.builder()
        .pop_size(20)
        .crossover("sbx", prob=0.9, eta=20.0)
        .mutation("pm", prob=1.0 / 6.0, eta=20.0)
        .selection("tournament", size=2)
        .external_archive(**archive)
        .live_callback_mode("population_archive")
        .build()
    )
    callback = _LastArchive()
    result = vamos.optimize("zdt1", algorithm="nsgaii", algorithm_config=config, max_evaluations=600, n_var=6, seed=SEED, live_viz=callback)
    return result, callback


@pytest.mark.parametrize("method", SUBSET_SELECTION_METHODS)
def test_it_selects_what_the_run_reports(method: str) -> None:
    result, callback = _run(method)
    subset = result.data["archive_subset"]
    archive_F = np.asarray(result.data["archive"]["F"])
    assert archive_F.shape[0] > subset["size"]  # the selection has something to choose

    indices = select_subset(archive_F, subset["size"], method, seed=SEED)

    assert subset["selection"] == method
    assert np.array_equal(indices, subset["indices"])
    assert np.array_equal(archive_F[indices], result.F)
    # The live preview of the last generation is the reported subset.
    preview = select_subset(callback.archive["F"], subset["size"], method, seed=SEED)
    assert np.array_equal(preview, subset["indices"])


def test_kmeans_with_the_archives_rng_seed() -> None:
    result, _ = _run("kmeans", rng_seed=11)
    archive_F = np.asarray(result.data["archive"]["F"])

    indices = select_subset(archive_F, 8, "kmeans", rng_seed=11)

    assert np.array_equal(indices, result.data["archive_subset"]["indices"])
    # The archive's rng_seed wins over the run's seed, as in the run.
    assert np.array_equal(select_subset(archive_F, 8, "kmeans", rng_seed=11, seed=SEED), indices)


def test_the_methods_are_the_final_selections_but_none() -> None:
    assert ("none", *SUBSET_SELECTION_METHODS) == typing.get_args(FinalSelection)
    assert vamos.algorithms.select_subset is final_subset.select_subset


def test_at_most_k_rows_are_kept_whole_in_their_order() -> None:
    F = np.array([[0.0, 1.0], [1.0, 0.0], [0.5, 0.5]])
    for method in SUBSET_SELECTION_METHODS:
        assert np.array_equal(select_subset(F, 3, method, seed=1), [0, 1, 2])
        assert len(select_subset(F, 2, method, seed=1)) == 2


def test_the_deterministic_methods_ignore_the_seeds() -> None:
    F = np.random.default_rng(0).random((40, 2))
    for method in ("farthest", "crowding", "hv_greedy"):
        assert np.array_equal(select_subset(F, 5, method), select_subset(F, 5, method, rng_seed=3, seed=9))


@pytest.mark.parametrize(
    ("F", "k", "method", "kwargs", "match"),
    [
        (np.zeros(4), 2, "crowding", {}, "two-dimensional"),
        (np.zeros((4, 2)), 0, "crowding", {}, "positive integer"),
        (np.zeros((4, 2)), True, "crowding", {}, "positive integer"),
        (np.zeros((4, 2)), 2, "none", {}, "Unknown subset selection"),
        (np.zeros((4, 2)), 2, "knn", {}, "Unknown subset selection"),
        (np.zeros((4, 2)), 2, "kmeans", {}, "rng_seed or the run's seed"),
        (np.zeros((4, 2)), 2, "kmeans", {"seed": 1.5}, "seed must be an integer"),
    ],
)
def test_invalid_arguments(F: np.ndarray, k: int, method: str, kwargs: dict[str, Any], match: str) -> None:
    with pytest.raises(ConfigurationError, match=match):
        select_subset(F, k, method, **kwargs)
