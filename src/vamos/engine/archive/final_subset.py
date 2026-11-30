"""The final subset of an external archive that a result reports (``ExternalArchiveConfig.final_selection``)."""

from __future__ import annotations

from numbers import Integral

import numpy as np
from numpy.typing import ArrayLike, NDArray

from vamos.foundation.exceptions import ConfigurationError

SUBSET_SELECTION_METHODS = ("farthest", "crowding", "hv_greedy", "kmeans")
"""The selections of ``ExternalArchiveConfig.final_selection`` other than ``"none"``, which reports the whole archive."""


def select_final_subset(F: NDArray[np.float64], selection: str, size: int, *, rng_seed: int = 0) -> NDArray[np.int_]:
    """Indices of the ``size`` rows of the archive's objectives ``F`` that ``selection`` keeps.

    ``selection`` is ``"farthest"``, ``"crowding"``, ``"hv_greedy"`` or ``"kmeans"``, the functions of
    :mod:`vamos.engine.algorithm.components.subset_selection` of the same name; ``kmeans`` is seeded with
    ``rng_seed``, so the same archive gives the same subset. An archive of at most ``size`` rows is kept
    whole, in its order.
    """
    from vamos.engine.algorithm.components.subset_selection import (
        select_top_k_crowding,
        select_top_k_farthest,
        select_top_k_hv_greedy,
        select_top_k_kmeans,
    )

    values = np.asarray(F, dtype=float)
    if values.shape[0] <= size:
        return np.arange(values.shape[0], dtype=int)
    if selection == "crowding":
        return np.asarray(select_top_k_crowding(values, size), dtype=int)
    if selection == "farthest":
        return np.asarray(select_top_k_farthest(values, size), dtype=int)
    if selection == "hv_greedy":
        return np.asarray(select_top_k_hv_greedy(values, size), dtype=int)
    if selection == "kmeans":
        return np.asarray(select_top_k_kmeans(values, size, rng=int(rng_seed)), dtype=int)
    raise ValueError(f"Unknown final_selection {selection!r}: expected farthest, crowding, hv_greedy or kmeans.")


def select_subset(F: ArrayLike, k: int, method: str, *, rng_seed: int | None = None, seed: int | None = None) -> NDArray[np.int_]:
    """Indices of the ``k`` rows of the objective vectors ``F`` that the final selection ``method`` keeps.

    This is the selection that ``external_archive(final_selection=method, final_size=k)`` applies to the
    external archive when a run ends: given the archive's objective vectors, it returns the indices
    that the result's ``data["archive_subset"]["indices"]`` holds, in the same order, so ``F[indices]``
    are the rows that the result reports. A live callback with ``live_callback_mode="population_archive"``
    can apply it to ``stats["archive"]["F"]`` to preview that subset during the run.

    Parameters
    ----------
    F : array_like
        The objective vectors, one row per solution, every objective minimized.
    k : int
        How many rows to keep: the archive's ``final_size``, or the population size when it has none.
        ``F`` with at most ``k`` rows is kept whole, in its order.
    method : str
        One of :data:`SUBSET_SELECTION_METHODS`: ``"farthest"``, ``"crowding"``, ``"hv_greedy"`` or
        ``"kmeans"``. ``final_selection="none"``, the default, selects nothing: the result reports the
        whole archive.
    rng_seed : int, optional
        The archive's ``rng_seed``, which seeds ``"kmeans"``.
    seed : int, optional
        The run's seed. ``"kmeans"`` without ``rng_seed`` uses the seed that a run derives from it, as
        ``optimize`` does for an archive without ``rng_seed``. The other methods are deterministic and
        ignore both seeds.

    Returns
    -------
    numpy.ndarray
        The indices of the kept rows of ``F``, ``min(k, len(F))`` of them.

    Raises
    ------
    ConfigurationError
        If ``F`` is not two-dimensional, ``k`` is not a positive integer, ``method`` is unknown, a seed
        is not an integer, or ``"kmeans"`` has neither seed.

    **Development after 1.5.3:** new.
    """
    values = np.asarray(F, dtype=float)
    if values.ndim != 2:
        raise ConfigurationError(f"F must be a two-dimensional array, one row per solution; got shape {values.shape}.")
    if isinstance(k, bool) or not isinstance(k, Integral) or int(k) < 1:
        raise ConfigurationError(f"k must be a positive integer; got {k!r}.")
    if method not in SUBSET_SELECTION_METHODS:
        raise ConfigurationError(f"Unknown subset selection {method!r}; expected one of: {', '.join(SUBSET_SELECTION_METHODS)}.")
    for name, value in (("rng_seed", rng_seed), ("seed", seed)):
        if value is not None and (isinstance(value, bool) or not isinstance(value, Integral)):
            raise ConfigurationError(f"{name} must be an integer or None; got {value!r}.")
    effective = 0
    if method == "kmeans":
        effective = _kmeans_seed(rng_seed, seed)
    return select_final_subset(values, method, int(k), rng_seed=effective)


def _kmeans_seed(rng_seed: int | None, seed: int | None) -> int:
    """The seed of a ``kmeans`` final selection: the archive's ``rng_seed``, or the one a run with ``seed`` derives."""
    if rng_seed is not None:
        return int(rng_seed)
    if seed is None:
        raise ConfigurationError(
            "The kmeans selection draws random numbers: pass the archive's rng_seed or the run's seed.",
            suggestion="Use select_subset(F, k, 'kmeans', seed=run_seed) for an archive without rng_seed.",
        )
    from .config import ExternalArchiveConfig
    from .factory import resolve_archive_seed

    # The archive's own resolution, so that the preview draws the stream that the run draws.
    archive = resolve_archive_seed(ExternalArchiveConfig(final_selection="kmeans"), int(seed))
    return 0 if archive.rng_seed is None else int(archive.rng_seed)


__all__ = ["SUBSET_SELECTION_METHODS", "select_final_subset", "select_subset"]
