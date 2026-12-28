"""Reference points for the hypervolume, from the fronts that it compares."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
from numpy.typing import NDArray

_OFFSET = 0.1


def near_nadir_reference(front: NDArray[np.float64]) -> NDArray[np.float64]:
    """Nadir of ``front`` plus 10 % of its range per objective, 1.1 after normalization as in pymoo and jMetal.

    An objective without range (a single point, or a flat front) takes 10 % of its nadir's magnitude, at least 0.1.
    """
    F = np.asarray(front, dtype=float)
    nadir = F.max(axis=0)
    span = nadir - F.min(axis=0)
    span = np.where(span > 0.0, span, np.maximum(np.abs(nadir), 1.0))
    return np.asarray(nadir + 0.1 * span, dtype=float)


def compute_hv_reference(fronts: Iterable[NDArray[np.float64]]) -> NDArray[np.float64]:
    """
    Build a hypervolume reference point that weakly dominates all supplied fronts.
    A small margin (10 %) is added to keep the reference outside
    the sampled region even when solutions lie on the boundary.
    """
    collected = []
    for idx, front in enumerate(fronts):
        if front is None:
            continue
        arr = np.asarray(front, dtype=float)
        if arr.size == 0:
            continue
        if arr.ndim != 2:
            raise ValueError(f"Front {idx} must be a 2D array; got shape {arr.shape}.")
        collected.append(arr)

    if not collected:
        raise ValueError("At least one non-empty front is required to compute a reference point.")

    n_obj = collected[0].shape[1]
    for arr in collected:
        if arr.shape[1] != n_obj:
            raise ValueError("All fronts must have the same number of objectives.")

    stacked = np.vstack(collected)
    max_vals = stacked.max(axis=0)
    margin = np.maximum(np.abs(max_vals) * _OFFSET, _OFFSET)
    return np.asarray(max_vals + margin, dtype=float)


__all__ = ["compute_hv_reference", "near_nadir_reference"]
