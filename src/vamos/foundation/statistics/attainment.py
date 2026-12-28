"""Empirical attainment surfaces of two-objective runs (Fonseca and Fleming, 1996; Grunert da Fonseca et al., 2001)."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray


def attainment_surface_2d(fronts: Sequence[ArrayLike], level: int) -> NDArray[np.float64]:
    """The ``level``-attainment surface of two-objective runs, both objectives minimized.

    A point is attained by a run when one of the run's points is no worse in both objectives.
    The surface is the staircase of the points attained by at least ``level`` of the runs, given by
    its corners sorted by the first objective: level 1 is the best surface and ``len(fronts)`` the
    worst. A run without points attains nothing, so the surface is empty when fewer than ``level``
    runs have points.
    """
    if not 1 <= level <= len(fronts):
        raise ValueError(f"level must lie between 1 and the number of runs, {len(fronts)}; got {level}.")
    runs = [np.atleast_2d(np.asarray(front, dtype=float)) for front in fronts if np.size(front)]
    for run in runs:
        if run.ndim != 2 or run.shape[1] != 2:
            raise ValueError(f"Each front needs two columns, one per objective; got an array of shape {run.shape}.")
    if level > len(runs):
        return np.empty((0, 2))
    thresholds = np.unique(np.concatenate([front[:, 0] for front in runs]))
    best = np.full((len(runs), thresholds.size), np.inf)
    for row, front in enumerate(runs):
        order = np.argsort(front[:, 0])
        xs, running = front[order, 0], np.minimum.accumulate(front[order, 1])
        positions = np.searchsorted(xs, thresholds, side="right") - 1
        valid = positions >= 0
        best[row, valid] = running[positions[valid]]
    attained = np.sort(best, axis=0)[level - 1]
    with np.errstate(invalid="ignore"):  # inf - inf before the first attained threshold
        keep = np.isfinite(attained) & np.concatenate([[True], np.diff(attained) < 0])
    return np.column_stack([thresholds[keep], attained[keep]])


__all__ = ["attainment_surface_2d"]
