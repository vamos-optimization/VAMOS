"""Empirical attainment surfaces of two-objective runs (Fonseca and Fleming, 1996; Grunert da Fonseca et al., 2001)."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray


def attainment_surface_2d(fronts: Sequence[ArrayLike], level: int) -> NDArray[np.float64]:
    """The ``level``-attainment surface of two-objective runs, both objectives minimized.

    A point is attained by a run when one of the run's points is no worse in both objectives.
    The surface is the staircase of the points attained by at least ``level`` of the runs, given by
    its corners sorted by the first objective. Runs without points are left out; an empty array
    comes back when ``level`` is not between 1 and the number of remaining runs.
    """
    runs = [np.atleast_2d(np.asarray(front, dtype=float)) for front in fronts if np.size(front)]
    if not runs or not 1 <= level <= len(runs):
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
