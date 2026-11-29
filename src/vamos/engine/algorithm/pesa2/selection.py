"""PESA-II's region-based selection (Corne, Jerram, Knowles and Oates, 2001, section 2.2).

"In region-based selection, the unit of selection is now a hyperbox, rather than an individual. A
selective fitness is derived for a hyperbox. Using any standard selection method, a hyperbox is
therefore selected, and the resulting individual chosen for genetic operations is randomly chosen
from the selected hyperbox." The hyperboxes are the occupied cells of the adaptive grid over the
archive (:mod:`vamos.engine.algorithm.components.grid_archive`), and a hyperbox's selective fitness
is the number of archive members in it, fewer being better.

Each parent comes from a binary tournament between two occupied hyperboxes drawn uniformly at
random, independently, as the paper's analysis computes it: with two occupied hyperboxes, "the
chance of choosing the least-occupied box ... is 1 - (1/2)^2 = 0.75", which is the chance that two
independent draws are not both the other box. The hyperbox with fewer members wins; two different
hyperboxes with as many members each win with probability 1/2, as in jMetal and Platypus. The
parent is a member of the winning hyperbox drawn uniformly at random.

For ``n`` parents the draws are, in this order: ``n`` pairs of hyperboxes, ``n`` coins for the
ties, and ``n`` members, all from the run's generator.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from vamos.engine.algorithm.components.grid_archive import bounds_of, cell_groups, grid_cells

IntArray = NDArray[np.int64]


def occupied_hyperboxes(F: NDArray[Any], bisections: int) -> tuple[IntArray, IntArray]:
    """The hyperbox of each archive member, as an index into the occupied hyperboxes, and how many members each holds.

    The grid spans the archive's bounds. The occupied hyperboxes are numbered in increasing order
    of their cells (see :func:`~vamos.engine.algorithm.components.grid_archive.cell_groups`).
    """
    lower, upper = bounds_of(F)
    cells, _ = grid_cells(F, lower, upper, bisections)
    return cell_groups(cells, bisections)


def region_based_selection(F: NDArray[Any], bisections: int, n: int, rng: np.random.Generator) -> IntArray:
    """The archive rows of ``n`` parents chosen by region-based selection over the archive ``F``."""
    box_of_member, counts = occupied_hyperboxes(F, bisections)
    # The members of each hyperbox, in archive order, are consecutive in ``members``.
    members = np.argsort(box_of_member, kind="stable")
    starts = np.cumsum(counts) - counts
    contestants = rng.integers(0, counts.size, size=(n, 2))
    coins = rng.random(n) < 0.5
    first, second = contestants[:, 0], contestants[:, 1]
    fewer_first, fewer_second = counts[first] < counts[second], counts[second] < counts[first]
    winners = np.where(fewer_first, first, np.where(fewer_second, second, np.where(coins, second, first)))
    picks = rng.integers(0, counts[winners])
    return np.asarray(members[starts[winners] + picks], dtype=np.int64)


__all__ = ["occupied_hyperboxes", "region_based_selection"]
