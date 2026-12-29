"""The reef of CRO: squares that are empty or hold a coral, and what happens in them (Salcedo-Sanz et al., 2014, section 3)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from vamos.engine.algorithm.components.single_objective import best_row, better
from vamos.foundation.kernel.settlement import settled
from vamos.foundation.kernel.single_objective_kernels import SingleObjectiveKernels

FloatArray = NDArray[np.float64]


@dataclass
class Corals:
    """Evaluated solutions: corals of a reef, or the larvae that want to be."""

    X: NDArray[Any]
    F: FloatArray
    G: FloatArray | None
    V: FloatArray

    def rows(self, which: NDArray[Any]) -> Corals:
        """A copy of some of them."""
        return Corals(self.X[which], self.F[which], None if self.G is None else self.G[which], self.V[which])


def together(groups: Sequence[Corals]) -> Corals:
    """The solutions of every group, one group after another."""
    G = [group.G for group in groups if group.G is not None]
    return Corals(
        np.concatenate([group.X for group in groups]),
        np.concatenate([group.F for group in groups]),
        np.concatenate(G) if G else None,
        np.concatenate([group.V for group in groups]),
    )


def best_coral(corals: Corals) -> Corals:
    """The best of them, as one row."""
    return corals.rows(np.array([best_row(corals.F, corals.V)]))


class Reef:
    """The squares of a reef. A larva draws its squares uniformly from all of them, so their arrangement in rows and columns does not matter."""

    def __init__(self, squares: int, corals: Corals, rng: np.random.Generator, kernels: SingleObjectiveKernels | None) -> None:
        """Put ``corals`` in random squares, one in each, and leave the others empty."""
        places = rng.permutation(squares)[: corals.X.shape[0]]
        self.occupied = np.zeros(squares, dtype=np.bool_)
        self.occupied[places] = True
        self._corals = Corals(
            np.zeros((squares, corals.X.shape[1]), dtype=corals.X.dtype),
            np.zeros((squares, corals.F.shape[1])),
            None if corals.G is None else np.zeros((squares, corals.G.shape[1])),
            np.zeros(squares),
        )
        self._kernels = kernels
        self._put(places, corals)

    @property
    def squares(self) -> int:
        """The squares, with and without a coral."""
        return int(self.occupied.shape[0])

    def corals(self) -> Corals:
        """A copy of the living corals, in the order of their squares."""
        return self._corals.rows(np.flatnonzero(self.occupied))

    def settle(self, larvae: Corals, attempts: int, rng: np.random.Generator) -> None:
        """Let the larvae settle in order, each in the first of ``attempts`` random squares that is empty or whose coral is worse.

        The squares of a larva are drawn with replacement, so it may try one twice.
        """
        places = rng.integers(0, self.squares, size=(larvae.V.shape[0], attempts))
        owner = settled(places, larvae.V, larvae.F[:, 0], self._corals.V, self._corals.F[:, 0], self.occupied, self._kernels)
        taken = np.flatnonzero(owner >= 0)
        self._put(taken, larvae.rows(owner[taken]))
        self.occupied[taken] = True

    def bud(self, fraction: float, attempts: int, rng: np.random.Generator) -> None:
        """Copy the best ``fraction`` of the corals and let the copies settle, the best one first."""
        ranked = self.ranked()
        self.settle(self._corals.rows(ranked[: share(fraction, ranked.shape[0])]), attempts, rng)

    def depredate(self, fraction: float, survivors: int = 1) -> None:
        """Empty the squares of the worst ``fraction`` of the corals, but for the best ``survivors``."""
        ranked = self.ranked()
        alive = max(ranked.shape[0] - share(fraction, ranked.shape[0]), survivors)
        self.occupied[ranked[alive:]] = False

    def replace(self, x: NDArray[Any], improved: Corals) -> None:
        """Put ``improved`` in the place of the coral ``x`` or, if it is not in the reef, of the worst one when it is better."""
        reef = self._corals
        places = np.flatnonzero(self.occupied & (reef.X == x).all(axis=1))[:1]
        if not places.shape[0]:
            worst = self.ranked()[-1]
            if not better(improved.V[0], improved.F[0, 0], reef.V[worst], reef.F[worst, 0]):
                return
            places = np.array([worst])
        self._put(places, improved)

    def ranked(self) -> NDArray[np.intp]:
        """The squares with a coral, from the best to the worst by the feasibility rule; equally good ones, in their order."""
        places = np.flatnonzero(self.occupied)
        return places[np.lexsort((self._corals.F[places, 0], self._corals.V[places]))]

    def _put(self, places: NDArray[Any], corals: Corals) -> None:
        reef = self._corals
        reef.X[places], reef.F[places], reef.V[places] = corals.X, corals.F, corals.V
        if reef.G is not None and corals.G is not None:
            reef.G[places] = corals.G


def share(fraction: float, count: int) -> int:
    """The nearest integer to ``fraction`` of ``count``, a half upwards."""
    return int(np.floor(fraction * count + 0.5))


__all__ = ["Corals", "Reef", "best_coral", "share", "together"]
