"""The order crossover ``ox`` keeps a segment between two cuts and reads the other parent from the second one."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from vamos.engine.operators.impl.permutation import order_crossover


class _Cuts:
    """A generator whose only segment runs from ``first`` to ``last``, in any order."""

    def __init__(self, *cuts: int) -> None:
        self.cuts = cuts

    def random(self, size: Any = None) -> np.ndarray:
        return np.zeros(size)

    def integers(self, low: int, high: int, size: Any = None) -> np.ndarray:
        assert low <= min(self.cuts) and max(self.cuts) < high
        return np.array([self.cuts])


def _two_cuts(donor: np.ndarray, filler: np.ndarray, first: int, last: int) -> list[int]:
    """The rule, item by item: both the reading and the writing start after the segment and wrap around."""
    n = len(donor)
    child: list[int | None] = [int(item) if first <= position <= last else None for position, item in enumerate(donor)]
    position = (last + 1) % n
    for step in range(n):
        item = int(filler[(last + 1 + step) % n])
        if item not in child:
            child[position] = item
            position = (position + 1) % n
    return [item for item in child if item is not None]


def test_the_published_example() -> None:
    # Larrañaga et al. (1999), section 4.3.3: the cuts are after the second and the fifth city.
    parents = np.array([[1, 2, 3, 4, 5, 6, 7, 8], [2, 4, 6, 8, 7, 5, 3, 1]]) - 1
    children = order_crossover(parents, 1.0, _Cuts(2, 4))  # type: ignore[arg-type]
    assert (children + 1).tolist() == [[8, 7, 3, 4, 5, 1, 2, 6], [4, 5, 6, 8, 7, 1, 2, 3]]


@pytest.mark.parametrize("cuts", [(3, 6), (6, 3)])
def test_the_example_of_the_reference(cuts: tuple[int, int]) -> None:
    # docs/reference/algorithms.md: the segment 4567 of 123456789.
    parents = np.array([[1, 2, 3, 4, 5, 6, 7, 8, 9], [9, 3, 7, 8, 2, 6, 5, 1, 4]]) - 1
    children = order_crossover(parents, 1.0, _Cuts(*cuts))  # type: ignore[arg-type]
    assert (children + 1).tolist() == [[3, 8, 2, 4, 5, 6, 7, 1, 9], [3, 4, 7, 8, 2, 6, 5, 9, 1]]


@pytest.mark.parametrize("n", [2, 3, 5, 8])
def test_every_segment_follows_the_rule(n: int) -> None:
    rng = np.random.default_rng(n)
    for first in range(n):
        for last in range(first + 1, n):
            p1, p2 = rng.permutation(n), rng.permutation(n)
            children = order_crossover(np.stack([p1, p2]), 1.0, _Cuts(first, last))  # type: ignore[arg-type]
            assert children.tolist() == [_two_cuts(p1, p2, first, last), _two_cuts(p2, p1, first, last)]


def test_no_position_is_favoured() -> None:
    # Up to VAMOS 1.6.0 the segment left out the last position, which took 25 % of its items from the child's first parent
    # where the first position took 41 %, and the other parent's items were shifted.
    n, pairs = 8, 20_000
    rng = np.random.default_rng(1)
    parents = np.argsort(rng.random((2 * pairs, n)), axis=1).reshape(pairs, 2, n)
    child = order_crossover(parents.reshape(-1, n), 1.0, np.random.default_rng(2)).reshape(pairs, 2, n)[:, 0]
    kept = (child == parents[:, 0]).mean(axis=0)
    np.testing.assert_allclose(kept, kept[::-1], atol=0.02)
    # Items of the second parent stay in place more often than by chance, 1/8.
    assert ((child == parents[:, 1]).mean(axis=0) > 0.13).all()
