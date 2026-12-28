"""The displacement mutation moves any segment of a permutation, the last item included, to another place."""

from __future__ import annotations

from itertools import combinations

import numpy as np
import pytest

from vamos.engine.operators.impl.permutation import displacement_mutation

ROWS = 20_000


def _mutate(n: int) -> np.ndarray:
    X = np.tile(np.arange(n, dtype=np.int32), (ROWS, 1))
    displacement_mutation(X, 1.0, np.random.default_rng(0))
    return X


def _moves(n: int) -> set[tuple[int, ...]]:
    """Every result of moving one segment of 0 ... n - 1 to another place."""
    found = set()
    for lo, hi in combinations(range(n + 1), 2):
        rest = [*range(lo), *range(hi, n)]
        found |= {(*rest[:place], *range(lo, hi), *rest[place:]) for place in range(len(rest) + 1) if place != lo}
    return found


@pytest.mark.parametrize("n", [2, 3, 5])
def test_it_makes_every_move_of_a_segment_and_no_other_change(n: int) -> None:
    assert tuple(range(n)) not in _moves(n)
    assert {tuple(row) for row in _mutate(n).tolist()} == _moves(n)


@pytest.mark.parametrize("n", [3, 8])
def test_the_first_and_the_last_item_move_as_often(n: int) -> None:
    moved = (_mutate(n) != np.arange(n)).mean(axis=0)
    np.testing.assert_allclose(moved, moved[::-1], atol=0.02)
