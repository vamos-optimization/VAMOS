"""Every neighbourhood lists each distinct neighbour of a solution once, and starts again after the last."""

from __future__ import annotations

import itertools
from typing import Any

import numpy as np
import pytest

from vamos.foundation.kernel.local_moves import neighborhoods


def _canonical_tour(x: np.ndarray) -> tuple[int, ...]:
    x = np.roll(x, -int(np.flatnonzero(x == 0)[0]))
    return min(tuple(x.tolist()), tuple(np.roll(x[::-1], 1).tolist()))


@pytest.mark.parametrize("name", sorted(neighborhoods()))
@pytest.mark.parametrize("n", range(1, 8))
def test_a_neighborhood_lists_every_distinct_neighbor_once(name: str, n: int) -> None:
    moves = neighborhoods()[name]
    x = np.zeros(n, dtype=np.int64) if name == "bit_flip" else np.arange(n)
    same = _canonical_tour if name == "two_opt" else tuple

    def neighbor(i: int, j: int) -> Any:
        y = x.copy()
        moves.apply(y, i, j)
        return same(y)

    listed, move = [], moves.first
    for _ in range(moves.size(n)):
        listed.append(move)
        move = moves.next_move(n, *move)
    if listed:
        assert move == moves.first
    pairs = [(i, i) for i in range(n)] if name == "bit_flip" else list(itertools.permutations(range(n), 2))
    if name == "two_opt":
        pairs = [pair for pair in pairs if pair[0] < pair[1]]
    neighbors = {neighbor(*pair) for pair in pairs} - {same(x)}
    assert len(set(listed)) == len(listed) == len(neighbors)
    assert {neighbor(*pair) for pair in listed} == neighbors


@pytest.mark.parametrize("name", sorted(neighborhoods()))
@pytest.mark.parametrize("n", range(1, 8))
def test_a_random_move_is_any_move_with_the_same_probability(name: str, n: int) -> None:
    moves = neighborhoods()[name]
    size = moves.size(n)
    if size == 0:
        return
    # Points that split [0, 1) evenly among the choices of each number.
    first = size if name == "insertion" else n
    points = [((a + 0.5) / first, (b + 0.5) / (60 * n - 60)) for a in range(first) for b in range(60 * n - 60)] or [(0.5, 0.5)]
    counts: dict[tuple[int, int], int] = {}
    for u, v in points:
        move = moves.random_move(n, u, v)
        counts[move] = counts.get(move, 0) + 1

    listed, move = set(), moves.first
    for _ in range(size):
        listed.add(move)
        move = moves.next_move(n, *move)
    assert set(counts) == listed and max(counts.values()) == min(counts.values())
    assert moves.random_move(n, 0.0, 0.0) in listed and moves.random_move(n, np.nextafter(1, 0), np.nextafter(1, 0)) in listed


@pytest.mark.parametrize("n", [4, 5, 9])
@pytest.mark.parametrize("name", ["two_opt", "swap", "insertion", "bit_flip"])
def test_the_attributes_that_a_move_takes_and_gives(name: str, n: int) -> None:
    moves, rng = neighborhoods()[name], np.random.default_rng(n)
    x = rng.integers(0, 2, n) if name == "bit_flip" else rng.permutation(n)

    def attributes(solution: np.ndarray) -> set[tuple[int, int]]:
        if name == "two_opt":
            return {(int(min(a, b)), int(max(a, b))) for a, b in zip(solution, np.roll(solution, -1), strict=True)}
        return {(int(item), position) for position, item in enumerate(solution)}

    i, j = moves.first
    for _ in range(moves.size(n)):
        y = x.copy()
        moves.apply(y, i, j)
        lost, gained = moves.lost(x, i, j), moves.gained(x, i, j)
        had, has = attributes(x), attributes(y)
        pairs = {"lost": {lost[:2], lost[2:]}, "gained": {gained[:2], gained[2:]}}
        assert pairs["lost"] <= had - has and pairs["gained"] <= has - had
        if name != "insertion":  # The items between the two positions of an insertion also move, by one.
            assert pairs["lost"] == had - has and pairs["gained"] == has - had
        rows, columns = moves.memory_shape(n)
        assert all(0 <= a < rows and 0 <= b < columns for pair in pairs.values() for a, b in pair)
        i, j = moves.next_move(n, i, j)
