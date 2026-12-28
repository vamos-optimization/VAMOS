"""The random changes of a solution that ILS and VNS go on from."""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from vamos.engine.algorithm.components.perturbation import bit_flips, double_bridge, insertions, k_opt, perturb, swaps


def _edges(tour: np.ndarray) -> set[frozenset[int]]:
    return {frozenset((int(a), int(b))) for a, b in zip(tour, np.roll(tour, -1), strict=True)}


def _arcs(tour: np.ndarray) -> set[tuple[int, int]]:
    return {(int(a), int(b)) for a, b in zip(tour, np.roll(tour, -1), strict=True)}


@pytest.mark.parametrize("n", [8, 9, 50])
def test_the_double_bridge_changes_four_edges_and_reverses_nothing(n: int) -> None:
    rng = np.random.default_rng(n)
    tour = rng.permutation(n)
    changed = set()
    for _ in range(300):
        other = double_bridge(tour, rng)
        assert sorted(other) == list(range(n))
        removed, added = _arcs(tour) - _arcs(other), _arcs(other) - _arcs(tour)
        assert len(removed) == len(added) == 4
        changed.add(len(_edges(tour) - _edges(other)))
    # A new arc can only be an old edge backwards when a part has one city between two cuts.
    assert max(changed) == 4


def test_the_double_bridge_cuts_any_four_edges_with_the_same_probability() -> None:
    rng, tour, counts = np.random.default_rng(1), np.arange(6), {}
    for _ in range(15000):
        removed = frozenset(a for a, _ in _arcs(tour) - _arcs(double_bridge(tour, rng)))
        counts[removed] = counts.get(removed, 0) + 1

    assert set(counts) == {frozenset(cut) for cut in itertools.combinations(range(6), 4)}
    assert min(counts.values()) > 880 and max(counts.values()) < 1120  # 1000 each, with a deviation of 31.


def test_the_double_bridge_leaves_a_tour_without_four_edges_as_it_is() -> None:
    assert sorted(double_bridge(np.arange(4), np.random.default_rng(0))) == [0, 1, 2, 3]
    tour = np.arange(3)
    other = double_bridge(tour, np.random.default_rng(0))
    assert other.tolist() == [0, 1, 2] and other is not tour


def test_the_strength_of_swaps_and_bit_flips() -> None:
    rng = np.random.default_rng(2)
    tour, bits = np.arange(30), np.zeros(30, dtype=np.int64)

    assert all((swaps(tour, 1, rng) != tour).sum() == 2 for _ in range(50))
    assert max((swaps(tour, 4, rng) != tour).sum() for _ in range(50)) == 8
    assert all(bit_flips(bits, 5, rng).sum() == 5 for _ in range(50))
    assert bit_flips(bits[:3], 5, rng).sum() == 3 and bits.sum() == 0
    assert swaps(np.array([0]), 3, rng).tolist() == [0]


def _canonical(tour: tuple[int, ...]) -> tuple[int, ...]:
    """One array for each closed tour, whatever its first city and its direction."""
    start = tour.index(0)
    forwards = tour[start:] + tour[:start]
    return min(forwards, (0, *forwards[:0:-1]))


@pytest.mark.parametrize(("n", "strength"), [(5, 5), (6, 3), (30, 2), (30, 3), (30, 10), (30, 30), (200, 150)])
def test_k_opt_replaces_exactly_k_edges(n: int, strength: int) -> None:
    rng = np.random.default_rng(n + strength)
    tour = rng.permutation(n)
    for _ in range(200):
        other = k_opt(tour, strength, rng)
        assert sorted(other) == list(range(n))
        assert len(_edges(tour) - _edges(other)) == strength


def test_k_opt_reaches_every_tour_at_its_distance() -> None:
    rng, tour, counts = np.random.default_rng(3), np.arange(7), {}
    for _ in range(20000):
        other = _canonical(tuple(k_opt(tour, 3, rng).tolist()))
        counts[other] = counts.get(other, 0) + 1

    every = {_canonical((0, *rest)) for rest in itertools.permutations(range(1, 7))}
    assert set(counts) == {other for other in every if len(_edges(tour) - _edges(np.array(other))) == 3}
    # A part of one city gives the same tour in both directions, so the cuts around one weigh more, up to four times.
    assert max(counts.values()) < 5 * min(counts.values())


def test_k_opt_of_two_edges_is_a_uniform_two_opt_move() -> None:
    rng, tour, counts = np.random.default_rng(4), np.arange(8), {}
    for _ in range(20000):
        other = _canonical(tuple(k_opt(tour, 2, rng).tolist()))
        counts[other] = counts.get(other, 0) + 1

    assert len(counts) == 8 * 5 // 2
    assert min(counts.values()) > 880 and max(counts.values()) < 1120  # 1000 each, with a deviation of 31.


def test_k_opt_without_such_a_tour_returns_another_change() -> None:
    rng = np.random.default_rng(0)
    assert k_opt(np.arange(3), 2, rng).tolist() == [0, 1, 2] and k_opt(np.arange(9), 1, rng).tolist() == list(range(9))
    # Two tours of four cities share two edges, so none differs in four.
    assert sorted(k_opt(np.arange(4), 4, rng)) == [0, 1, 2, 3]
    assert len(_edges(np.arange(5)) - _edges(k_opt(np.arange(5), 9, rng))) == 5


def test_the_strength_of_insertions() -> None:
    rng, items = np.random.default_rng(5), np.arange(12)
    for _ in range(100):
        other = insertions(items, 1, rng)
        assert sorted(other) == list(range(12))
        assert any(np.delete(items, i).tolist() == [v for v in other if v != i] for i in range(12)) and (other != items).any()
    assert insertions(np.array([0]), 3, rng).tolist() == [0]


def test_an_unknown_perturbation_is_rejected() -> None:
    with pytest.raises(ValueError, match="Unknown perturbation 'shake'"):
        perturb(np.arange(5), "shake", 1, np.random.default_rng(0))
