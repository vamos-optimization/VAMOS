from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from ._permutation_common import (
    RNG,
    PermPop,
    PermVec,
    ensure_distinct_indices,
    get_swap_rows_jit,
    many_cut_points,
    two_cut_points,
    validate_permutation_population,
)

if TYPE_CHECKING:
    from vamos.foundation.kernel.permutation_kernels import PermutationKernels

# Change the given rows, which come with the number of items, in place.
CompiledRows = Callable[[PermPop, NDArray[np.int64], int, RNG], None]


def swap_mutation(X: PermPop, prob: float, rng: RNG, kernels: PermutationKernels | None = None) -> None:
    validate_permutation_population(X, label="X", kernels=kernels)
    N, D = X.shape
    if N == 0 or D < 2:
        return
    prob = float(np.clip(prob, 0.0, 1.0))
    if prob <= 0.0:
        return
    rows = np.flatnonzero(rng.random(N) <= prob)
    if rows.size == 0:
        return
    idx_pairs = rng.integers(0, D, size=(rows.size, 2))
    ensure_distinct_indices(idx_pairs, D, rng)
    first = idx_pairs[:, 0]
    second = idx_pairs[:, 1]
    if kernels is not None:
        kernels.swap_items(X, rows, first, second)
        return
    jit_fn = get_swap_rows_jit()
    if jit_fn is not None:
        jit_fn(X, rows.astype(np.int64), first.astype(np.int64), second.astype(np.int64))
        return
    tmp = X[rows, first].copy()
    X[rows, first] = X[rows, second]
    X[rows, second] = tmp


def insert_mutation(X: PermPop, prob: float, rng: RNG, kernels: PermutationKernels | None = None) -> None:
    if kernels is None:
        return _apply_row_mutation(X, prob, rng, _insert_row_mutation)

    def compiled(X: PermPop, rows: NDArray[np.int64], n: int, rng: RNG) -> None:
        origin, target = rng.integers(0, np.tile([n, n - 1], rows.size)).reshape(rows.size, 2).T
        kernels.move_items(X, rows, origin, target + (target >= origin))

    return _apply_row_mutation(X, prob, rng, _insert_row_mutation, kernels, compiled)


def scramble_mutation(X: PermPop, prob: float, rng: RNG, max_segment_length: int = 0, kernels: PermutationKernels | None = None) -> None:
    def scramble(row: PermVec, rng: RNG) -> None:
        _scramble_row_mutation(row, rng, max_segment_length=max_segment_length)

    _apply_row_mutation(X, prob, rng, scramble, kernels)


def inversion_mutation(X: PermPop, prob: float, rng: RNG, kernels: PermutationKernels | None = None) -> None:
    _apply_row_mutation(X, prob, rng, _inversion_row_mutation, kernels, _reversal(kernels))


def displacement_mutation(X: PermPop, prob: float, rng: RNG, kernels: PermutationKernels | None = None) -> None:
    _apply_row_mutation(X, prob, rng, _displacement_row_mutation, kernels)


def two_opt_mutation(X: PermPop, prob: float, rng: RNG, kernels: PermutationKernels | None = None) -> None:
    """A 2-opt move: reverse the segment between two random positions.

    On a tour, removing two edges and reconnecting the path reverses the segment
    between them, so this is the same operator as :func:`inversion_mutation`, with
    the same random draws; the name is kept for routing problems.
    """
    _apply_row_mutation(X, prob, rng, _two_opt_row_mutation, kernels, _reversal(kernels))


def _reversal(kernels: PermutationKernels | None) -> CompiledRows | None:
    """The compiled reversal of the segment between two random positions of each row."""
    if kernels is None:
        return None
    return lambda X, rows, n, rng: kernels.reverse_segments(X, rows, *many_cut_points(rows.size, n, rng))


def _apply_row_mutation(
    X: PermPop,
    prob: float,
    rng: RNG,
    mut_fn: Callable[[PermVec, RNG], None],
    kernels: PermutationKernels | None = None,
    compiled: CompiledRows | None = None,
) -> None:
    validate_permutation_population(X, label="X", kernels=kernels)
    N, D = X.shape
    if N == 0 or D < 2:
        return
    prob = float(np.clip(prob, 0.0, 1.0))
    if prob <= 0.0:
        return
    rows = np.flatnonzero(rng.random(N) <= prob)
    if compiled is not None:
        compiled(X, rows, D, rng)
        return
    for idx in rows:
        mut_fn(X[idx], rng)


def _insert_row_mutation(row: PermVec, rng: RNG) -> None:
    """Move the gene at a random position ``i`` to another random position ``j``, to the left or right."""
    n = row.size
    i = int(rng.integers(0, n))
    j = int(rng.integers(0, n - 1))
    if j >= i:
        j += 1
    gene = row[i]
    if i < j:
        row[i:j] = row[i + 1 : j + 1]
        row[j] = gene
    else:
        row[j + 1 : i + 1] = row[j:i]
        row[j] = gene


def _scramble_row_mutation(row: PermVec, rng: RNG, max_segment_length: int = 0) -> None:
    """Shuffle the genes between two distinct random positions, both included.

    The segment has at least two genes (at most ``max_segment_length`` when it is
    positive), so the shuffle can change the row.
    """
    n = row.size
    if n < 2:
        return
    lo, hi = two_cut_points(n, rng)
    if max_segment_length > 0 and hi - lo + 1 > max_segment_length:
        hi = lo + max_segment_length - 1
    segment = row[lo : hi + 1].copy()
    rng.shuffle(segment)
    row[lo : hi + 1] = segment


def _inversion_row_mutation(row: PermVec, rng: RNG) -> None:
    lo, hi = two_cut_points(row.size, rng)
    row[lo : hi + 1] = row[lo : hi + 1][::-1]


def _displacement_row_mutation(row: PermVec, rng: RNG) -> None:
    """Move the genes between two random cuts to another random place.

    The ``n + 1`` cuts include both ends of the row, so every gene can be in the segment.
    """
    n = row.size
    lo, hi = two_cut_points(n + 1, rng)
    while hi - lo == n:  # The whole row has no other place.
        lo, hi = two_cut_points(n + 1, rng)
    segment = row[lo:hi].copy()
    remaining = np.concatenate([row[:lo], row[hi:]])
    insert_pos = int(rng.integers(0, remaining.size))
    if insert_pos >= lo:  # lo is where the segment was.
        insert_pos += 1
    row[:] = np.concatenate([remaining[:insert_pos], segment, remaining[insert_pos:]])


def _two_opt_row_mutation(row: PermVec, rng: RNG) -> None:
    lo, hi = two_cut_points(row.size, rng)
    if hi > lo:
        row[lo : hi + 1] = row[lo : hi + 1][::-1]


__all__ = [
    "displacement_mutation",
    "insert_mutation",
    "inversion_mutation",
    "scramble_mutation",
    "swap_mutation",
    "two_opt_mutation",
]
