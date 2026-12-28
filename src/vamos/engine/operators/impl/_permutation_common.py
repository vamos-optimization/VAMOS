from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any, TypeAlias

import numpy as np
from numpy.typing import NDArray

from .flags import should_use_numba_variation

if TYPE_CHECKING:
    from vamos.foundation.kernel.permutation_kernels import PermutationKernels

PermArray: TypeAlias = NDArray[np.integer[Any]]
PermVec: TypeAlias = PermArray
PermPop: TypeAlias = PermArray
IndexArray: TypeAlias = NDArray[np.integer[Any]]
RNG: TypeAlias = np.random.Generator
CrossoverBuilder: TypeAlias = Callable[[PermVec, PermVec, RNG], tuple[PermVec, PermVec]]
Adjacency: TypeAlias = list[set[int]]

_SWAP_ROWS_JIT: Callable[[np.ndarray, np.ndarray, np.ndarray, np.ndarray], None] | None = None
_SWAP_ROWS_JIT_DISABLED = False


def _use_numba_variation() -> bool:
    return should_use_numba_variation()


def get_swap_rows_jit() -> Callable[[np.ndarray, np.ndarray, np.ndarray, np.ndarray], None] | None:
    global _SWAP_ROWS_JIT, _SWAP_ROWS_JIT_DISABLED
    # The choice is read on every call: a kernel compiled for one run must not serve a later run without it.
    if _SWAP_ROWS_JIT_DISABLED or not _use_numba_variation():
        return None
    if _SWAP_ROWS_JIT is not None:
        return _SWAP_ROWS_JIT
    try:
        from numba import njit
    except ImportError:
        _SWAP_ROWS_JIT_DISABLED = True
        return None

    @njit(cache=True)  # type: ignore[untyped-decorator]
    def _swap_rows_jit(X: np.ndarray, rows: np.ndarray, first: np.ndarray, second: np.ndarray) -> None:
        for idx in range(rows.shape[0]):
            r = rows[idx]
            a = first[idx]
            b = second[idx]
            tmp = X[r, a]
            X[r, a] = X[r, b]
            X[r, b] = tmp

    _SWAP_ROWS_JIT = _swap_rows_jit
    return _SWAP_ROWS_JIT


def random_permutation_population(pop_size: int, n_var: int, rng: RNG) -> PermPop:
    if pop_size <= 0 or n_var <= 0:
        raise ValueError("pop_size and n_var must be positive integers.")
    keys = rng.random((pop_size, n_var))
    return np.argsort(keys, axis=1).astype(np.int32, copy=False)


def validate_permutation_population(
    X: np.ndarray, *, label: str = "permutation population", kernels: PermutationKernels | None = None
) -> PermPop:
    """Validate and coerce a population whose rows must be permutations of 0..n-1."""
    arr = np.asarray(X)
    if arr.ndim != 2:
        raise ValueError(f"{label} must be a 2D array.")
    n_var = arr.shape[1]
    if n_var <= 0:
        raise ValueError(f"{label} must have at least one variable.")

    if np.issubdtype(arr.dtype, np.integer):
        perm = arr.astype(np.int64, copy=False)
    else:
        arr_float = np.asarray(arr, dtype=float)
        if not np.isfinite(arr_float).all() or not np.all(arr_float == np.floor(arr_float)):
            raise ValueError(f"{label} for permutation encoding must contain integer-valued genes.")
        perm = arr_float.astype(np.int64)

    if kernels is not None:
        wrong = kernels.invalid_row(perm)
    else:
        valid = (np.sort(perm, axis=1) == np.arange(n_var, dtype=np.int64)).all(axis=1)
        wrong = -1 if valid.all() else int(np.argmin(valid))
    if wrong >= 0:
        raise ValueError(
            f"{label} row {wrong} must be a permutation of 0..{n_var - 1}; duplicate genes or external labels are not supported."
        )
    return perm.astype(np.int32, copy=False)


def ensure_distinct_indices(idx: IndexArray, upper: int, rng: RNG) -> None:
    if idx.size == 0 or upper < 2:
        return
    same = idx[:, 0] == idx[:, 1]
    while np.any(same):
        idx[same, 1] = rng.integers(0, upper, size=int(np.count_nonzero(same)))
        same = idx[:, 0] == idx[:, 1]


def trim_offspring(offspring: PermPop, n_original: int) -> PermPop:
    return offspring[:n_original] if n_original % 2 else offspring


def many_cut_points(count: int, length: int, rng: RNG) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """What ``count`` calls to :func:`two_cut_points` give, with the same random numbers."""
    a, b = rng.integers(0, np.tile([length, length - 1], count)).reshape(count, 2).T
    b = b + (b >= a)
    return np.minimum(a, b), np.maximum(a, b)


def two_cut_points(length: int, rng: RNG) -> tuple[int, int]:
    if length < 2:
        return 0, 0
    a = rng.integers(0, length)
    b = rng.integers(0, length - 1)
    if b >= a:
        b += 1
    if a > b:
        a, b = b, a
    return int(a), int(b)


__all__ = [
    "Adjacency",
    "CrossoverBuilder",
    "IndexArray",
    "PermPop",
    "PermVec",
    "RNG",
    "ensure_distinct_indices",
    "get_swap_rows_jit",
    "random_permutation_population",
    "validate_permutation_population",
    "trim_offspring",
    "two_cut_points",
]
