"""Two-sided rank tests: Mann-Whitney for independent samples, Wilcoxon signed-rank for paired ones."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray


def rank_sum_test(a: ArrayLike, b: ArrayLike) -> tuple[float, float]:
    """Two-sided Mann-Whitney U test of two independent samples: the U statistic of ``a`` and the p-value.

    SciPy's default method: the exact distribution for small samples without ties, otherwise the
    normal approximation with tie and continuity corrections. An infinity ranks as the largest or
    smallest value. When a sample is empty or every value is equal, the samples cannot differ: U is
    ``len(a) * len(b) / 2`` and the p-value 1.
    """
    from scipy import stats  # type: ignore[import-untyped]

    x = np.asarray(a, dtype=float).ravel()
    y = np.asarray(b, dtype=float).ravel()
    pooled = np.concatenate([x, y])
    if x.size == 0 or y.size == 0 or np.all(pooled == pooled[0]):
        return x.size * y.size / 2.0, 1.0
    result = stats.mannwhitneyu(x, y, alternative="two-sided")
    return float(result.statistic), float(result.pvalue)


def paired_differences(a: ArrayLike, b: ArrayLike) -> NDArray[np.float64]:
    """``a - b``, with equal pairs, a shared infinity included, as zero differences.

    ``inf - inf`` is NaN, which would drop the pair from a signed-rank test instead of counting it
    as the tie it is. An infinity against a finite value stays an infinite difference, the largest.
    """
    x = np.asarray(a, dtype=float)
    y = np.asarray(b, dtype=float)
    with np.errstate(invalid="ignore"):
        return np.asarray(np.where(x == y, 0.0, x - y), dtype=float)


def signed_rank_test(a: ArrayLike, b: ArrayLike | None = None) -> tuple[float, float]:
    """Two-sided Wilcoxon signed-rank test of two paired samples: the statistic and the p-value.

    ``a`` and ``b`` have one value per pair, such as the medians of two algorithms on each problem; with ``b``
    left out, ``a`` holds the differences. An infinity in both samples is a tie, and an infinity against a finite
    value is the largest difference.

    Zero differences count in the ranking and not in the statistic (Pratt's method). When every
    difference is zero there is no evidence of a difference: the statistic is 0 and the p-value 1.
    """
    from scipy import stats

    if b is None:
        d = np.asarray(a, dtype=float).ravel()
    else:
        x, y = np.asarray(a, dtype=float).ravel(), np.asarray(b, dtype=float).ravel()
        if x.size != y.size:
            raise ValueError(f"Paired samples need the same number of values; got {x.size} and {y.size}.")
        d = paired_differences(x, y)
    if np.all(d == 0.0):
        # SciPy 1.12 and earlier raise on an all-zero sample under Pratt's method, and later
        # versions divide by zero.
        return 0.0, 1.0
    result = stats.wilcoxon(d, zero_method="pratt", alternative="two-sided")
    return float(result.statistic), float(result.pvalue)


__all__ = ["paired_differences", "rank_sum_test", "signed_rank_test"]
