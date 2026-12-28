"""Rankings of algorithms over problems (Demsar, 2006).

A score matrix has one row per problem and one column per algorithm. Each problem ranks the
algorithms, rank 1 the best, with average ranks for ties; an infinity ranks as the largest or
smallest value.
"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import ArrayLike, NDArray

from vamos.foundation.statistics.multiple_testing import holm

# Two-tailed Nemenyi critical values q_alpha for k = 2..10 algorithms (Demsar, 2006, Table 5):
# the studentized range quantile with infinite degrees of freedom over sqrt(2).
_NEMENYI_Q: dict[float, tuple[float, ...]] = {
    0.05: (1.960, 2.343, 2.569, 2.728, 2.850, 2.949, 3.031, 3.102, 3.164),
    0.10: (1.645, 2.052, 2.291, 2.459, 2.589, 2.693, 2.780, 2.855, 2.920),
}


def rank_rows(scores: ArrayLike, *, higher_is_better: bool) -> NDArray[np.float64]:
    """The rank of every algorithm on every problem: rank 1 is the best, ties share their average rank."""
    from scipy import stats  # type: ignore[import-untyped]

    data = _matrix(scores)
    oriented = -data if higher_is_better else data
    if data.size == 0:
        return np.empty_like(data)
    return np.asarray(stats.rankdata(oriented, axis=1), dtype=float)


def average_ranks(scores: ArrayLike, *, higher_is_better: bool) -> NDArray[np.float64]:
    """The average rank of every algorithm over the problems."""
    return np.asarray(rank_rows(scores, higher_is_better=higher_is_better).mean(axis=0), dtype=float)


def friedman(scores: ArrayLike) -> tuple[float, float]:
    """Friedman's chi-square statistic and p-value of a score matrix, with SciPy's tie correction.

    The test needs at least 2 problems, at least 3 algorithms and no NaN. When every problem ties
    all the algorithms there is no evidence of a difference: the statistic is 0 and the p-value 1.
    The direction of the scores does not change the test.
    """
    from scipy import stats

    data = _matrix(scores)
    n_problems, n_algorithms = data.shape
    if n_algorithms < 3:
        raise ValueError(f"The Friedman test needs at least 3 algorithms; got {n_algorithms}. Compare two with a signed-rank test.")
    if n_problems < 2:
        raise ValueError(f"The Friedman test needs at least 2 problems; got {n_problems}.")
    if np.isnan(data).any():
        raise ValueError("The Friedman test cannot rank NaN scores; drop or impute them first.")
    if np.all(data == data[:, :1]):
        return 0.0, 1.0
    result = stats.friedmanchisquare(*data.T)
    return float(result.statistic), float(result.pvalue)


def nemenyi_critical_difference(n_algorithms: int, n_problems: int, alpha: float = 0.05) -> float:
    """Nemenyi's critical difference: two algorithms whose average ranks differ by at least this much differ at level ``alpha``.

    With ``k`` algorithms on ``n`` problems it is ``q_alpha * sqrt(k (k + 1) / (6 n))``, where ``q_alpha`` is
    the two-tailed critical value for ``k`` algorithms: Demsar (2006), Table 5, for alpha 0.05 and 0.10 with
    k <= 10, and otherwise the studentized range quantile with infinite degrees of freedom divided by sqrt(2).
    It needs at least 2 algorithms and 1 problem.
    """
    k, n = n_algorithms, n_problems
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must lie strictly between 0 and 1; got {alpha}.")
    if k < 2 or n < 1:
        raise ValueError(f"The critical difference needs at least 2 algorithms and 1 problem; got {k} and {n}.")
    table = _NEMENYI_Q.get(alpha)
    if table is not None and k - 2 < len(table):
        q = table[k - 2]
    else:
        from scipy import stats

        q = float(stats.studentized_range.ppf(1.0 - alpha, k, np.inf)) / math.sqrt(2.0)
    return q * math.sqrt(k * (k + 1) / (6.0 * n))


def cd_groups(ranks: ArrayLike, cd: float) -> list[tuple[int, int]]:
    """Maximal groups, as index ranges into the sorted ranks, whose ranks differ by less than ``cd``."""
    ordered = sorted(float(rank) for rank in np.asarray(ranks, dtype=float).ravel())
    groups: list[tuple[int, int]] = []
    for start in range(len(ordered)):
        end = start
        while end + 1 < len(ordered) and ordered[end + 1] - ordered[start] < cd:
            end += 1
        if end > start and not any(s <= start and end <= e for s, e in groups):
            groups.append((start, end))
    return groups


def holm_against_pivot(ranks: ArrayLike, pivot: int, n: int) -> list[tuple[float, float, float]]:
    """``(z, p, Holm-adjusted p)`` of every algorithm's average rank against the pivot's (Demsar, 2006).

    ``z = (R_i - R_pivot) / sqrt(k (k + 1) / (6 n))`` for ``k`` algorithms on ``n`` problems, with a
    two-sided normal p-value; Holm's correction runs over the ``k - 1`` comparisons, and the pivot
    has p-values 1.
    """
    from scipy import stats

    r = np.asarray(ranks, dtype=float).ravel()
    k = r.size
    se = math.sqrt(k * (k + 1) / (6.0 * n))
    z = (r - r[pivot]) / se
    p = 2.0 * stats.norm.sf(np.abs(z))
    others = [index for index in range(k) if index != pivot]
    adjusted = np.ones(k)
    if others:
        adjusted[others] = holm(p[others])
    return [(float(z[i]), float(p[i]) if i != pivot else 1.0, float(adjusted[i])) for i in range(k)]


def _matrix(scores: ArrayLike) -> NDArray[np.float64]:
    data = np.asarray(scores, dtype=float)
    if data.ndim != 2:
        raise ValueError("scores must be 2-dimensional (n_problems, n_algorithms).")
    return data


__all__ = ["average_ranks", "cd_groups", "friedman", "holm_against_pivot", "nemenyi_critical_difference", "rank_rows"]
