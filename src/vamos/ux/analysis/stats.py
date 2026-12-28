"""Rank-based comparisons of algorithms over problems, and the critical-difference plot.

The tests come from ``vamos.foundation.statistics``; this module shapes their results for
analysis and plots them.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

from vamos.foundation.statistics import friedman, holm, nemenyi_critical_difference, paired_differences, rank_rows, signed_rank_test

if TYPE_CHECKING:
    from matplotlib.axes import Axes


def _require_matplotlib() -> Any:
    try:
        import matplotlib.pyplot as plt

        return plt
    except ImportError as exc:
        raise ImportError(
            'Statistics plotting requires matplotlib. Install with `pip install "vamos-optimization[analysis]"` or `pip install matplotlib`.'
        ) from exc


@dataclass
class FriedmanResult:
    statistic: float
    p_value: float
    ranks: NDArray[np.float64]
    avg_ranks: NDArray[np.float64]


@dataclass
class WilcoxonResult:
    """A paired signed-rank test; ``p_adjusted`` is Holm's over all the pairs of the call."""

    algo_i: str
    algo_j: str
    statistic: float
    p_value: float
    p_adjusted: float = math.nan
    significant: bool = False


def compute_ranks(scores: NDArray[np.float64], higher_is_better: bool = True) -> NDArray[np.float64]:
    """Per-problem ranks of the algorithms: rank 1 is the best, ties share their average rank."""
    return rank_rows(scores, higher_is_better=higher_is_better)


def friedman_test(scores: NDArray[np.float64], higher_is_better: bool = True) -> FriedmanResult:
    """
    Run Friedman test using ranks across problems.

    ``scores`` needs at least 2 problems (rows), at least 3 algorithms (columns) and no NaN.
    When every problem ties all the algorithms, the statistic is 0 and the p-value 1.
    """
    statistic, p_value = friedman(scores)
    ranks = rank_rows(scores, higher_is_better=higher_is_better)
    return FriedmanResult(statistic=statistic, p_value=p_value, ranks=ranks, avg_ranks=np.mean(ranks, axis=0))


def pairwise_wilcoxon(
    scores: NDArray[np.float64],
    algo_names: Sequence[str],
    higher_is_better: bool = True,
    alpha: float = 0.05,
) -> list[WilcoxonResult]:
    """
    Pairwise Wilcoxon signed-rank tests across algorithms.

    ``p_value`` is each test's raw p-value; ``p_adjusted`` corrects it with Holm's method over
    all the pairs, and ``significant`` is ``p_adjusted <= alpha``. Problems where two algorithms
    tie, a shared infinite penalty included, count as zero differences (Pratt's method).
    """
    scores = np.asarray(scores, dtype=float)
    if scores.ndim != 2:
        raise ValueError("scores must be 2-dimensional (n_problems, n_algorithms).")
    n_algos = scores.shape[1]
    if len(algo_names) != n_algos:
        raise ValueError("algo_names length must match number of algorithms.")
    oriented = scores if higher_is_better else -scores
    results: list[WilcoxonResult] = []
    for i in range(n_algos):
        for j in range(i + 1, n_algos):
            stat, p = signed_rank_test(paired_differences(oriented[:, i], oriented[:, j]))
            results.append(WilcoxonResult(algo_i=algo_names[i], algo_j=algo_names[j], statistic=stat, p_value=p))
    for item, adjusted in zip(results, holm([item.p_value for item in results]), strict=True):
        item.p_adjusted = float(adjusted)
        item.significant = bool(adjusted <= alpha)
    return results


def plot_critical_distance(
    avg_ranks: NDArray[np.float64],
    algo_names: Sequence[str],
    alpha: float = 0.05,
    n_problems: int | None = None,
    ax: Axes | None = None,
    show: bool = False,
) -> object:
    """
    Plot average ranks and, when ``n_problems`` is given, the Nemenyi critical difference.

    The bar length is :func:`vamos.statistics.nemenyi_critical_difference` for ``len(algo_names)`` algorithms at ``alpha``,
    which must lie strictly between 0 and 1. ``avg_ranks`` give rank 1 to the best algorithm,
    as :func:`compute_ranks` and :func:`friedman_test` do whatever the indicator's direction.
    """
    plt = _require_matplotlib()
    avg_ranks = np.asarray(avg_ranks, dtype=float)
    if avg_ranks.ndim != 1:
        raise ValueError("avg_ranks must be 1-dimensional.")
    if len(algo_names) != avg_ranks.shape[0]:
        raise ValueError("algo_names length must match avg_ranks length.")
    k = avg_ranks.shape[0]
    cd = nemenyi_critical_difference(k, n_problems, alpha) if n_problems and k > 1 else None
    ax = ax or plt.figure().add_subplot(111)
    ranks = avg_ranks
    y = np.zeros_like(ranks)
    ax.scatter(ranks, y, c="black")
    for idx, name in enumerate(algo_names):
        ax.text(ranks[idx], 0.02, name, rotation=45, ha="center", va="bottom")
    ax.set_yticks([])
    ax.set_xlabel("Average Rank (lower is better)")
    if cd is not None:
        xmin = ranks.min()
        ax.hlines(0.1, xmin, xmin + cd, colors="black")
        ax.vlines([xmin, xmin + cd], 0.08, 0.12, colors="black")
        ax.text(xmin + cd / 2, 0.13, f"CD={cd:.2f}", ha="center")
    if show:
        plt.show()
    return ax
