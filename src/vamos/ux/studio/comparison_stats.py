"""How VAMOS Studio names and reads its comparisons of algorithms.

Runs of different algorithms are independent, so per-problem comparisons use the two-sided
Mann-Whitney rank-sum test and the Vargha-Delaney A12 effect size. Across problems, the median of
each algorithm on each problem forms a blocked design for the Friedman test, Demsar's average ranks,
the Nemenyi critical difference and Holm's post-hoc test against a pivot algorithm. The tests come
from ``vamos.foundation.statistics``.
"""

from __future__ import annotations

# The keys are the corrections of vamos.foundation.statistics.adjust_p_values.
CORRECTIONS: dict[str, str] = {"holm": "Holm", "bh": "Benjamini-Hochberg", "none": "No correction"}


def verdict(p_adjusted: float, effect: float, alpha: float) -> str:
    """``+`` when the contender is significantly better, ``-`` when worse, ``=`` otherwise."""
    if p_adjusted >= alpha or effect == 0.5:
        return "="
    return "+" if effect > 0.5 else "-"


__all__ = ["CORRECTIONS", "verdict"]
