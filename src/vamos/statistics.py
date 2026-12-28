"""Stable facade for the statistics that compare algorithms; it re-exports the foundation layer's functions.

Studio, ``vamos bench``, ``vamos tune`` and the analysis helpers of ``vamos.ux.api`` take their tests, corrections,
effect sizes and ranks from the same functions, so the same data give the same numbers everywhere.

A test returns ``(statistic, p_value)``. When samples cannot differ, because every value is the same, the p-value is 1
and not NaN. The functions that rank or compare take the indicator's direction: ``higher_is_better=True`` for the
hypervolume, ``False`` for IGD+ and the other distances.

**Development after 1.6.0:** new.
"""

from vamos.foundation.statistics import (
    a12,
    a12_magnitude,
    adjust_p_values,
    attainment_surface_2d,
    average_ranks,
    benjamini_hochberg,
    friedman,
    holm,
    nemenyi_critical_difference,
    rank_sum_test,
    signed_rank_test,
)

__all__ = [
    "a12",
    "a12_magnitude",
    "adjust_p_values",
    "attainment_surface_2d",
    "average_ranks",
    "benjamini_hochberg",
    "friedman",
    "holm",
    "nemenyi_critical_difference",
    "rank_sum_test",
    "signed_rank_test",
]
