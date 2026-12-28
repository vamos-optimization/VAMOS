"""The statistics VAMOS uses to compare algorithms, in one place.

Studio, the analysis helpers, benchmark reports and the tuners take their tests, corrections,
effect sizes and rankings from here. The racing tuner keeps its own F-race, signed-rank and
paired t-test procedures, which reproduce irace's elimination rules.
"""

from __future__ import annotations

from vamos.foundation.statistics.attainment import attainment_surface_2d
from vamos.foundation.statistics.effect_size import a12, a12_magnitude, vargha_delaney_a12
from vamos.foundation.statistics.multiple_testing import Correction, adjust_p_values, benjamini_hochberg, holm
from vamos.foundation.statistics.rank_tests import paired_differences, rank_sum_test, signed_rank_test
from vamos.foundation.statistics.ranking import (
    average_ranks,
    cd_groups,
    friedman,
    holm_against_pivot,
    nemenyi_critical_difference,
    rank_rows,
)

__all__ = [
    "Correction",
    "a12",
    "a12_magnitude",
    "adjust_p_values",
    "attainment_surface_2d",
    "average_ranks",
    "benjamini_hochberg",
    "cd_groups",
    "friedman",
    "holm",
    "holm_against_pivot",
    "nemenyi_critical_difference",
    "paired_differences",
    "rank_rows",
    "rank_sum_test",
    "signed_rank_test",
    "vargha_delaney_a12",
]
