"""The stable ``vamos.statistics`` facade re-exports the functions that VAMOS compares algorithms with."""

from __future__ import annotations

import math

import numpy as np
import pytest

import vamos.statistics as statistics
from vamos.foundation import statistics as implementation


def test_the_facade_exports_the_foundation_functions_themselves() -> None:
    assert sorted(statistics.__all__) == statistics.__all__
    for name in statistics.__all__:
        assert getattr(statistics, name) is getattr(implementation, name), name
        assert getattr(statistics, name).__name__ == name


def test_the_signed_rank_test_takes_the_samples_or_their_differences() -> None:
    a, b = [3.0, 5.0, 9.0, 1.0, 4.0], [2.0, 7.0, 6.0, 1.0, 9.0]

    assert statistics.signed_rank_test(a, b) == statistics.signed_rank_test(np.subtract(a, b))
    # A pair without a solution in either sample is a tie: inf - inf would make the p-value NaN.
    assert statistics.signed_rank_test([*a, math.inf], [*b, math.inf]) == statistics.signed_rank_test([*np.subtract(a, b), 0.0])
    with pytest.raises(ValueError, match="same number of values; got 5 and 4"):
        statistics.signed_rank_test(a, b[:4])


@pytest.mark.parametrize(("algorithms", "problems"), [(1, 14), (3, 0)])
def test_the_critical_difference_refuses_a_comparison_without_a_pair_or_a_problem(algorithms: int, problems: int) -> None:
    with pytest.raises(ValueError, match=f"got {algorithms} and {problems}"):
        statistics.nemenyi_critical_difference(algorithms, problems)


@pytest.mark.parametrize("value", [-0.1, 1.1, math.nan])
def test_the_label_of_a12_refuses_a_value_that_is_not_a_probability(value: float) -> None:
    with pytest.raises(ValueError, match="between 0 and 1"):
        statistics.a12_magnitude(value)


def test_attainment_surfaces_refuse_a_level_without_runs_and_fronts_of_other_dimensions() -> None:
    front = [[1.0, 2.0], [2.0, 1.0]]

    # A run without points attains nothing: no point is attained by the two runs.
    assert statistics.attainment_surface_2d([front, []], 1).tolist() == front
    assert statistics.attainment_surface_2d([front, []], 2).shape == (0, 2)
    for fronts, level in (([front], 0), ([front], 2), ([], 1)):
        with pytest.raises(ValueError, match="level must lie between 1 and the number of runs"):
            statistics.attainment_surface_2d(fronts, level)
    with pytest.raises(ValueError, match="two columns"):
        statistics.attainment_surface_2d([[[1.0, 2.0, 3.0]]], 1)
