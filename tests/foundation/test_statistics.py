"""The statistics of vamos.foundation.statistics against values worked out by hand or published.

The expected values do not come from the code under test: each is derived in its comment, from a
closed form, an exact enumeration or the cited paper.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from vamos.foundation.statistics import (
    a12,
    a12_magnitude,
    adjust_p_values,
    attainment_surface_2d,
    average_ranks,
    benjamini_hochberg,
    cd_groups,
    friedman,
    holm,
    holm_against_pivot,
    nemenyi_critical_difference,
    paired_differences,
    rank_rows,
    rank_sum_test,
    signed_rank_test,
    vargha_delaney_a12,
)

# Benjamini and Hochberg (1995), Section 4: the fifteen p-values of Neuhaus et al. At level 0.05
# their procedure rejects the four smallest, while Bonferroni and Holm reject three.
_BH_EXAMPLE = [0.0001, 0.0004, 0.0019, 0.0095, 0.0201, 0.0278, 0.0298, 0.0344, 0.0459, 0.3240, 0.4262, 0.5719, 0.6528, 0.7590, 1.0]


def test_holm_multiplies_the_ith_smallest_by_m_minus_i_plus_one_and_keeps_order() -> None:
    # Sorted: 0.005 * 4 = 0.02, 0.01 * 3 = 0.03, 0.03 * 2 = 0.06, 0.04 * 1 = 0.04 raised to 0.06.
    assert holm([0.01, 0.04, 0.03, 0.005]) == pytest.approx([0.03, 0.06, 0.06, 0.02])
    assert holm([0.9, 0.8]) == pytest.approx([1.0, 1.0])
    assert holm([]).shape == (0,)


def test_corrections_leave_nan_out_of_the_hypotheses() -> None:
    # Two valid p-values: 0.02 * 2 = 0.04 and 0.6 * 1 = 0.6.
    adjusted = holm([0.02, math.nan, 0.6])
    assert adjusted[0] == pytest.approx(0.04) and math.isnan(adjusted[1]) and adjusted[2] == pytest.approx(0.6)
    assert np.isnan(benjamini_hochberg([math.nan])).all()


def test_benjamini_hochberg_multiplies_the_ith_smallest_by_m_over_i() -> None:
    # Sorted: 0.005 * 4/1 = 0.02, 0.01 * 4/2 = 0.02, 0.03 * 4/3 = 0.04, 0.04 * 4/4 = 0.04.
    assert benjamini_hochberg([0.01, 0.04, 0.03, 0.005]) == pytest.approx([0.02, 0.04, 0.04, 0.02])


def test_published_example_rejects_four_with_benjamini_hochberg_and_three_with_holm() -> None:
    assert int(np.sum(benjamini_hochberg(_BH_EXAMPLE) <= 0.05)) == 4
    assert int(np.sum(holm(_BH_EXAMPLE) <= 0.05)) == 3


def test_holm_rejects_what_the_step_down_procedure_rejects() -> None:
    rng = np.random.default_rng(3)
    for _ in range(200):
        p = rng.random(int(rng.integers(1, 10))) * 0.2
        rejected = np.zeros(p.size, dtype=bool)
        for step, index in enumerate(np.argsort(p, kind="stable")):  # Holm (1979): stop at the first acceptance.
            if p[index] > 0.05 / (p.size - step):
                break
            rejected[index] = True
        assert np.array_equal(holm(p) <= 0.05, rejected)


def test_adjust_names_its_corrections_and_refuses_others() -> None:
    p = [0.01, 0.04]
    assert adjust_p_values(p, "holm") == pytest.approx(holm(p))
    assert adjust_p_values(p, "bh") == pytest.approx(benjamini_hochberg(p))
    assert adjust_p_values(p, "none") == pytest.approx(p)
    with pytest.raises(ValueError, match="Unknown multiple-comparison correction"):
        adjust_p_values(p, "bonferroni")  # type: ignore[arg-type]


def test_a12_counts_wins_and_half_ties_over_all_pairs() -> None:
    # Against (2, 2, 4): 1 wins none; 2 ties twice; 3 wins twice. (2 + 2 / 2) / 9 = 1 / 3.
    assert vargha_delaney_a12([1.0, 2.0, 3.0], [2.0, 2.0, 4.0]) == pytest.approx(1.0 / 3.0)
    assert vargha_delaney_a12([1.0], []) == 0.5
    assert vargha_delaney_a12([np.inf], [1.0, np.inf]) == pytest.approx(0.75)
    assert a12([0.0, 1.0], [2.0, 3.0], higher_is_better=False) == 1.0
    assert a12([0.0, 1.0], [2.0, 3.0], higher_is_better=True) == 0.0


def test_a12_is_the_mann_whitney_u_of_the_first_sample_over_the_pairs() -> None:
    from scipy import stats

    rng = np.random.default_rng(5)
    for _ in range(50):
        a, b = rng.integers(0, 4, size=7).astype(float), rng.integers(0, 4, size=5).astype(float)
        u = stats.mannwhitneyu(a, b, alternative="two-sided").statistic
        assert vargha_delaney_a12(a, b) == pytest.approx(u / 35.0)


@pytest.mark.parametrize(
    ("value", "label"),
    [
        (0.5, "negligible"),
        (0.55, "negligible"),
        (0.56, "small"),
        (0.63, "small"),
        (0.64, "medium"),
        (0.7, "medium"),
        (0.71, "large"),
        (1.0, "large"),
    ],
)
def test_a12_magnitude_uses_vargha_and_delaneys_thresholds_on_both_sides(value: float, label: str) -> None:
    # Vargha and Delaney (2000): 0.56 small, 0.64 medium, 0.71 large, and the same below 0.5.
    assert a12_magnitude(value) == label
    assert a12_magnitude(1.0 - value) == label


def test_exact_rank_sum_p_values_from_the_enumerated_distribution() -> None:
    # Three runs each without overlap: 2 / C(6, 3) = 0.1.
    assert rank_sum_test([1.0, 2.0, 3.0], [4.0, 5.0, 6.0]) == pytest.approx((0.0, 0.1))
    # (1, 3, 5) against (2, 4, 6): U = 0 + 1 + 2 = 3. Of the C(6, 3) = 20 rankings, 1 + 1 + 2 + 3 = 7
    # give U <= 3, so the two-sided p-value is 2 * 7 / 20.
    assert rank_sum_test([1.0, 3.0, 5.0], [2.0, 4.0, 6.0]) == pytest.approx((3.0, 0.7))


def test_rank_sum_of_samples_that_cannot_differ() -> None:
    assert rank_sum_test([], [1.0, 2.0]) == (0.0, 1.0)
    assert rank_sum_test([np.inf, np.inf], [np.inf]) == (1.0, 1.0)


def test_exact_signed_rank_p_values_from_the_enumerated_distribution() -> None:
    # Five positive differences: only 1 of the 2**5 sign patterns has no negative rank, p = 2 / 32.
    assert signed_rank_test([1.0, 2.0, 3.0, 4.0, 5.0]) == pytest.approx((0.0, 0.0625))
    # Negative ranks 1 and 4 sum to 5; 10 of the 32 subsets of {1..5} sum to at most 5, p = 2 * 10 / 32.
    assert signed_rank_test([-1.0, 2.0, 3.0, -4.0, 5.0]) == pytest.approx((5.0, 0.625))
    assert signed_rank_test([0.0, 0.0]) == (0.0, 1.0)


def test_paired_differences_count_a_shared_infinity_as_a_tie() -> None:
    assert paired_differences([np.inf, 1.0, np.inf], [np.inf, 3.0, 0.0]).tolist() == [0.0, -2.0, np.inf]


def test_ranks_give_rank_one_to_the_best_and_average_ties() -> None:
    scores = np.array([[0.9, 0.8, 0.1], [1.0, 1.0, 0.0]])
    assert rank_rows(scores, higher_is_better=True).tolist() == [[1.0, 2.0, 3.0], [1.5, 1.5, 3.0]]
    assert rank_rows(scores, higher_is_better=False).tolist() == [[3.0, 2.0, 1.0], [2.5, 2.5, 1.0]]
    assert average_ranks(scores, higher_is_better=True) == pytest.approx([1.25, 1.75, 3.0])
    assert rank_rows(np.array([[np.inf, 1.0, 2.0]]), higher_is_better=False).tolist() == [[3.0, 1.0, 2.0]]
    with pytest.raises(ValueError, match="2-dimensional"):
        rank_rows([1.0, 2.0], higher_is_better=True)


def test_friedman_statistic_from_the_rank_sums() -> None:
    # Rank sums 5, 8 and 11 over n = 4 problems and k = 3 algorithms, no ties:
    # 12 / (n k (k + 1)) * (25 + 64 + 121) - 3 n (k + 1) = 52.5 - 48 = 4.5, and with 2 degrees of
    # freedom the chi-square tail is exp(-4.5 / 2).
    scores = np.array([[1.0, 2.0, 3.0], [1.0, 3.0, 2.0], [1.0, 2.0, 3.0], [2.0, 1.0, 3.0]])
    assert friedman(scores) == pytest.approx((4.5, math.exp(-2.25)))
    assert friedman(-scores) == pytest.approx((4.5, math.exp(-2.25)))


def test_friedman_of_problems_that_tie_every_algorithm_finds_no_difference() -> None:
    assert friedman(np.full((3, 4), np.inf)) == (0.0, 1.0)
    assert friedman(np.ones((2, 3))) == (0.0, 1.0)


@pytest.mark.parametrize(
    ("scores", "message"),
    [
        (np.ones((4, 2)), "at least 3 algorithms"),
        (np.ones((1, 3)), "at least 2 problems"),
        (np.array([[1.0, np.nan, 2.0], [1.0, 2.0, 3.0]]), "NaN"),
    ],
)
def test_friedman_refuses_designs_it_cannot_test(scores: np.ndarray, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        friedman(scores)


def test_nemenyi_critical_difference_of_demsars_example() -> None:
    # Demsar (2006), Section 3.2.2: four classifiers on fourteen data sets, CD = 2.569 * sqrt(4 * 5 / (6 * 14)) = 1.25.
    assert nemenyi_critical_difference(4, 14) == pytest.approx(1.25, abs=0.005)
    with pytest.raises(ValueError, match="alpha"):
        nemenyi_critical_difference(3, 10, alpha=1.0)


def test_critical_difference_groups() -> None:
    assert cd_groups([1.0, 1.5, 3.0], 1.0) == [(0, 1)]
    assert cd_groups([1.0, 1.4, 1.8, 3.5], 1.0) == [(0, 2)]
    assert cd_groups([1.0, 2.0, 3.0], 0.5) == []


def test_holm_against_a_pivot_uses_the_normal_tail_of_the_rank_difference() -> None:
    # k = 3 on n = 10: SE = sqrt(3 * 4 / 60); z = (0, 1, 2) / SE, p = erfc(|z| / sqrt(2)), then Holm over the two others.
    se = math.sqrt(12 / 60)
    p1, p2 = math.erfc(1 / se / math.sqrt(2)), math.erfc(2 / se / math.sqrt(2))
    result = holm_against_pivot([1.0, 2.0, 3.0], pivot=0, n=10)
    assert result[0] == pytest.approx((0.0, 1.0, 1.0))
    assert result[1] == pytest.approx((1 / se, p1, max(p1, 2 * p2)))
    assert result[2] == pytest.approx((2 / se, p2, 2 * p2))


def test_attainment_surfaces_of_two_runs_by_hand() -> None:
    first = np.array([[1.0, 3.0], [2.0, 1.0]])
    second = np.array([[1.5, 2.0], [3.0, 0.5]])
    # Best: the union's staircase. Worst: what both runs attain.
    assert attainment_surface_2d([first, second], 1).tolist() == [[1.0, 3.0], [1.5, 2.0], [2.0, 1.0], [3.0, 0.5]]
    assert attainment_surface_2d([first, second], 2).tolist() == [[1.5, 3.0], [2.0, 2.0], [3.0, 1.0]]
    assert attainment_surface_2d([first, np.empty((0, 2))], 2).shape == (0, 2)


def test_attainment_surfaces_match_moocores_empirical_attainment_function() -> None:
    moocore = pytest.importorskip("moocore")
    rng = np.random.default_rng(11)
    for _ in range(20):
        fronts = [rng.random((int(rng.integers(1, 6)), 2)) for _ in range(int(rng.integers(2, 6)))]
        points = np.vstack(fronts)
        sets = np.repeat(np.arange(1, len(fronts) + 1), [len(front) for front in fronts])
        for level in range(1, len(fronts) + 1):
            expected = moocore.eaf(points, sets, percentiles=[100.0 * level / len(fronts)])[:, :2]
            expected = expected[np.lexsort((expected[:, 1], expected[:, 0]))]
            assert attainment_surface_2d(fronts, level) == pytest.approx(expected)
