import numpy as np
import pytest

from vamos.ux.analysis.mcdm import (
    knee_point_scores,
    reference_point_scores,
    tchebycheff_scores,
    topsis_scores,
    weighted_sum_scores,
)


def test_weighted_sum_scores_basic():
    # Arrange
    F = np.array([[1.0, 2.0], [0.5, 1.5], [2.0, 0.5]])
    weights = np.array([0.5, 0.5])

    # Act
    result = weighted_sum_scores(F, weights)

    # Assert
    expected = np.array([1.5, 1.0, 1.25])
    assert np.allclose(result.scores, expected)
    assert result.best_index == 1
    assert np.allclose(result.best_point, F[1])


def test_tchebycheff_scores_prefers_reference_proximity():
    # Arrange
    F = np.array([[1.0, 1.0], [0.1, 0.9], [0.8, 0.2]])
    weights = np.array([1.0, 1.0])
    reference = np.array([0.0, 0.0])

    # Act
    result = tchebycheff_scores(F, weights, reference=reference)

    # Assert
    assert result.best_index == 2  # closest to reference under Chebyshev
    assert np.isclose(result.scores[result.best_index], np.min(result.scores))


def test_reference_point_scores_identifies_exact_match():
    # Arrange
    F = np.array([[1.0, 1.0], [0.2, 0.2], [0.5, 0.5]])
    reference = np.array([0.2, 0.2])

    # Act
    result = reference_point_scores(F, reference)

    # Assert
    assert result.best_index == 1
    assert result.scores[1] == 0.0


def test_knee_point_scores_2d():
    # Arrange
    F = np.array([[0.0, 1.0], [0.2, 0.7], [0.4, 0.5], [0.6, 0.4], [1.0, 0.0]])

    # Act
    result = knee_point_scores(F)

    # Assert
    assert result.best_index in {1, 2, 3}
    assert result.scores[result.best_index] == np.min(result.scores)


_CONVEX_FRONT = np.array([[0.0, 1.0], [0.1, 0.5], [0.25, 0.25], [0.5, 0.1], [1.0, 0.0]])


def test_knee_point_uses_signed_distance():
    result = knee_point_scores(_CONVEX_FRONT)
    assert result.best_point.tolist() == [0.25, 0.25]

    # A dominated point far above the chord is neither the knee nor ranked.
    with_dominated = np.vstack([_CONVEX_FRONT, [[0.6, 0.99]]])
    result = knee_point_scores(with_dominated)
    assert result.best_point.tolist() == [0.25, 0.25]
    assert result.scores[-1] == np.inf
    assert result.scores[result.best_index] == np.min(result.scores)

    # On a concave front (ZDT2 shape) every point lies on the far side of the
    # chord: there is no knee, and the point farthest from the ideal is not chosen.
    f1 = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
    concave = np.column_stack([f1, 1.0 - f1**2])
    with pytest.warns(UserWarning, match="no knee"):
        result = knee_point_scores(concave)
    assert result.best_point.tolist() != [0.5, 0.75]
    assert result.scores[result.best_index] == np.min(result.scores)


def test_knee_point_scores_rank_by_signed_distance_to_the_chord():
    result = knee_point_scores(_CONVEX_FRONT)

    distance = np.array([0.0, 0.4, 0.5, 0.4, 0.0]) / np.sqrt(2.0)
    np.testing.assert_allclose(result.scores, -distance, atol=1e-12)


@pytest.mark.parametrize(
    "F",
    [
        # Linear front, interior point first: every signed distance is 0.
        [[0.5, 0.5], [0.0, 1.0], [1.0, 0.0]],
        [[1.0, 0.0], [0.5, 0.5], [0.0, 1.0]],
        # Concave front with its rows shuffled.
        [[0.75, 0.4375], [1.0, 0.0], [0.5, 0.75], [0.0, 1.0], [0.25, 0.9375]],
    ],
)
def test_front_without_knee_falls_back_to_the_smallest_f1_extreme(F):
    with pytest.warns(UserWarning, match="no knee"):
        result = knee_point_scores(np.asarray(F))

    assert result.best_point.tolist() == [0.0, 1.0]
    assert result.scores[result.best_index] == np.min(result.scores)


_SCORES = {
    "weighted_sum": lambda F: weighted_sum_scores(F, np.array([1.0, 0.0])),
    "tchebycheff": lambda F: tchebycheff_scores(F, np.array([0.5, 0.5])),
    "reference_point": lambda F: reference_point_scores(F, np.zeros(2)),
    "knee_point": knee_point_scores,
    "topsis": lambda F: topsis_scores(F, np.array([0.5, 0.5])),
}


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("name", sorted(_SCORES))
def test_scores_reject_a_front_with_values_that_are_not_finite(name: str, bad: float) -> None:
    F = np.array([[1.0, 2.0], [0.0, bad], [2.0, 1.0], [bad, 0.0]])
    with pytest.raises(ValueError, match="2 of its 4 rows have NaN or infinite objectives, the first one row 1"):
        _SCORES[name](F)


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_scores_reject_weights_and_references_that_are_not_finite(bad: float) -> None:
    F = np.array([[1.0, 2.0], [2.0, 1.0]])
    for scores in (weighted_sum_scores, tchebycheff_scores, topsis_scores):
        with pytest.raises(ValueError, match="weights must contain finite numbers"):
            scores(F, np.array([1.0, bad]))
    with pytest.raises(ValueError, match="reference must contain finite numbers"):
        reference_point_scores(F, np.array([0.0, bad]))
    with pytest.raises(ValueError, match="reference must contain finite numbers"):
        tchebycheff_scores(F, np.array([0.5, 0.5]), np.array([0.0, bad]))
