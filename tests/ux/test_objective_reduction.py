import numpy as np
import pytest

from vamos.ux.analysis.core_objective_reduction import reduce_objectives


def test_correlation_reduction_removes_duplicates():
    # obj2 is a duplicate of obj1; obj3 is unique
    x = np.linspace(0, 1, 20)
    F = np.stack([x, x + 0.0, 1 - x], axis=1)
    F_red, selected = reduce_objectives(F, target_dim=2, method="correlation")
    assert F_red.shape[1] == 2
    # Expect to keep objective 0 and 2 (or 1 and 2), not both 0 and 1
    assert 2 in selected
    assert len(set(selected.tolist())) == 2


def test_angle_reduction_prefers_diverse_directions():
    # Three orthogonal-ish directions
    a = np.linspace(0, 1, 30)
    b = np.linspace(0, 2, 30)
    c = np.sin(np.linspace(0, np.pi, 30))
    F = np.stack([a, b, c], axis=1)
    F_red, selected = reduce_objectives(F, target_dim=2, method="angle")
    assert F_red.shape[1] == 2
    # Should not pick two identical objectives
    assert len(set(selected.tolist())) == 2


def test_mandatory_keep_is_respected():
    F = np.random.default_rng(0).random((10, 4))
    mandatory = [1, 3]
    _F_red, selected = reduce_objectives(
        F,
        method="correlation",
        target_dim=2,
        keep_mandatory=tuple(mandatory),
    )
    assert all(idx in selected for idx in mandatory)


def _two_correlated_pairs() -> np.ndarray:
    z = np.random.default_rng(0).random((200, 3))
    return np.column_stack([z[:, 0], z[:, 0], z[:, 1], z[:, 1] + 1e-3 * z[:, 2]])


@pytest.mark.parametrize("method", ["correlation", "hybrid"])
@pytest.mark.parametrize(
    ("mandatory", "kept"),
    [((), [0, 2]), ((0,), [0, 2]), ((0, 1), [0, 1, 2]), ((0, 1, 3), [0, 1, 3]), ((0, 1, 2, 3), [0, 1, 2, 3])],
)
def test_correlated_mandatory_objectives_do_not_stop_the_reduction(method: str, mandatory: tuple[int, ...], kept: list[int]) -> None:
    # Objectives 0 and 1 are equal, and 2 and 3 have a correlation of 0.9999994.
    _F, selected = reduce_objectives(_two_correlated_pairs(), method=method, keep_mandatory=mandatory)
    assert selected.tolist() == kept


def test_hybrid_respects_thresholds_and_keeps_diversity():
    x = np.linspace(0, 1, 25)
    F = np.stack([x, x + 1e-6, 1 - x, np.cos(x)], axis=1)
    # With target_dim=2 should keep one of first pair and something diverse
    _F_red, selected = reduce_objectives(F, target_dim=2, method="hybrid")
    assert len(set(selected.tolist())) == 2
    assert 2 in selected or 3 in selected


def test_target_dim_reduction_is_scale_invariant():
    # No pair reaches the correlation threshold, so target_dim alone decides which objectives stay.
    x = np.linspace(0, 1, 50)
    in_kg = np.stack([x, x**3, 4 * (x - 0.5) ** 2], axis=1)
    in_g = in_kg * np.array([1.0, 1000.0, 1.0])

    _F, kept_kg = reduce_objectives(in_kg, target_dim=2, method="correlation")
    _F, kept_g = reduce_objectives(in_g, target_dim=2, method="correlation")

    assert kept_kg.tolist() == kept_g.tolist()
