"""Quality indicators of fronts with one objective.

MooCore is written for two or more objectives. With one, the result depends on its version: the exact
hypervolume can be NaN (0.2.0), the epsilon indicators can be wrong and ``hv_approx`` may not return (0.2.0
to 0.3.1), and ``hv_contributions`` raises ``ValueError`` (0.3.2). VAMOS computes them itself, so the values
are the same with every version and without MooCore.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

import vamos
from vamos.engine.algorithm.components import subset_selection
from vamos.engine.algorithm.components.subset_selection import select_top_k_hv_greedy
from vamos.foundation.quality_indicators import hypervolume as hv
from vamos.foundation.quality_indicators import moocore_indicators as mi

needs_moocore = pytest.mark.skipif(not mi.has_moocore(), reason="MooCore not installed")
REFERENCE = np.array([10.0])


def _values(n: int) -> np.ndarray:
    return np.random.default_rng(0).random((n, 1)) + 1.0


class _RefusesOneObjective:
    """Stands for a MooCore version that cannot measure one objective, whatever the function."""

    def __getattr__(self, name: str) -> Any:
        def call(points: Any, *args: Any, **kwargs: Any) -> Any:
            raise AssertionError(f"moocore.{name} was called with {np.asarray(points).shape[1]} objective(s)")

        return call


class _Sphere(vamos.Problem):
    """The squared distance to (1, ..., 1), whose minimum is 0."""

    def __init__(self) -> None:
        self.n_var = 4
        self.n_obj = 1
        self.xl = -5.0 * np.ones(4)
        self.xu = 5.0 * np.ones(4)

    def objectives(self, X: np.ndarray) -> np.ndarray:
        return np.sum((X - 1.0) ** 2, axis=1)


@pytest.mark.parametrize("n", [1, 2, 40, 200])
def test_hypervolume_of_one_objective_is_the_distance_from_the_best_value(n: int) -> None:
    points = _values(n)
    assert hv.hypervolume(points, REFERENCE) == pytest.approx(10.0 - points.min(), abs=1e-12)


def test_only_the_best_value_contributes_to_the_hypervolume_of_one_objective() -> None:
    points = np.array([[3.0], [1.0], [2.0], [12.0]])  # 12 is outside the reference box
    assert hv.hypervolume_contributions(points, REFERENCE) == pytest.approx([0.0, 9.0, 0.0, 0.0])
    repeated = np.array([[3.0], [1.0], [1.0]])
    assert hv.hypervolume_contributions(repeated, REFERENCE) == pytest.approx([0.0, 0.0, 0.0])


def test_the_hypervolume_of_one_objective_does_not_reach_moocore(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(hv, "_OPTIONAL_LOADED", True)
    monkeypatch.setattr(hv, "_MOOCORE", _RefusesOneObjective())
    monkeypatch.setattr(subset_selection, "_moocore", _RefusesOneObjective())
    points = np.array([[3.0], [1.0], [2.0]])

    assert hv.hypervolume(points, REFERENCE) == pytest.approx(9.0)
    assert hv.hypervolume_contributions(points, REFERENCE) == pytest.approx([0.0, 9.0, 0.0])
    assert subset_selection._hv_contributions(points, REFERENCE) == pytest.approx([0.0, 9.0, 0.0])


def test_hypervolume_subset_selection_keeps_the_best_value_of_one_objective() -> None:
    points = np.array([[3.0], [1.0], [2.0]])
    assert select_top_k_hv_greedy(points, 1).tolist() == [1]


@needs_moocore
@pytest.mark.parametrize("n", [1, 40])
@pytest.mark.parametrize("maximise", [False, True, [True]])
def test_indicators_of_one_objective_match_their_definitions(n: int, maximise: bool | list[bool]) -> None:
    front = _values(n)
    reference_front = np.array([[0.5], [0.25], [2.5]])
    if maximise:
        best, best_reference, reference_point = front.max(), reference_front.max(), np.array([0.0])
        additive, multiplicative = best_reference - best, best_reference / best
    else:
        best, best_reference, reference_point = front.min(), reference_front.min(), REFERENCE
        additive, multiplicative = best - best_reference, best / best_reference
    contributions = np.where(front[:, 0] == best, abs(reference_point[0] - best), 0.0)

    def value(name: str, **options: Any) -> Any:
        source = {"reference_point": reference_point} if name in mi.REFERENCE_POINT_INDICATORS else {"reference_front": reference_front}
        return mi.get_indicator(name, **source).compute(front, maximise=maximise, **options).value

    assert value("hv") == pytest.approx(abs(reference_point[0] - best))
    assert value("hv_contributions") == pytest.approx(contributions)
    assert value("epsilon_additive") == pytest.approx(additive)
    assert value("epsilon_multiplicative") == pytest.approx(multiplicative)
    assert value("hv_approx") == pytest.approx(abs(reference_point[0] - best))
    assert value("igd") == pytest.approx(np.abs(front - reference_front.T).min(axis=0).mean())


@needs_moocore
def test_indicators_of_one_objective_do_not_reach_moocore(monkeypatch: pytest.MonkeyPatch) -> None:
    signature_source = mi._moocore

    class Refuses(_RefusesOneObjective):
        # hv_approx reads its default method from MooCore's signature.
        hv_approx = signature_source.hv_approx

    monkeypatch.setattr(mi, "_moocore", Refuses())
    front, reference_front = np.array([[3.0], [1.0]]), np.array([[0.5]])

    assert mi.HVIndicator(REFERENCE).compute(front).value == pytest.approx(9.0)
    assert mi.HVContributionsIndicator(REFERENCE).compute(front).value == pytest.approx([0.0, 9.0])
    assert mi.EpsilonAdditiveIndicator(reference_front).compute(front).value == pytest.approx(0.5)
    assert mi.EpsilonMultiplicativeIndicator(reference_front).compute(front).value == pytest.approx(2.0)


@needs_moocore
def test_multiplicative_epsilon_of_one_objective_requires_positive_values() -> None:
    with pytest.raises(ValueError):
        mi.EpsilonMultiplicativeIndicator(np.array([[1.0]])).compute(np.array([[0.0], [2.0]]))
    with pytest.raises(ValueError):
        mi.EpsilonMultiplicativeIndicator(np.array([[-1.0]])).compute(np.array([[2.0]]))


@pytest.mark.parametrize(("target", "reached"), [(9.0, True), (1e9, False)])
def test_a_hypervolume_target_stops_a_run_with_one_objective(target: float, reached: bool) -> None:
    termination = ("hv", {"target_value": target, "reference_point": [10.0], "max_evaluations": 2000})
    result = vamos.optimize(_Sphere(), algorithm="nsgaii", pop_size=20, seed=1, termination=termination)

    assert result.data["hv_reached"] is reached
    assert (result.data["evaluations"] < 2000) if reached else (result.data["evaluations"] == 2000)
    if reached:
        assert 10.0 - float(np.min(result.F)) >= target
