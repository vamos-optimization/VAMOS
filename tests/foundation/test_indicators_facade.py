"""The stable ``vamos.indicators`` facade re-exports the foundation layer's quality indicators.

VAMOS-Studio computes indicators on every run; until this facade, ``HVIndicator`` was exported only by
the experimental ``vamos.ux.api``, which keeps exporting the same objects.
"""

from __future__ import annotations

import importlib.util

import numpy as np
import pytest

import vamos.indicators as indicators
import vamos.ux.api as ux_api
from vamos.foundation.quality_indicators import moocore_indicators

HAS_MOOCORE = importlib.util.find_spec("moocore") is not None


def test_the_facade_exports_the_foundation_objects_themselves() -> None:
    for name in indicators.__all__:
        assert getattr(indicators, name) is getattr(moocore_indicators, name), name


def test_vamos_ux_api_keeps_exporting_the_same_objects() -> None:
    for name in ("HVIndicator", "HVApproxIndicator", "HV_APPROX_METHODS", "IndicatorResult"):
        assert getattr(ux_api, name) is getattr(indicators, name), name


def test_available_indicators_lists_every_canonical_name_once() -> None:
    names = indicators.available_indicators()

    assert names == tuple(sorted(names))
    assert set(names) == set(indicators.REFERENCE_POINT_INDICATORS) | set(indicators.REFERENCE_FRONT_INDICATORS)
    assert not set(indicators.REFERENCE_POINT_INDICATORS) & set(indicators.REFERENCE_FRONT_INDICATORS)
    assert {"hv", "hv_approx", "igd", "igd_plus", "epsilon_additive", "avg_hausdorff"} <= set(names)
    for name in names:
        assert indicators.canonical_indicator_name(name) == name


@pytest.mark.parametrize(
    ("alias", "canonical", "cls"),
    [
        ("Hypervolume", "hv", "HVIndicator"),
        ("igd+", "igd_plus", "IGDPlusIndicator"),
        ("eps", "epsilon_additive", "EpsilonAdditiveIndicator"),
        ("hausdorff", "avg_hausdorff", "AvgHausdorffIndicator"),
        ("hv_approx", "hv_approx", "HVApproxIndicator"),
    ],
)
def test_get_indicator_accepts_aliases(alias: str, canonical: str, cls: str) -> None:
    kwargs = {"reference_point": [1.0, 1.0]} if canonical in indicators.REFERENCE_POINT_INDICATORS else {"reference_front": [[0.0, 1.0]]}
    indicator = indicators.get_indicator(alias, **kwargs)

    assert indicators.canonical_indicator_name(alias) == canonical
    assert type(indicator) is getattr(indicators, cls)
    assert indicator.name == canonical


def test_an_unknown_indicator_name_raises_value_error() -> None:
    with pytest.raises(ValueError, match="Unknown indicator"):
        indicators.get_indicator("not-an-indicator")
    with pytest.raises(ValueError, match="Unknown indicator"):
        indicators.canonical_indicator_name("not-an-indicator")


def test_has_moocore_tells_whether_moocore_is_installed() -> None:
    assert indicators.has_moocore() is HAS_MOOCORE


@pytest.mark.skipif(not HAS_MOOCORE, reason="the indicators compute with MooCore (the compute extra)")
def test_every_available_indicator_computes_on_a_small_front() -> None:
    front = np.array([[1.0, 4.0], [2.0, 2.0], [4.0, 1.0]])
    reference_front = np.array([[1.0, 3.0], [2.0, 1.5], [3.0, 1.0]])
    reference_point = np.array([5.0, 5.0])
    for name in indicators.available_indicators():
        if name in indicators.REFERENCE_POINT_INDICATORS:
            kwargs: dict[str, object] = {"reference_point": reference_point}
            if name == "whv_rect":
                kwargs["rectangles"] = np.array([[0.0, 0.0, 5.0, 5.0, 1.0]])
        else:
            kwargs = {"reference_front": reference_front}
        result = indicators.get_indicator(name, **kwargs).compute(front)
        assert isinstance(result, indicators.IndicatorResult), name
        assert np.all(np.isfinite(np.atleast_1d(result.value))), name


@pytest.mark.skipif(not HAS_MOOCORE, reason="the indicators compute with MooCore (the compute extra)")
def test_known_values() -> None:
    square = np.array([[0.5, 0.5]])

    assert indicators.HVIndicator(reference_point=[1.0, 1.0]).compute(square).value == pytest.approx(0.25)
    contributions = indicators.HVContributionsIndicator(reference_point=[1.0, 1.0]).compute(np.array([[0.5, 0.5], [0.6, 0.6]]))
    # A dominated point contributes 0 and does not change the contributions of the others.
    assert np.allclose(contributions.value, [0.25, 0.0])
    front = np.array([[0.0, 1.0], [1.0, 0.0]])
    assert indicators.IGDIndicator(reference_front=front).compute(front).value == pytest.approx(0.0)
    assert indicators.IGDPlusIndicator(reference_front=front).compute(front + 0.1).value == pytest.approx(0.1 * np.sqrt(2.0))
    assert indicators.EpsilonAdditiveIndicator(reference_front=front).compute(front + 0.25).value == pytest.approx(0.25)
    assert indicators.EpsilonMultiplicativeIndicator(reference_front=front + 1.0).compute(2.0 * (front + 1.0)).value == pytest.approx(2.0)


@pytest.mark.skipif(not HAS_MOOCORE, reason="the indicators compute with MooCore (the compute extra)")
def test_an_hv_indicator_without_a_reference_point_raises() -> None:
    with pytest.raises(ValueError, match="reference_point"):
        indicators.HVIndicator().compute(np.array([[0.5, 0.5]]))
