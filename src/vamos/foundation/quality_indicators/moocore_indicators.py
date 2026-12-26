"""MooCore-backed quality indicators with one input contract.

Every indicator requires finite fronts, reference fronts and reference points
(``ValueError`` otherwise) whose objective counts agree. The hypervolume family
(``hv``, ``hv_contributions``, ``hv_approx``, ``whv_rect``) requires an explicit
reference point and ignores points outside the reference box, like
:func:`vamos.foundation.quality_indicators.hypervolume.hypervolume`.

Definitions follow MooCore:

- ``igd`` is the mean distance from each reference point to the front (p = 1,
  as Coello and Cortés and pymoo define it). jMetal's default IGD,
  ``sqrt(sum d^2) / n``, is a different quantity.
- ``epsilon_mult`` requires strictly positive values in the front and in the
  reference front.

With one objective, where MooCore's results depend on its version, the
hypervolume and epsilon indicators come from
:mod:`vamos.foundation.quality_indicators.one_objective`, and ``hv_approx`` is
exact.
"""

from __future__ import annotations

import inspect
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np
from numpy.typing import ArrayLike, NDArray

from . import one_objective

try:  # pragma: no cover - optional dependency
    import moocore as _moocore
except Exception:  # pragma: no cover - optional dependency
    _moocore = None

FloatArray = NDArray[np.float64]


def has_moocore() -> bool:
    """Whether MooCore, which computes every indicator, is installed (the ``compute`` extra installs it)."""
    return _moocore is not None


@dataclass
class IndicatorResult:
    """What ``compute`` returns: the indicator's ``value`` and the settings it used in ``details``.

    ``value`` is a float, or one contribution per point of the front for ``hv_contributions``.
    ``details`` holds the reference point or reference front used and, for ``hv_approx`` and
    ``avg_hausdorff``, their settings.
    """

    value: float | FloatArray
    details: dict[str, Any] = field(default_factory=dict)


class QualityIndicator(Protocol):
    """An indicator: its canonical ``name`` and ``compute``.

    ``compute(front, reference_front=None, maximise=None, **kwargs)`` measures ``front``, an
    ``(n_points, n_obj)`` array of finite objective values, every objective minimized unless
    ``maximise`` says otherwise (a boolean, or one per objective), and returns an
    :class:`IndicatorResult`. For the indicators of :data:`REFERENCE_FRONT_INDICATORS`, a
    ``reference_front`` given to ``compute`` replaces the one they were built with.
    """

    name: str

    def compute(
        self,
        front: ArrayLike,
        reference_front: ArrayLike | None = None,
        maximise: bool | Sequence[bool] | None = None,
        **kwargs: Any,
    ) -> IndicatorResult: ...


def _require_moocore() -> Any:
    if _moocore is None:
        raise ImportError("MooCore is required for this indicator but is not installed.")
    return _moocore


def _normalize_maximise(maximise: bool | Sequence[bool] | None) -> bool | Sequence[bool]:
    return False if maximise is None else maximise


def _finite_matrix(values: ArrayLike, *, label: str) -> FloatArray:
    data = np.ascontiguousarray(values, dtype=float)
    if data.ndim != 2:
        raise ValueError(f"{label} must be a 2D array of shape (n_points, n_objectives).")
    if not np.isfinite(data).all():
        raise ValueError(f"{label} must contain finite numbers only (no NaN or inf).")
    return data


def _front(front: ArrayLike) -> FloatArray:
    return _finite_matrix(front, label="front")


def _reference_front(reference_front: ArrayLike | None, n_obj: int) -> FloatArray:
    if reference_front is None:
        raise ValueError("reference_front is required.")
    data = _finite_matrix(reference_front, label="reference_front")
    if data.shape[0] == 0:
        raise ValueError("reference_front must contain at least one point.")
    if data.shape[1] != n_obj:
        raise ValueError(f"reference_front has {data.shape[1]} objectives; the front has {n_obj}.")
    return data


def _has_one_objective(front: FloatArray) -> bool:
    """Whether VAMOS measures the front itself; an empty front keeps MooCore's answer."""
    return bool(front.shape[1] == 1 and front.shape[0] > 0)


def _reference_point(reference_point: ArrayLike | None, n_obj: int, *, name: str) -> FloatArray:
    if reference_point is None:
        raise ValueError(f"{name} requires an explicit reference_point; VAMOS does not derive one from the front.")
    ref = np.asarray(reference_point, dtype=float)
    if ref.ndim != 1 or ref.shape[0] != n_obj:
        raise ValueError(f"reference_point must be a 1D array with one value per objective ({n_obj}).")
    if not np.isfinite(ref).all():
        raise ValueError("reference_point must contain finite numbers only (no NaN or inf).")
    return ref


@dataclass
class HVIndicator(QualityIndicator):
    """Exact hypervolume (``hv``): the volume that the front dominates up to ``reference_point``.

    ``reference_point`` is required, one value per objective. Dominated points and points outside the
    reference box add nothing. Larger values are better.
    """

    reference_point: ArrayLike | None = None
    name: str = "hv"

    def compute(
        self,
        front: ArrayLike,
        reference_front: ArrayLike | None = None,
        maximise: bool | Sequence[bool] | None = None,
        **_: Any,
    ) -> IndicatorResult:
        moocore = _require_moocore()
        F = _front(front)
        ref = _reference_point(self.reference_point, F.shape[1], name=self.name)
        flags = _normalize_maximise(maximise)
        val = one_objective.hv(F, ref, flags) if _has_one_objective(F) else float(moocore.hypervolume(F, ref=ref, maximise=flags))
        return IndicatorResult(value=val, details={"reference_point": ref})


@dataclass
class HVContributionsIndicator(QualityIndicator):
    """Each point's exclusive hypervolume contribution (``hv_contributions``), up to the required ``reference_point``.

    The value is one contribution per point; a dominated or repeated point and a point outside the
    reference box contribute 0.
    """

    reference_point: ArrayLike | None = None
    name: str = "hv_contributions"

    def compute(
        self,
        front: ArrayLike,
        reference_front: ArrayLike | None = None,
        maximise: bool | Sequence[bool] | None = None,
        **_: Any,
    ) -> IndicatorResult:
        moocore = _require_moocore()
        F = _front(front)
        ref = _reference_point(self.reference_point, F.shape[1], name=self.name)
        flags = _normalize_maximise(maximise)
        if _has_one_objective(F):
            contrib = one_objective.hv_contributions(F, ref, flags)
        else:
            contrib = np.asarray(moocore.hv_contributions(F, ref=ref, maximise=flags), dtype=float)
        return IndicatorResult(value=contrib, details={"reference_point": ref})


@dataclass
class _ReferenceFrontIndicator(QualityIndicator):
    """An indicator measured against a reference front with one MooCore function."""

    reference_front: ArrayLike
    name: str = ""

    def _value(self, moocore: Any, front: FloatArray, ref: FloatArray, maximise: bool | Sequence[bool], **kwargs: Any) -> float:
        raise NotImplementedError

    def compute(
        self,
        front: ArrayLike,
        reference_front: ArrayLike | None = None,
        maximise: bool | Sequence[bool] | None = None,
        **kwargs: Any,
    ) -> IndicatorResult:
        moocore = _require_moocore()
        F = _front(front)
        ref = _reference_front(reference_front if reference_front is not None else self.reference_front, F.shape[1])
        val = self._value(moocore, F, ref, _normalize_maximise(maximise), **kwargs)
        return IndicatorResult(value=val, details={"reference_front": ref})


@dataclass
class IGDIndicator(_ReferenceFrontIndicator):
    """Mean distance from each reference point to the front (p = 1)."""

    name: str = "igd"

    def _value(self, moocore: Any, front: FloatArray, ref: FloatArray, maximise: bool | Sequence[bool], **kwargs: Any) -> float:
        return float(moocore.igd(front, ref=ref, maximise=maximise))


@dataclass
class IGDPlusIndicator(_ReferenceFrontIndicator):
    """IGD+ (``igd_plus``): as IGD, but a distance counts only the objectives in which the front is worse. Smaller is better."""

    name: str = "igd_plus"

    def _value(self, moocore: Any, front: FloatArray, ref: FloatArray, maximise: bool | Sequence[bool], **kwargs: Any) -> float:
        return float(moocore.igd_plus(front, ref=ref, maximise=maximise))


@dataclass
class EpsilonAdditiveIndicator(_ReferenceFrontIndicator):
    """Additive epsilon (``epsilon_additive``): the least amount to subtract from the front for it to weakly dominate the reference."""

    name: str = "epsilon_additive"

    def _value(self, moocore: Any, front: FloatArray, ref: FloatArray, maximise: bool | Sequence[bool], **kwargs: Any) -> float:
        if _has_one_objective(front):
            return one_objective.epsilon_additive(front, ref, maximise)
        return float(moocore.epsilon_additive(front, ref=ref, maximise=maximise))


@dataclass
class EpsilonMultiplicativeIndicator(_ReferenceFrontIndicator):
    """Multiplicative epsilon; the front and the reference front must be strictly positive."""

    name: str = "epsilon_multiplicative"

    def _value(self, moocore: Any, front: FloatArray, ref: FloatArray, maximise: bool | Sequence[bool], **kwargs: Any) -> float:
        if _has_one_objective(front):
            return one_objective.epsilon_multiplicative(front, ref, maximise)
        return float(moocore.epsilon_mult(front, ref=ref, maximise=maximise))


@dataclass
class AvgHausdorffIndicator(_ReferenceFrontIndicator):
    """Averaged Hausdorff distance, Δp (``avg_hausdorff``), with ``compute(..., p=1.0)``; ``details`` records ``p``."""

    name: str = "avg_hausdorff"

    def _value(self, moocore: Any, front: FloatArray, ref: FloatArray, maximise: bool | Sequence[bool], **kwargs: Any) -> float:
        p = kwargs.get("p", 1.0)
        return float(moocore.avg_hausdorff_dist(front, ref, maximise=maximise, p=p))

    def compute(
        self,
        front: ArrayLike,
        reference_front: ArrayLike | None = None,
        maximise: bool | Sequence[bool] | None = None,
        **kwargs: Any,
    ) -> IndicatorResult:
        result = super().compute(front, reference_front, maximise, **kwargs)
        result.details["p"] = kwargs.get("p", 1.0)
        return result


# MooCore's methods of hv_approx: "Rphi-FWE+" (since MooCore 0.3.0) and "DZ2019-HW" are deterministic, and
# "DZ2019-MC" samples at random from its seed.
HV_APPROX_METHODS = ("Rphi-FWE+", "DZ2019-HW", "DZ2019-MC")
"""The methods of ``HVApproxIndicator.compute(..., method=...)``, MooCore's methods of ``hv_approx``."""


@dataclass
class HVApproxIndicator(QualityIndicator):
    """Approximate hypervolume: MooCore's ``hv_approx``.

    The cost of the exact hypervolume (``hv``) grows exponentially with the number of objectives: from
    about six objectives, a front of a few hundred to a few thousand points can take from seconds to
    minutes. ``hv_approx`` estimates it as an integral over ``samples`` directions (10 000 by default;
    Deng and Zhang, 2019), with the same reference point and the same handling of dominated points and of
    points outside the reference box.

    VAMOS 1.5.0: ``compute`` also takes ``seed`` (an integer, a NumPy ``Generator`` or
    ``None``), which only ``method="DZ2019-MC"`` uses, and ``method`` (one of ``HV_APPROX_METHODS``;
    ``None``, the default, is MooCore's default: ``"Rphi-FWE+"`` since MooCore 0.3.0, ``"DZ2019-HW"``
    before). The result's details record ``samples``, ``seed`` and the ``method`` used.
    """

    reference_point: ArrayLike | None = None
    name: str = "hv_approx"

    def compute(
        self,
        front: ArrayLike,
        reference_front: ArrayLike | None = None,
        maximise: bool | Sequence[bool] | None = None,
        **kwargs: Any,
    ) -> IndicatorResult:
        moocore = _require_moocore()
        F = _front(front)
        ref = _reference_point(self.reference_point, F.shape[1], name=self.name)
        samples = int(kwargs.get("samples", 10000))
        seed = kwargs.get("seed")
        method = kwargs.get("method")
        if method is None:
            method = str(inspect.signature(moocore.hv_approx).parameters["method"].default)
        elif method not in HV_APPROX_METHODS:
            raise ValueError(f"hv_approx method must be one of {', '.join(map(repr, HV_APPROX_METHODS))}; got {method!r}.")
        flags = _normalize_maximise(maximise)
        if _has_one_objective(F):
            val = one_objective.hv(F, ref, flags)
        else:
            val = float(moocore.hv_approx(F, ref=ref, maximise=flags, nsamples=samples, seed=seed, method=method))
        return IndicatorResult(value=val, details={"reference_point": ref, "samples": samples, "seed": seed, "method": method})


@dataclass
class WHVRectIndicator(QualityIndicator):
    """Hypervolume weighted by rectangles (``whv_rect``), MooCore's ``whv_rect``.

    It needs ``reference_point`` and ``rectangles``, given here or to ``compute(..., rectangles=...)``.
    """

    reference_point: ArrayLike | None = None
    rectangles: ArrayLike | None = None
    name: str = "whv_rect"

    def compute(
        self,
        front: ArrayLike,
        reference_front: ArrayLike | None = None,
        maximise: bool | Sequence[bool] | None = None,
        **kwargs: Any,
    ) -> IndicatorResult:
        moocore = _require_moocore()
        F = _front(front)
        ref = _reference_point(self.reference_point, F.shape[1], name=self.name)
        rects_source = self.rectangles if self.rectangles is not None else kwargs.get("rectangles")
        if rects_source is None:
            raise ValueError("whv_rect requires rectangles to be provided.")
        rects = np.asarray(rects_source, dtype=float)
        if rects.size == 0:
            raise ValueError("whv_rect requires rectangles to be provided.")
        val = float(moocore.whv_rect(F, rects, ref=ref, maximise=_normalize_maximise(maximise)))
        return IndicatorResult(value=val, details={"reference_point": ref})


# Every accepted spelling of an indicator name, lower-cased, and its canonical name.
_INDICATOR_ALIASES = {
    "hv": "hv",
    "hypervolume": "hv",
    "hv_contrib": "hv_contributions",
    "hv_contributions": "hv_contributions",
    "igd": "igd",
    "igd+": "igd_plus",
    "igd_plus": "igd_plus",
    "eps": "epsilon_additive",
    "epsilon": "epsilon_additive",
    "epsilon_add": "epsilon_additive",
    "epsilon_additive": "epsilon_additive",
    "epsilon_mult": "epsilon_multiplicative",
    "eps_mult": "epsilon_multiplicative",
    "epsilon_multiplicative": "epsilon_multiplicative",
    "avg_hausdorff": "avg_hausdorff",
    "hausdorff": "avg_hausdorff",
    "hv_approx": "hv_approx",
    "whv_rect": "whv_rect",
    "weighted_hv": "whv_rect",
}

REFERENCE_POINT_INDICATORS = ("hv", "hv_contributions", "hv_approx", "whv_rect")
"""The canonical names of the indicators that need ``reference_point``: the hypervolume family."""
REFERENCE_FRONT_INDICATORS = ("igd", "igd_plus", "epsilon_additive", "epsilon_multiplicative", "avg_hausdorff")
"""The canonical names of the indicators that need ``reference_front``."""

_INDICATOR_CLASSES: dict[str, type[QualityIndicator]] = {
    "hv": HVIndicator,
    "hv_contributions": HVContributionsIndicator,
    "igd": IGDIndicator,
    "igd_plus": IGDPlusIndicator,
    "epsilon_additive": EpsilonAdditiveIndicator,
    "epsilon_multiplicative": EpsilonMultiplicativeIndicator,
    "avg_hausdorff": AvgHausdorffIndicator,
    "hv_approx": HVApproxIndicator,
    "whv_rect": WHVRectIndicator,
}


def canonical_indicator_name(name: str) -> str:
    """The canonical name of ``name`` or any accepted alias, case-insensitive."""
    try:
        return _INDICATOR_ALIASES[name.strip().lower()]
    except KeyError:
        raise ValueError(f"Unknown indicator '{name}'.") from None


def get_indicator(name: str, **kwargs: Any) -> QualityIndicator:
    """A new indicator of the class that ``name``, a canonical name or an alias in any case, names.

    ``kwargs`` go to the class: ``reference_point`` for :data:`REFERENCE_POINT_INDICATORS` (and
    ``rectangles`` for ``whv_rect``), ``reference_front`` for :data:`REFERENCE_FRONT_INDICATORS`, which
    require it. An unknown name raises ``ValueError``.
    """
    return _INDICATOR_CLASSES[canonical_indicator_name(name)](**kwargs)


def available_indicators() -> tuple[str, ...]:
    """The canonical names of the indicators that :func:`get_indicator` builds, in alphabetical order.

    ``get_indicator`` also accepts aliases, such as ``hypervolume``, ``igd+`` or ``eps``;
    :func:`canonical_indicator_name` gives the canonical name of any of them.
    VAMOS 1.6.0: new.
    """
    return tuple(sorted(_INDICATOR_CLASSES))


__all__ = [
    "IndicatorResult",
    "QualityIndicator",
    "REFERENCE_FRONT_INDICATORS",
    "REFERENCE_POINT_INDICATORS",
    "available_indicators",
    "canonical_indicator_name",
    "has_moocore",
    "get_indicator",
    "HVIndicator",
    "HVContributionsIndicator",
    "IGDIndicator",
    "IGDPlusIndicator",
    "EpsilonAdditiveIndicator",
    "EpsilonMultiplicativeIndicator",
    "AvgHausdorffIndicator",
    "HVApproxIndicator",
    "HV_APPROX_METHODS",
    "WHVRectIndicator",
]
