"""Stable facade for quality indicators; it re-exports the foundation layer's indicators.

``get_indicator`` builds an indicator by name or alias, ``available_indicators`` lists the canonical
names, and the classes can be built directly. Every indicator computes with MooCore, which the
``compute`` extra installs; without it, ``compute`` raises ``ImportError`` and ``has_moocore()`` is
false. The indicators of ``REFERENCE_POINT_INDICATORS`` need a reference point and those of
``REFERENCE_FRONT_INDICATORS`` a reference front, such as ``vamos.problems.reference_front``'s points.

**Development after 1.5.3:** new. ``vamos.ux.api`` keeps exporting ``HVIndicator``,
``HVApproxIndicator``, ``HV_APPROX_METHODS`` and ``IndicatorResult``, the same objects.
"""

from vamos.foundation.quality_indicators.moocore_indicators import (
    HV_APPROX_METHODS,
    REFERENCE_FRONT_INDICATORS,
    REFERENCE_POINT_INDICATORS,
    AvgHausdorffIndicator,
    EpsilonAdditiveIndicator,
    EpsilonMultiplicativeIndicator,
    HVApproxIndicator,
    HVContributionsIndicator,
    HVIndicator,
    IGDIndicator,
    IGDPlusIndicator,
    IndicatorResult,
    QualityIndicator,
    WHVRectIndicator,
    available_indicators,
    canonical_indicator_name,
    get_indicator,
    has_moocore,
)

__all__ = [
    "AvgHausdorffIndicator",
    "EpsilonAdditiveIndicator",
    "EpsilonMultiplicativeIndicator",
    "HVApproxIndicator",
    "HVContributionsIndicator",
    "HVIndicator",
    "HV_APPROX_METHODS",
    "IGDIndicator",
    "IGDPlusIndicator",
    "IndicatorResult",
    "QualityIndicator",
    "REFERENCE_FRONT_INDICATORS",
    "REFERENCE_POINT_INDICATORS",
    "WHVRectIndicator",
    "available_indicators",
    "canonical_indicator_name",
    "get_indicator",
    "has_moocore",
]
