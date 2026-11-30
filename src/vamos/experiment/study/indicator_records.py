"""Closed checks of the stored indicator policy and indicator values of a study (development after 1.5.3).

The plan's ``indicators`` object and each succeeded attempt's ``indicators`` object (also in its
success event) have one form, which these checks enforce when a study is read; a mismatch raises
``ValueError``, which the reader turns into its typed error.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any, cast

from vamos.experiment.artifacts.models import deep_freeze

#: The indicators a study computes: one number per run, measured against the problem's reference front.
STUDY_INDICATORS = ("hv", "igd", "igd_plus", "epsilon_additive", "epsilon_multiplicative", "avg_hausdorff")
REFERENCE_FRONT_SOURCES = ("vamos", "jmetal")
#: The policy every indicator follows; the plan records it, so that a later policy can be told apart.
POLICY = {
    "front": "non_dominated_feasible",
    "hv_reference_point": "reference_front_nadir_plus_10_percent_of_range",
    "normalization": "none",
}
_POLICY_FIELDS = {"names", "reference_front_source", "problems", *POLICY}
_PROBLEM_FIELDS = {"problem", "problem_id", "n_obj", "reference_front", "hv_reference_point", "unavailable_reason"}
_FRONT_FIELDS = {"source", "file", "sha256", "points"}
_MAX_REASON = 64


def check_indicator_policy(value: object) -> Mapping[str, Any]:
    """Check a plan's indicator policy and return it frozen."""
    policy = _object(value, _POLICY_FIELDS, "indicators")
    names = policy["names"]
    if not isinstance(names, (list, tuple)) or not names or len(set(names)) != len(names) or not set(names) <= set(STUDY_INDICATORS):
        raise ValueError(f"indicators.names: distinct names from {list(STUDY_INDICATORS)}")
    if policy["reference_front_source"] not in REFERENCE_FRONT_SOURCES:
        raise ValueError(f"indicators.reference_front_source: one of {list(REFERENCE_FRONT_SOURCES)}")
    for key, expected in POLICY.items():
        if policy[key] != expected:
            raise ValueError(f"indicators.{key}: {expected!r}, the policy this VAMOS computes")
    problems = policy["problems"]
    if not isinstance(problems, Mapping):
        raise ValueError("indicators.problems: an object of problem labels")
    for label, raw in problems.items():
        _check_problem(f"indicators.problems.{label}", raw)
    return cast(Mapping[str, Any], deep_freeze(dict(policy)))


def _check_problem(field: str, value: object) -> None:
    entry = _object(value, _PROBLEM_FIELDS, field)
    n_obj = entry["n_obj"]
    if not isinstance(entry["problem"], str) or not isinstance(entry["problem_id"], str) or not _positive_int(n_obj):
        raise ValueError(f"{field}: problem, problem_id and a positive n_obj")
    front, point, reason = entry["reference_front"], entry["hv_reference_point"], entry["unavailable_reason"]
    if front is None:
        if point is not None or not _reason(reason):
            raise ValueError(f"{field}: without a reference front, no reference point and a reason")
        return
    recorded = _object(front, _FRONT_FIELDS, f"{field}.reference_front")
    if (
        recorded["source"] not in REFERENCE_FRONT_SOURCES
        or not isinstance(recorded["file"], str)
        or not isinstance(recorded["sha256"], str)
        or len(recorded["sha256"]) != 64
        or not _positive_int(recorded["points"])
    ):
        raise ValueError(f"{field}.reference_front: source, file, SHA-256 and number of points")
    if reason is not None or not isinstance(point, (list, tuple)) or len(point) != n_obj or not all(_finite(item) for item in point):
        raise ValueError(f"{field}.hv_reference_point: one finite value per objective and no reason")


def check_indicator_record(value: object) -> Mapping[str, Any]:
    """Check an attempt's indicators, a value or the reason for its absence for each one, and return them frozen."""
    if not isinstance(value, Mapping) or not value:
        raise ValueError("indicators: a non-empty object")
    for name, raw in value.items():
        if name not in STUDY_INDICATORS:
            raise ValueError(f"indicators.{name}: one of {list(STUDY_INDICATORS)}")
        item = _object(raw, {"value", "reason"}, f"indicators.{name}")
        if item["value"] is None:
            if not _reason(item["reason"]):
                raise ValueError(f"indicators.{name}: a reason for a missing value")
        elif not _finite(item["value"]) or item["reason"] is not None:
            raise ValueError(f"indicators.{name}: a finite value and no reason")
    return cast(Mapping[str, Any], deep_freeze(dict(value)))


def indicator_metrics(record: Mapping[str, Any] | None) -> dict[str, Any]:
    """The values of an attempt's indicators by name, ``None`` for those it has no value for."""
    if record is None:
        return {}
    return {str(name): cast(Mapping[str, Any], item).get("value") for name, item in record.items()}


def _object(value: object, fields: set[str], field: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping) or set(value) != fields:
        raise ValueError(f"{field}: an object with exactly {sorted(fields)}")
    return cast(Mapping[str, Any], value)


def _reason(value: object) -> bool:
    return isinstance(value, str) and 0 < len(value) <= _MAX_REASON


def _finite(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _positive_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


__all__ = [
    "POLICY",
    "REFERENCE_FRONT_SOURCES",
    "STUDY_INDICATORS",
    "check_indicator_policy",
    "check_indicator_record",
    "indicator_metrics",
]
