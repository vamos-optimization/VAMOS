"""Validation of the values of a StudySpec, shared by its fields and its matrix entries."""

from __future__ import annotations

import numbers
import operator
from collections.abc import Mapping
from typing import Any, NoReturn, cast

from vamos.experiment.artifacts.errors import RunArtifactError
from vamos.experiment.artifacts.jsonio import canonical_json_bytes, normalize_json
from vamos.experiment.artifacts.models import deep_freeze

from .errors import InvalidStudySpecError


def invalid_spec(field_name: str, expected: object, actual: object, *, reason: str = "INVALID_STUDY_SPEC") -> NoReturn:
    raise InvalidStudySpecError(
        operation="validate study spec",
        reason=reason,
        field=field_name,
        expected=expected,
        actual=actual,
        action="Correct the StudySpec before creating a study; no directory was published.",
    )


def positive_optional(name: str, value: object) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, numbers.Integral) or int(value) < 1:
        invalid_spec(name, "positive integer or None", value)
    return operator.index(value)


def nonempty_string(name: str, value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        invalid_spec(name, "non-empty string", value)
    return value.strip()


def frozen_json_mapping(name: str, value: Mapping[str, object] | None, *, max_bytes: int) -> Mapping[str, Any]:
    raw: Mapping[str, object] = {} if value is None else value
    if not isinstance(raw, Mapping):
        invalid_spec(name, "JSON object", type(raw).__name__)
    try:
        normalized = normalize_json(raw, field=f"$.{name}")
        encoded = canonical_json_bytes(normalized)
    except RunArtifactError as exc:
        reason = "NON_FINITE_NUMBER" if "non-finite" in exc.reason else "INVALID_STUDY_SPEC"
        invalid_spec(name, "bounded JSON-only object", exc.actual, reason=reason)
    if not isinstance(normalized, dict):
        raise AssertionError("normalized mapping is not an object")
    if len(encoded) > max_bytes:
        invalid_spec(name, f"at most {max_bytes} canonical JSON bytes", len(encoded), reason="RESOURCE_LIMIT")
    return cast(Mapping[str, Any], deep_freeze(normalized))


__all__ = ["frozen_json_mapping", "invalid_spec", "nonempty_string", "positive_optional"]
