"""The optional ``trace.json`` of a run: how the best solution of a single-objective run improved."""

from __future__ import annotations

import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any, NoReturn

import numpy as np

from vamos.experiment.optimization_result import SearchTrace

from .errors import ManifestValidationError
from .jsonio import load_json_file
from .models import LoadLimits

TRACE_DOCUMENT_TYPE = "vamos.search-trace"
TRACE_SCHEMA_VERSION = "1.0.0"
TRACE_FILE = "trace.json"
TRACE_MEDIA_TYPE = "application/vnd.vamos.search-trace+json"
#: ``events`` is the role that the run contract reserves for what happened during a run.
TRACE_ROLE = "events"
_COLUMNS = ("evaluations", "objective", "violation")


def result_trace(result: object) -> SearchTrace | None:
    """The trace that ``result`` carries, if any."""
    data = getattr(result, "data", None)
    trace = data.get("trace") if isinstance(data, Mapping) else None
    return trace if isinstance(trace, SearchTrace) else None


def trace_document(trace: SearchTrace) -> dict[str, Any]:
    """The JSON document of a trace; the numbers keep every bit when they are read back."""
    return {
        "document_type": TRACE_DOCUMENT_TYPE,
        "schema_version": TRACE_SCHEMA_VERSION,
        "n_evaluations": int(trace.n_evaluations),
        "improvements": {name: np.asarray(getattr(trace, name)).tolist() for name in _COLUMNS},
    }


def trace_arrays(trace: SearchTrace) -> dict[str, np.ndarray[Any, Any]]:
    """The trace as named arrays, which exact replay compares like those of the result."""
    arrays: dict[str, np.ndarray[Any, Any]] = {f"trace/{name}": np.asarray(getattr(trace, name)) for name in _COLUMNS}
    arrays["trace/n_evaluations"] = np.array([trace.n_evaluations], dtype=np.int64)
    return arrays


def load_trace(path: Path, *, limits: LoadLimits, operation: str) -> SearchTrace:
    """Read and check a ``trace.json``: known identity, equal columns, increasing evaluations, improving solutions."""
    value = load_json_file(
        path,
        operation=operation,
        artifact_role=TRACE_ROLE,
        max_bytes=limits.max_artifact_bytes,
        max_depth=limits.max_json_depth,
    )
    identity = {"document_type": value.get("document_type"), "schema_version": value.get("schema_version")}
    expected = {"document_type": TRACE_DOCUMENT_TYPE, "schema_version": TRACE_SCHEMA_VERSION}
    if identity != expected:
        _malformed(operation, "$", "does not identify the supported trace document", expected, identity)
    improvements = value.get("improvements")
    if not isinstance(improvements, Mapping) or set(improvements) != set(_COLUMNS):
        _malformed(operation, "$.improvements", "does not hold the columns of a trace", _COLUMNS, improvements)
    columns = {name: improvements[name] for name in _COLUMNS}
    if any(not isinstance(column, list) for column in columns.values()) or len({len(column) for column in columns.values()}) != 1:
        _malformed(operation, "$.improvements", "has columns of different lengths", "one array per column, of one length", list(columns))
    total = value.get("n_evaluations")
    evaluations = columns["evaluations"]
    ordered = all(_is_count(item) for item in evaluations) and all(a < b for a, b in zip(evaluations, evaluations[1:]))
    if not isinstance(total, int) or not _is_count(total, minimum=0) or not ordered or (evaluations and evaluations[-1] > total):
        _malformed(operation, "$.improvements.evaluations", "is not an increasing sequence up to n_evaluations", total, evaluations[-3:])
    for name in ("objective", "violation"):
        if not all(_is_number(item) for item in columns[name]):
            _malformed(operation, f"$.improvements.{name}", "holds a value that is not a finite number", "finite numbers", name)
    keys = list(zip(columns["violation"], columns["objective"]))
    if any(later >= earlier for earlier, later in zip(keys, keys[1:])) or any(violation < 0 for violation, _ in keys):
        _malformed(
            operation, "$.improvements", "holds an entry that does not improve the one before it", "improving solutions", "a worse one"
        )
    return SearchTrace(
        evaluations=np.array(evaluations, dtype=np.int64),
        objective=np.array(columns["objective"], dtype=np.float64),
        violation=np.array(columns["violation"], dtype=np.float64),
        n_evaluations=total,
    )


def _is_count(value: object, *, minimum: int = 1) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and minimum <= value < 2**63


def _is_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _malformed(operation: str, field: str, reason: str, expected: Any, actual: Any) -> NoReturn:
    raise ManifestValidationError(
        operation=operation,
        artifact_role=TRACE_ROLE,
        path=TRACE_FILE,
        field=field,
        reason=reason,
        expected=expected,
        actual=actual,
        action="Restore trace.json from the original run.",
    )


__all__ = [
    "TRACE_FILE",
    "TRACE_MEDIA_TYPE",
    "TRACE_ROLE",
    "load_trace",
    "result_trace",
    "trace_arrays",
    "trace_document",
]
