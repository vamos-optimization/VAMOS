"""Quality indicators that a study computes for each successful run (VAMOS 1.6.0).

``StudySpec(indicators=["hv", "igd_plus"], reference_front="vamos")`` asks for them. Planning freezes a
policy for each problem entry in ``plan.json``; when a run succeeds, its values under that policy enter
the success event and the attempt record, and the summary projects them into each row's ``metrics``.
The policy, recorded in the plan:

- **Front.** The run's feasible solutions (every stored constraint ``G <= 0``; all of them when the run
  stores no ``G``) that no other one dominates, taken from the run's stored ``F``.
- **Reference front.** The problem's packaged front for its number of objectives, from the chosen
  source (:func:`~vamos.foundation.problem.resolver.resolve_reference_front_path`), recorded by file
  name, SHA-256 and number of points. A problem without one, or whose options (``problem_kwargs``) may
  change its front, gets no indicator, with the reason ``NO_REFERENCE_FRONT`` or ``PROBLEM_OPTIONS``.
- **Hypervolume reference point.** The nadir of the reference front plus 10% of its range in each
  objective (:func:`~vamos.foundation.quality_indicators.reference_points.near_nadir_reference`), the point that the command
  line's hypervolume termination (``--hv-threshold``, which sets ``hv_reached``) and ``vamos profile``
  derive from the reference front. Solutions that do not dominate it add no volume, and a run without
  feasible solutions has hypervolume 0.
- **Normalization.** None: the indicators measure the problem's own objective values.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np
from numpy.typing import NDArray

from vamos.experiment.artifacts.models import StoredRun, deep_freeze

from .errors import InvalidStudySpecError
from .indicator_records import POLICY, REFERENCE_FRONT_SOURCES, STUDY_INDICATORS
from .matrix import matrix_cell, problem_settings
from .spec_values import invalid_spec, nonempty_string

if TYPE_CHECKING:
    from .models import PlanTask, Study, StudySpec

_PROBLEM_CONFIG = {"n_var", "n_obj", "encoding", "constraint_convention"}


def indicator_request(indicators: object, reference_front: object) -> tuple[tuple[str, ...], str]:
    """Validate ``StudySpec.indicators`` and ``reference_front``: canonical indicator names, each once."""
    raw = () if indicators is None else indicators
    if isinstance(raw, (str, bytes)) or not isinstance(raw, Sequence):
        invalid_spec("indicators", f"sequence of indicator names from {list(STUDY_INDICATORS)}", type(raw).__name__)
    names: list[str] = []
    for index, value in enumerate(raw):
        text = nonempty_string(f"indicators[{index}]", value)
        name = _canonical_name(text)
        if name not in STUDY_INDICATORS:
            invalid_spec(f"indicators[{index}]", f"one of {list(STUDY_INDICATORS)}", text, reason="UNKNOWN_INDICATOR")
        if name in names:
            invalid_spec(f"indicators[{index}]", "each indicator once", text, reason="DUPLICATE_INDICATOR")
        names.append(name)
    if reference_front not in REFERENCE_FRONT_SOURCES:
        invalid_spec("reference_front", f"one of {list(REFERENCE_FRONT_SOURCES)}", reference_front)
    if not names and reference_front != "vamos":
        invalid_spec("reference_front", "the default 'vamos' unless the study computes indicators", reference_front)
    return tuple(names), str(reference_front)


def _canonical_name(text: str) -> str:
    """The canonical name of an indicator or of one of its aliases (``igd+``), or the text itself."""
    from vamos.foundation.quality_indicators.moocore_indicators import canonical_indicator_name

    try:
        return canonical_indicator_name(text)
    except ValueError:
        return text


def resolve_indicator_policy(spec: StudySpec, tasks: Sequence[PlanTask]) -> Mapping[str, Any] | None:
    """The study's frozen indicator policy, one entry per problem label, or ``None`` without indicators."""
    if not spec.indicators:
        return None
    from vamos.foundation.quality_indicators.moocore_indicators import has_moocore

    if not has_moocore():
        raise InvalidStudySpecError(
            operation="resolve study plan",
            reason="INDICATOR_UNAVAILABLE",
            field="indicators",
            expected="MooCore, which computes the indicators",
            actual="moocore is not installed",
            action='Install it with pip install "vamos-optimization[compute]"; no study directory was published.',
        )
    settings = problem_settings(spec)
    problems: dict[str, Any] = {}
    for task in sorted(tasks, key=lambda item: item.plan_index):
        cell = matrix_cell(spec, task.plan_index, len(tasks))
        if cell is None:
            raise AssertionError("planning numbers its tasks in matrix order")
        setting = settings[cell[0]]
        if setting.label not in problems:
            problems[setting.label] = _problem_policy(setting.problem, task.resolved_run_spec, spec.reference_front)
    return cast(
        Mapping[str, Any],
        deep_freeze({"names": list(spec.indicators), "reference_front_source": spec.reference_front, **POLICY, "problems": problems}),
    )


def _problem_policy(problem: str, resolved: Mapping[str, Any], source: str) -> dict[str, Any]:
    from vamos.foundation.problem.resolver import resolve_reference_front_path
    from vamos.foundation.quality_indicators.reference_points import near_nadir_reference

    component = cast(Mapping[str, Any], resolved["problem"])
    config = cast(Mapping[str, Any], component["config"])
    n_obj = int(config["n_obj"])
    entry: dict[str, Any] = {
        "problem": problem.strip().lower(),
        "problem_id": component["component_id"],
        "n_obj": n_obj,
        "reference_front": None,
        "hv_reference_point": None,
        "unavailable_reason": None,
    }
    if set(config) - _PROBLEM_CONFIG:
        # The packaged fronts are those of the problems' default options.
        entry["unavailable_reason"] = "PROBLEM_OPTIONS"
        return entry
    path = resolve_reference_front_path(entry["problem"], None, n_obj=n_obj, source=source)
    if path is None:
        entry["unavailable_reason"] = "NO_REFERENCE_FRONT"
        return entry
    data = Path(path).read_bytes()
    try:
        front = _front_from_bytes(data, n_obj)
    except ValueError:
        entry["unavailable_reason"] = "INVALID_REFERENCE_FRONT"
        return entry
    entry["reference_front"] = {"source": source, "file": Path(path).name, "sha256": hashlib.sha256(data).hexdigest(), "points": len(front)}
    entry["hv_reference_point"] = [float(value) for value in near_nadir_reference(front)]
    return entry


def _front_from_bytes(data: bytes, n_obj: int) -> NDArray[np.float64]:
    import io

    front = np.loadtxt(io.StringIO(data.decode("utf-8")), delimiter=",", ndmin=2)
    if front.shape[1] != n_obj or front.shape[0] == 0 or not np.isfinite(front).all():
        raise ValueError("reference front has the wrong shape or non-finite values")
    return np.asarray(front, dtype=float)


@dataclass(frozen=True, slots=True)
class IndicatorPlan:
    """A study's frozen indicator policy and the problem label of each of its tasks."""

    policy: Mapping[str, Any]
    labels: Mapping[str, str]

    def compute(self, task_id: str, stored: StoredRun) -> Mapping[str, Any]:
        """The indicators of a task's successful run: a value or the reason for its absence, per indicator."""
        names = [str(name) for name in self.policy["names"]]
        problems = cast(Mapping[str, Any], self.policy["problems"])
        entry = problems.get(self.labels.get(task_id, ""))
        if entry is None:
            return _unavailable(names, "NO_INDICATOR_POLICY")
        if entry["reference_front"] is None:
            return _unavailable(names, str(entry["unavailable_reason"]))
        try:
            reference = _packaged_front(entry, str(self.policy["reference_front_source"]))
        except (OSError, ValueError):
            reference = None
        if reference is None:
            return _unavailable(names, "REFERENCE_FRONT_CHANGED")
        try:
            front = run_front(stored)
        except ValueError:
            return _unavailable(names, "INVALID_RUN_FRONT")
        point = np.asarray(entry["hv_reference_point"], dtype=float)
        return cast(Mapping[str, Any], deep_freeze({name: _indicator(name, front, reference, point) for name in names}))


def indicator_plan(study: Study) -> IndicatorPlan | None:
    """The indicator policy of a loaded study with its tasks' labels, or ``None`` when it computes none."""
    policy = study.plan.indicators
    if policy is None:
        return None
    settings = problem_settings(study.spec)
    labels: dict[str, str] = {}
    for task in study.plan.tasks:
        cell = matrix_cell(study.spec, task.plan_index, study.plan.task_count)
        if cell is not None:
            labels[task.task_id] = settings[cell[0]].label
    return IndicatorPlan(policy, labels)


def run_front(stored: StoredRun) -> NDArray[np.float64]:
    """The non-dominated feasible solutions of a stored run's ``F``: the front its indicators measure."""
    from vamos.foundation.quality_indicators.pareto import pareto_filter

    result = stored.result
    front = np.asarray(result.F, dtype=float)
    constraints = result.data.get("G") if isinstance(result.data, Mapping) else None
    # G is row-aligned with F: (n, k), or (n,) for one constraint. A run without solutions stores (0, k), which
    # reshape(0, -1) cannot take, so it is the empty front directly, as is a run without constraint values.
    if constraints is not None and len(front) and np.size(constraints):
        front = front[np.all(np.asarray(constraints, dtype=float).reshape(len(front), -1) <= 0.0, axis=1)]
    if not len(front):
        return front.reshape(0, front.shape[-1] if front.ndim == 2 else 0)
    return np.asarray(pareto_filter(front), dtype=float)


def _packaged_front(entry: Mapping[str, Any], source: str) -> NDArray[np.float64] | None:
    """The reference front the plan recorded, or ``None`` when the installed file differs from it."""
    from vamos.foundation.problem.resolver import resolve_reference_front_path

    recorded = cast(Mapping[str, Any], entry["reference_front"])
    path = resolve_reference_front_path(str(entry["problem"]), None, n_obj=int(entry["n_obj"]), source=source)
    if path is None or Path(path).name != recorded["file"]:
        return None
    data = Path(path).read_bytes()
    if hashlib.sha256(data).hexdigest() != recorded["sha256"]:
        return None
    return _front_from_bytes(data, int(entry["n_obj"]))


def _indicator(name: str, front: NDArray[np.float64], reference: NDArray[np.float64], point: NDArray[np.float64]) -> dict[str, Any]:
    from vamos.foundation.quality_indicators.moocore_indicators import get_indicator

    if not len(front):
        # No feasible solution: it dominates no volume, and its distance to the reference front is undefined.
        return {"value": 0.0, "reason": None} if name == "hv" else {"value": None, "reason": "NO_FEASIBLE_SOLUTION"}
    try:
        indicator = get_indicator(name, reference_point=point) if name == "hv" else get_indicator(name, reference_front=reference)
        value = float(cast(float, indicator.compute(front).value))
    except Exception:
        return {"value": None, "reason": "INDICATOR_FAILED"}
    return {"value": value, "reason": None} if math.isfinite(value) else {"value": None, "reason": "UNDEFINED_VALUE"}


def _unavailable(names: Sequence[str], reason: str) -> Mapping[str, Any]:
    return cast(Mapping[str, Any], deep_freeze({name: {"value": None, "reason": reason} for name in names}))


__all__ = [
    "IndicatorPlan",
    "indicator_plan",
    "indicator_request",
    "resolve_indicator_policy",
    "run_front",
]
