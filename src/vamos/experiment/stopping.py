"""The ``("any", {criterion: value, ...})`` termination of ``optimize``: the run stops at the first criterion met.

``max_evaluations``, ``n_gen`` and ``hv`` reach the algorithm, which enforces them as it does when they are given alone.
``max_time``, ``target`` and ``stagnation`` are asked through the live callback's ``should_stop``, after each generation.
"""

from __future__ import annotations

import math
import numbers
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from vamos.engine.algorithm.components.hooks import live_should_stop
from vamos.engine.algorithm.components.termination import parse_budget
from vamos.engine.hooks.live_viz import LiveVisualization
from vamos.experiment.time_limit import UNBOUNDED_EVALUATIONS, TimeLimit, parse_time_limit
from vamos.experiment.types import TerminationSpec
from vamos.foundation.eval.incumbent import IncumbentTracker
from vamos.foundation.exceptions import ConfigurationError
from vamos.foundation.observer import RunContext

#: The criteria that ``any`` combines, each at most once.
COMBINABLE_CRITERIA = ("max_evaluations", "n_gen", "hv", "max_time", "target", "stagnation")
#: The criteria that follow the best solution of a single-objective run.
SINGLE_OBJECTIVE_CRITERIA = ("target", "stagnation")
_EXAMPLE = "Use for example ('any', {'max_evaluations': 100000, 'target': 1e-8, 'stagnation': 20000})."


@dataclass(frozen=True)
class StopPlan:
    """How a run stops: what the algorithm enforces, and what a callback asks after each generation."""

    termination: TerminationSpec
    seconds: float | None = None
    target: float | None = None
    stagnation: int | None = None
    min_improvement: float = 0.0
    #: The normalized criteria of an ``any`` termination, ``None`` for any other.
    criteria: Mapping[str, Any] | None = None

    @property
    def follows_incumbent(self) -> bool:
        return self.target is not None or self.stagnation is not None


def plan_stop(termination: TerminationSpec) -> StopPlan:
    """Split a termination into the part the algorithm enforces and the part a callback asks."""
    kind, value = termination
    if kind == "max_time":
        seconds, cap = parse_time_limit(value)
        return StopPlan(("max_evaluations", UNBOUNDED_EVALUATIONS if cap is None else cap), seconds=seconds)
    if kind in SINGLE_OBJECTIVE_CRITERIA:
        raise ConfigurationError(f"The {kind} criterion may never be met, so it needs a budget beside it.", suggestion=_EXAMPLE)
    if kind != "any":
        return StopPlan(termination)
    criteria = normalize_any(value)
    time_limit = criteria.get("max_time", {})
    stagnation = criteria.get("stagnation", {})
    return StopPlan(
        _algorithm_termination(criteria),
        seconds=time_limit.get("seconds"),
        target=criteria.get("target"),
        stagnation=stagnation.get("evaluations"),
        min_improvement=stagnation.get("min_improvement", 0.0),
        criteria=criteria,
    )


def normalize_any(value: object) -> dict[str, Any]:
    """The criteria of an ``any`` termination as a run records them; normalizing them again changes nothing."""
    if not isinstance(value, Mapping) or not value:
        raise ConfigurationError(f"The any termination takes a mapping from criteria to their values; got {value!r}.", suggestion=_EXAMPLE)
    unknown = sorted(str(name) for name in value if name not in COMBINABLE_CRITERIA)
    if unknown:
        raise ConfigurationError(
            f"The any termination combines {', '.join(COMBINABLE_CRITERIA)}; got {', '.join(unknown)}.", suggestion=_EXAMPLE
        )
    criteria: dict[str, Any] = {}
    for name in ("max_evaluations", "n_gen"):
        if name in value:
            criteria[name] = _count(value[name], name)
    if "hv" in value:
        if not isinstance(value["hv"], Mapping):
            raise ConfigurationError(f"The hv criterion takes a mapping with target_value and reference_point; got {value['hv']!r}.")
        criteria["hv"] = dict(value["hv"])
        if criteria["hv"].get("max_evaluations") is not None:
            criteria["hv"]["max_evaluations"] = _count(criteria["hv"]["max_evaluations"], "max_evaluations")
    if "max_time" in value:
        seconds, cap = parse_time_limit(value["max_time"])
        criteria["max_time"] = {"seconds": seconds, "max_evaluations": cap}
    if "target" in value:
        criteria["target"] = _finite(value["target"], "The target criterion")
    if "stagnation" in value:
        criteria["stagnation"] = _stagnation(value["stagnation"])
    if not _evaluation_caps(criteria) and "n_gen" not in criteria and "max_time" not in criteria:
        raise ConfigurationError("The any termination needs max_evaluations, n_gen or max_time, so that the run ends.", suggestion=_EXAMPLE)
    return criteria


def is_wall_clock(termination: tuple[str, object]) -> bool:
    """Whether the termination includes a time limit, so that where the run stops depends on the machine."""
    kind, value = termination
    return kind == "max_time" or (kind == "any" and isinstance(value, Mapping) and "max_time" in value)


class StopConditions:
    """A live callback that ends a run at its target, its stagnation limit or its time limit, whichever is met first.

    It forwards every call to the user's callback, whose ``should_stop`` still stops the run. The target and the
    stagnation limit are checked after each generation, on the exact record of the evaluations.
    """

    def __init__(self, plan: StopPlan, tracker: IncumbentTracker | None, callback: LiveVisualization | None) -> None:
        self._plan = plan
        self._tracker = tracker
        self.time_limit = None if plan.seconds is None else TimeLimit(plan.seconds, callback)
        self._inner: LiveVisualization | None = callback if self.time_limit is None else self.time_limit
        self._reason: str | None = None
        # The stagnation count: the last improvement that counted, and how many of the record were read.
        self._reference: tuple[float, float] = (math.inf, math.inf)
        self._last_progress = 0
        self._read = 0

    def on_start(self, ctx: RunContext | None = None) -> None:
        if self._inner is not None:
            self._inner.on_start(ctx)

    def on_generation(self, generation: int, F: Any = None, X: Any = None, stats: dict[str, Any] | None = None) -> None:
        if self._inner is not None:
            self._inner.on_generation(generation, F=F, X=X, stats=stats)

    def on_end(self, final_F: Any = None, final_stats: dict[str, Any] | None = None) -> None:
        if self._inner is not None:
            self._inner.on_end(final_F=final_F, final_stats=final_stats)

    def should_stop(self) -> bool:
        asked = self._inner is not None and live_should_stop(self._inner)
        if self._reason is None:
            if self._target_reached():
                self._reason = "target"
            elif self._stagnated():
                self._reason = "stagnation"
            elif asked:
                self._reason = "max_time" if self.time_limit is not None and self.time_limit.reached else "callback"
        return self._reason is not None

    def stopped_by(self, hv_reached: bool) -> str:
        """The criterion that ended the run; ``callback`` when the user's callback did."""
        if self._reason is not None:
            return self._reason
        if hv_reached:
            return "hv"
        criteria = self._plan.criteria or {}
        return "n_gen" if "n_gen" in criteria and not _evaluation_caps(criteria) else "max_evaluations"

    def _target_reached(self) -> bool:
        best = None if self._tracker is None else self._tracker.best
        return self._plan.target is not None and best is not None and best.violation == 0.0 and best.objective <= self._plan.target

    def _stagnated(self) -> bool:
        if self._plan.stagnation is None or self._tracker is None:
            return False
        for item in self._tracker.improvements[self._read :]:
            violation, objective = self._reference
            # Less violation always counts; a lower objective only from min_improvement on.
            if item.violation < violation or item.objective <= objective - self._plan.min_improvement:
                self._reference = (item.violation, item.objective)
                self._last_progress = item.evaluation
        self._read = len(self._tracker.improvements)
        return self._tracker.evaluations - self._last_progress >= self._plan.stagnation


def _algorithm_termination(criteria: Mapping[str, Any]) -> TerminationSpec:
    caps = _evaluation_caps(criteria)
    budget = min(caps, default=UNBOUNDED_EVALUATIONS)
    hv = criteria.get("hv")
    if "n_gen" in criteria:
        if not caps and hv is None:
            return ("n_gen", criteria["n_gen"])
        # Only the algorithm knows the population that n_gen multiplies, so it takes the smaller of the budgets.
        combined: dict[str, Any] = {"n_gen": criteria["n_gen"], "max_evaluations": budget}
        return ("any", combined if hv is None else {**combined, "hv": hv})
    if hv is not None:
        return ("hv", {**hv, "max_evaluations": budget})
    return ("max_evaluations", budget)


def _evaluation_caps(criteria: Mapping[str, Any]) -> list[int]:
    caps = [criteria.get("max_evaluations")]
    caps += [criteria[name].get("max_evaluations") for name in ("hv", "max_time") if name in criteria]
    return [cap for cap in caps if cap is not None]


def _stagnation(value: object) -> dict[str, Any]:
    evaluations: object = value
    min_improvement: object = 0.0
    if isinstance(value, Mapping):
        unknown = sorted(str(key) for key in value if key not in ("evaluations", "min_improvement"))
        if unknown or "evaluations" not in value:
            raise ConfigurationError(
                f"The stagnation criterion takes evaluations and an optional min_improvement; got {sorted(map(str, value))}.",
                suggestion="Use 'stagnation': 20000 or 'stagnation': {'evaluations': 20000, 'min_improvement': 1e-6}.",
            )
        evaluations, min_improvement = value["evaluations"], value.get("min_improvement", 0.0)
    parsed = _finite(min_improvement, "The min_improvement of the stagnation criterion")
    if parsed < 0.0:
        raise ConfigurationError(f"The min_improvement of the stagnation criterion must not be negative; got {min_improvement!r}.")
    return {"evaluations": _count(evaluations, "stagnation"), "min_improvement": parsed}


def _count(value: object, label: str) -> int:
    try:
        return parse_budget(value, label, "The any termination")
    except ValueError as exc:
        raise ConfigurationError(str(exc)) from exc


def _finite(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, numbers.Real) or not math.isfinite(float(value)):
        raise ConfigurationError(f"{label} must be a finite number; got {value!r}.")
    return float(value)


__all__ = [
    "COMBINABLE_CRITERIA",
    "SINGLE_OBJECTIVE_CRITERIA",
    "StopConditions",
    "StopPlan",
    "is_wall_clock",
    "normalize_any",
    "plan_stop",
]
