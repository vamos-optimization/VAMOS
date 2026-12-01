"""Immutable models for planned and executed StudyManifest v1 roots."""

from __future__ import annotations

import numbers
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from vamos.experiment.artifacts.models import LoadLimits, deep_thaw

from .contenders import Contenders, algorithm_entries
from .indicators import indicator_request
from .limits import StudyLoadLimits
from .matrix import ProblemEntry, problem_entries
from .spec_values import frozen_json_mapping as _frozen_json_mapping
from .spec_values import invalid_spec as _invalid
from .spec_values import positive_optional as _positive_optional

if TYPE_CHECKING:
    from .report_models import StudyReport, StudySummary

SCHEMA_VERSION = "1.0.0"
OnErrorPolicy = Literal["fail_fast", "continue"]
StudyState = Literal["created", "running", "paused", "completed", "completed_with_failures", "failed", "cancelled"]
TaskState = Literal["pending", "running", "succeeded", "failed", "interrupted", "cancelled", "skipped"]
AttemptState = Literal["created", "running", "succeeded", "failed", "interrupted", "cancelled"]


def _seeds(values: Sequence[int]) -> tuple[int, ...]:
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        _invalid("seeds", "sequence of integers", type(values).__name__)
    result: list[int] = []
    for index, value in enumerate(values):
        if isinstance(value, bool) or not isinstance(value, numbers.Integral):
            _invalid(f"seeds[{index}]", "integer seed", value)
        result.append(int(value))
    return tuple(result)


@dataclass(frozen=True, slots=True)
class StudySpec:
    """Validated, immutable user intent for a deterministic study plan.

    Seeds are explicit. All defaults selected during creation are frozen into
    each task's resolved run specification before publication.

    An entry of ``problems`` is a problem name or (development after 1.5.3) an object with
    the problem's own settings: ``{"problem": "dtlz2", "n_obj": 5, "label":
    "dtlz2-5obj"}`` with the optional fields ``label``, ``n_var``, ``n_obj``
    and ``problem_kwargs``. An entry's ``n_var`` and ``n_obj`` replace the
    study-wide ones for that problem, and its ``problem_kwargs`` apply over the
    study-wide ``problem_kwargs`` key by key. Summary rows name each entry by
    its label, the problem name unless the entry gives one; labels must be
    unique, so two entries of one problem need labels.

    ``algorithms`` is a sequence of algorithm names or (development after
    1.5.3) a mapping from contender names to contenders, several
    configurations of one algorithm in one study: ``{"algorithm": "nsgaii",
    "config": {...}}`` with the configuration fields that
    ``algorithm_configs`` takes, or ``{"algorithm": "nsgaii", "space":
    "nsgaii", "values": {...}}``, a configuration of a built-in parameter
    space. Contenders are ordered by name and take no ``algorithm_configs``;
    summary rows name each task's contender, and its resolved spec records the
    configuration it runs.

    ``indicators`` (development after 1.5.3) names the quality indicators to
    compute for each successful run, from ``hv``, ``igd``, ``igd_plus``,
    ``epsilon_additive``, ``epsilon_multiplicative`` and ``avg_hausdorff``
    (or their aliases, such as ``igd+``), against the problem's reference
    front from ``reference_front``: ``"vamos"`` or ``"jmetal"``. The plan
    records the policy; summary rows report the values in ``metrics``.
    """

    problems: Sequence[ProblemEntry]
    algorithms: Sequence[str] | Contenders
    seeds: Sequence[int]
    max_evaluations: int | None = None
    pop_size: int | None = None
    engine: str | None = None
    eval_strategy: str = "serial"
    n_var: int | None = None
    n_obj: int | None = None
    problem_kwargs: Mapping[str, object] | None = None
    algorithm_configs: Mapping[str, object] | None = None
    on_error: OnErrorPolicy = "fail_fast"
    max_attempts_per_task: int = 3
    labels: Mapping[str, object] | None = None
    metadata: Mapping[str, object] | None = None
    study_id: str | None = field(default=None, init=False, repr=False, compare=False)
    indicators: Sequence[str] = field(default=(), kw_only=True)
    reference_front: str = field(default="vamos", kw_only=True)

    def __post_init__(self) -> None:
        object.__setattr__(self, "problems", problem_entries(self.problems))
        object.__setattr__(self, "algorithms", algorithm_entries(self.algorithms))
        object.__setattr__(self, "seeds", _seeds(self.seeds))
        indicators, reference_front = indicator_request(self.indicators, self.reference_front)
        object.__setattr__(self, "indicators", indicators)
        object.__setattr__(self, "reference_front", reference_front)
        object.__setattr__(self, "max_evaluations", _positive_optional("max_evaluations", self.max_evaluations))
        object.__setattr__(self, "pop_size", _positive_optional("pop_size", self.pop_size))
        object.__setattr__(self, "n_var", _positive_optional("n_var", self.n_var))
        object.__setattr__(self, "n_obj", _positive_optional("n_obj", self.n_obj))
        if self.engine is not None and (not isinstance(self.engine, str) or not self.engine.strip()):
            _invalid("engine", "non-empty string or None", self.engine)
        if self.eval_strategy not in {"serial", "multiprocessing", "dask"}:
            _invalid("eval_strategy", "'serial', 'multiprocessing', or 'dask'", self.eval_strategy)
        if self.on_error not in ("fail_fast", "continue"):
            _invalid("on_error", "'fail_fast' or 'continue'", self.on_error)
        attempts = _positive_optional("max_attempts_per_task", self.max_attempts_per_task)
        if attempts is None:
            raise AssertionError("max_attempts_per_task cannot be None")
        object.__setattr__(self, "max_attempts_per_task", attempts)
        object.__setattr__(self, "problem_kwargs", _frozen_json_mapping("problem_kwargs", self.problem_kwargs, max_bytes=256 * 1024))
        object.__setattr__(
            self, "algorithm_configs", _frozen_json_mapping("algorithm_configs", self.algorithm_configs, max_bytes=1024 * 1024)
        )
        object.__setattr__(self, "labels", _frozen_json_mapping("labels", self.labels, max_bytes=256 * 1024))
        object.__setattr__(self, "metadata", _frozen_json_mapping("metadata", self.metadata, max_bytes=1024 * 1024))

    def as_intent_dict(self) -> dict[str, Any]:
        """Return a detached JSON representation without document identity."""
        # A study without indicators keeps the VAMOS 1.5.3 encoding.
        indicators = {"indicators": {"names": list(self.indicators), "reference_front": self.reference_front}} if self.indicators else {}
        return {
            "matrix": {
                "problems": [deep_thaw(entry) for entry in self.problems],
                "algorithms": deep_thaw(self.algorithms) if isinstance(self.algorithms, Mapping) else list(self.algorithms),
                "seeds": list(self.seeds),
            },
            "run_defaults": {
                "max_evaluations": self.max_evaluations,
                "pop_size": self.pop_size,
                "engine": self.engine,
                "eval_strategy": self.eval_strategy,
                "n_var": self.n_var,
                "n_obj": self.n_obj,
                "problem_kwargs": deep_thaw(self.problem_kwargs),
                "algorithm_configs": deep_thaw(self.algorithm_configs),
            },
            "policy": {
                "on_error": self.on_error,
                "max_attempts_per_task": self.max_attempts_per_task,
            },
            "labels": deep_thaw(self.labels),
            "metadata": deep_thaw(self.metadata),
            **indicators,
        }


@dataclass(frozen=True, slots=True)
class PlanTask:
    plan_index: int
    requested_run: Mapping[str, Any]
    resolved_run_spec: Mapping[str, Any]
    task_id: str
    task_spec_sha256: str


@dataclass(frozen=True, slots=True)
class ResolvedStudyPlan:
    plan_id: str
    tasks: tuple[PlanTask, ...]
    document_sha256: str
    #: Development after 1.5.3: the frozen indicator policy of a study that computes indicators.
    indicators: Mapping[str, Any] | None = None

    @property
    def task_count(self) -> int:
        return len(self.tasks)


@dataclass(frozen=True, slots=True)
class DocumentReference:
    path: str
    role: str
    required_for: tuple[str, ...]
    semantic_sha256: str
    sha256: str
    bytes: int


@dataclass(frozen=True, slots=True)
class StudyCounts:
    tasks: int
    pending: int
    running: int
    succeeded: int
    failed: int
    interrupted: int
    cancelled: int
    skipped: int


@dataclass(frozen=True, slots=True)
class StudyManifest:
    study_id: str
    plan_id: str
    state: StudyState
    created_at: str
    updated_at: str
    execution_id: str | None
    on_error: OnErrorPolicy
    max_attempts_per_task: int
    spec: DocumentReference
    plan: DocumentReference
    counts: StudyCounts
    checkpoint_sequence: int
    checkpoint_event_sha256: str
    document_sha256: str


@dataclass(frozen=True, slots=True)
class AttemptReference:
    attempt_id: str
    attempt_number: int
    path: str
    role: str
    required_for: tuple[str, ...]
    semantic_sha256: str
    sha256: str
    bytes: int


@dataclass(frozen=True, slots=True)
class Retryability:
    retryable: bool
    category: str | None
    attempts_remaining: int


@dataclass(frozen=True, slots=True)
class TaskRecord:
    study_id: str
    task_id: str
    plan_index: int
    state: TaskState
    attempts: tuple[AttemptReference, ...]
    current_attempt_id: str | None
    selected_success_attempt_id: str | None
    retryability: Retryability
    reason: Mapping[str, Any] | None
    claim_epoch: int
    document_sha256: str


@dataclass(frozen=True, slots=True)
class AttemptRecord:
    study_id: str
    task_id: str
    attempt_id: str
    attempt_number: int
    execution_id: str
    status: AttemptState
    timestamps: Mapping[str, Any]
    lease_evidence: Mapping[str, Any] | None
    failure: Mapping[str, Any] | None
    run_reference: Mapping[str, Any] | None
    document_sha256: str
    #: Development after 1.5.3: a succeeded attempt's indicators under the plan's policy.
    indicators: Mapping[str, Any] | None = None


@dataclass(frozen=True, slots=True)
class StudyEvent:
    sequence: int
    event_id: str
    event_type: str
    entity_kind: str
    entity_id: str
    transition_from: str | None
    transition_to: str
    execution_id: str | None
    timestamp: str
    reason: Mapping[str, Any] | None
    payload: Mapping[str, Any]
    previous_event_sha256: str | None
    document_sha256: str
    file_sha256: str = ""


@dataclass(frozen=True, slots=True)
class Study:
    """Immutable, data-only handle for a verified persisted study."""

    root: Path
    manifest: StudyManifest
    spec: StudySpec
    plan: ResolvedStudyPlan
    tasks: tuple[TaskRecord, ...]
    attempts: tuple[AttemptRecord, ...] = field(repr=False)
    events: tuple[StudyEvent, ...] = field(repr=False)
    stored_checkpoint_sequence: int = field(repr=False)
    stored_checkpoint_event_sha256: str = field(repr=False)
    reconciliation_required: bool = field(repr=False)
    # The limits this handle was loaded with; every reload by run(), resume(), retry(), cancel(),
    # inspect() and summarize() uses them, and run_limits bound the study's own runs.
    limits: StudyLoadLimits = field(default=StudyLoadLimits(), kw_only=True, repr=False, compare=False)
    run_limits: LoadLimits = field(default=LoadLimits(), kw_only=True, repr=False, compare=False)

    @property
    def study_id(self) -> str:
        return self.manifest.study_id

    @property
    def plan_id(self) -> str:
        return self.manifest.plan_id

    @property
    def status(self) -> StudyState:
        return self.manifest.state

    def run(self, *, workers: int | None = None) -> Study:
        """Execute this newly created durable study and return it freshly loaded.

        With ``workers=None`` tasks run one at a time in this process. ``workers=N`` (experimental) runs up to N
        tasks at a time, each in a worker process of its own; the results are the same as a sequential run.
        """
        from .execution import execute_study

        return execute_study(self, workers=workers)

    def cancel(self) -> Study:
        """Cancel this study, or ask the process that runs it, in this process or another one, to cancel it."""
        from .execution import cancel_study

        return cancel_study(self)

    def resume(self, *, retry_failed: bool = False, workers: int | None = None) -> Study:
        """Reconcile this study and execute its eligible unfinished tasks, optionally with ``workers`` processes."""
        from .recovery import resume_study

        return resume_study(self, retry_failed=retry_failed, workers=workers)

    def retry(self, *, failed_only: bool = True, workers: int | None = None) -> Study:
        """Explicitly retry eligible terminal attempts without changing the plan, optionally with ``workers``."""
        from .recovery import retry_study

        return retry_study(self, failed_only=failed_only, workers=workers)

    def inspect(self) -> StudyReport:
        """Reload and project current durable state without modifying it."""
        from .projection import project_study

        return project_study(self).report

    def summarize(self) -> StudySummary:
        """Return a deterministic in-memory summary without writing files."""
        from .projection import project_study

        return project_study(self).summary


__all__ = [
    "AttemptRecord",
    "AttemptReference",
    "DocumentReference",
    "OnErrorPolicy",
    "PlanTask",
    "ResolvedStudyPlan",
    "Retryability",
    "SCHEMA_VERSION",
    "Study",
    "StudyCounts",
    "StudyEvent",
    "StudyManifest",
    "StudySpec",
    "TaskRecord",
]
