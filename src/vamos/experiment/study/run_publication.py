"""Canonical run publication, verification, and durable task failure."""

from __future__ import annotations

import logging
import os
import traceback
from collections.abc import Callable, Mapping
from contextlib import AbstractContextManager
from dataclasses import replace
from pathlib import Path
from typing import Any, Protocol

from vamos.experiment.artifacts.errors import RunArtifactError, sanitized_message
from vamos.experiment.artifacts.jsonio import canonical_json_bytes
from vamos.experiment.artifacts.models import LoadLimits, StoredRun, deep_freeze, deep_thaw
from vamos.experiment.artifacts.persistence import load_run, save_failed_execution, save_result
from vamos.experiment.artifacts.verification import verify_run
from vamos.foundation.exceptions import ConfigurationError, EvaluationError, ProblemError, VAMOSError

from .commits import append_event, checkpoint_attempt, checkpoint_manifest, checkpoint_task, now_utc, run_reference
from .errors import StudyError, StudyRunPublicationError, StudyRunVerificationError
from .models import AttemptRecord, PlanTask, StudyEvent, StudyManifest, TaskRecord

# Prefix of the EvaluationError that vamos.foundation.eval raises for non-finite or misshaped outputs.
_INVALID_EVALUATION_OUTPUT = "Problem evaluation wrote "
# Errors whose text VAMOS controls.
_VAMOS_ERRORS = (VAMOSError, RunArtifactError, StudyError)


def _logger() -> logging.Logger:
    return logging.getLogger(__name__)


class ExecutionState(Protocol):
    root: Path
    study_id: str
    execution_id: str
    manifest: StudyManifest
    tasks: list[TaskRecord]
    event: StudyEvent
    run_limits: LoadLimits

    @property
    def guard(self) -> Callable[[], AbstractContextManager[None]]:
        """The scope of an outcome commit: the study lock and the lease fence for a coordinated participant."""
        ...


def attach_run_metadata(
    result: Any,
    task: PlanTask,
    run_id: str,
    started_at: str,
    completed_at: str,
    runtime_ms: float,
) -> None:
    result.meta["run_artifact_requested_spec"] = deep_thaw(task.requested_run)
    result.meta["run_artifact_resolved_spec"] = deep_thaw(task.resolved_run_spec)
    result.meta["run_artifact_timestamps"] = {
        "started_at": started_at,
        "completed_at": completed_at,
        "runtime_ms": runtime_ms,
    }
    result.meta["run_artifact_entry_point"] = {
        "kind": "python_api",
        "python": {"callable": "Study.run", "arguments_source": "resolved_spec"},
    }
    result.meta["run_artifact_run_id"] = run_id


def publish_success(
    state: ExecutionState,
    task: TaskRecord,
    plan_task: PlanTask,
    run_id: str,
    result: Any,
    phase: Callable[[str], None],
) -> StoredRun:
    """Publish and fully verify one success before it can enter the journal."""
    run_root = state.root / "runs" / run_id
    try:
        save_result(result, run_root, limits=state.run_limits)
    except Exception as exc:
        raise StudyRunPublicationError(
            operation="publish study task run",
            reason="RUN_PUBLICATION_FAILED",
            study_id=state.study_id,
            task_id=task.task_id,
            attempt_id=task.current_attempt_id,
            current_state="running",
            expected_state="succeeded",
            objective_evaluation_began=True,
            canonical_run_published=os.path.lexists(run_root),
            path=run_root,
            expected="atomically published canonical run",
            actual=type(exc).__name__,
            action="Inspect the unreferenced run path; no success event was published.",
        ) from exc
    phase("after_canonical_run_publication")
    try:
        report = verify_run(run_root, limits=state.run_limits)
        verified = load_run(run_root, verify="all", limits=state.run_limits)
        _validate_published_run(verified, report.numerical_bundle_safety, plan_task, run_id)
    except Exception as exc:
        raise StudyRunVerificationError(
            operation="verify study task run",
            reason="RUN_VERIFICATION_FAILED",
            study_id=state.study_id,
            task_id=task.task_id,
            attempt_id=task.current_attempt_id,
            current_state="running",
            expected_state="succeeded",
            objective_evaluation_began=True,
            canonical_run_published=True,
            path=run_root,
            expected="fully verified successful canonical run",
            actual=type(exc).__name__,
            action="Inspect the unreferenced run; no success event or run reference was published.",
        ) from exc
    phase("after_run_verification")
    return verified


def commit_task_failure(
    state: ExecutionState,
    index: int,
    task: TaskRecord,
    attempt: AttemptRecord,
    plan_task: PlanTask,
    run_id: str,
    exc: Exception,
    *,
    started_at: str,
    objective_began: bool,
) -> None:
    """Persist one verified failed run and its terminal task evidence."""
    completed_at = now_utc()
    failure = _attempt_failure(exc, objective_began)
    # Logs follow the same rule as the records: the sanitized message and where each exception was raised,
    # never the exception itself, whose text and chain a handler would print verbatim.
    _logger().error(
        "Study %s task %s attempt %s failed: %s Raised at: %s",
        state.study_id,
        task.task_id,
        attempt.attempt_id,
        failure["message"],
        _raise_sites(exc),
    )
    run_root = state.root / "runs" / run_id
    try:
        stored = save_failed_execution(
            run_root,
            run_id=run_id,
            requested_spec=plan_task.requested_run,
            resolved_spec=plan_task.resolved_run_spec,
            failure={
                "phase": "optimization" if objective_began else "reconstruction",
                "exception_type": type(exc).__name__,
                "message": failure["message"],
                "traceback": None,
                "optimization_executed": objective_began,
                # Read back when reconciliation recovers this run without the attempt's failure event.
                "retryable": failure["retryable"],
            },
            outcome=_failed_outcome(plan_task, objective_began),
            timestamps={"started_at": started_at, "completed_at": completed_at},
            limits=state.run_limits,
        )
        verify_run(run_root, limits=state.run_limits)
        stored = load_run(run_root, verify="all", limits=state.run_limits)
        if stored.status != "failed" or stored.manifest.task_id != task.task_id:
            raise ValueError("failed run identity or status differs")
        reference = run_reference(stored, study_root=state.root)
    except Exception as publication_error:
        raise StudyRunPublicationError(
            operation="publish failed study task run",
            reason="RUN_PUBLICATION_INTERRUPTED",
            study_id=state.study_id,
            task_id=task.task_id,
            attempt_id=attempt.attempt_id,
            current_state="running",
            expected_state="failed",
            objective_evaluation_began=objective_began,
            canonical_run_published=os.path.lexists(run_root),
            path=run_root,
            expected="verified failed canonical run before failure event",
            actual=type(publication_error).__name__,
            action="Inspect the unreferenced path; no terminal task outcome was fabricated.",
        ) from publication_error
    with state.guard():
        state.event = append_event(
            state.root,
            state.event,
            event_type="attempt_failed",
            entity_kind="attempt",
            entity_id=attempt.attempt_id,
            transition_from="running",
            transition_to="failed",
            execution_id=state.execution_id,
            reason=failure,
            payload={"task_id": task.task_id, "run_reference": reference, "failure": failure},
        )
        timestamps = dict(attempt.timestamps)
        timestamps["completed_at"] = state.event.timestamp
        attempt = replace(
            attempt,
            status="failed",
            timestamps=deep_freeze(timestamps),
            failure=deep_freeze(failure),
            run_reference=reference,
        )
        attempt, attempt_ref = checkpoint_attempt(state.root, attempt)
        task = replace(
            task,
            state="failed",
            attempts=(*task.attempts[:-1], attempt_ref),
            current_attempt_id=None,
            selected_success_attempt_id=None,
            retryability=replace(
                task.retryability,
                retryable=bool(failure["retryable"]) and task.retryability.attempts_remaining > 0,
                category=str(failure["category"]),
            ),
            reason=deep_freeze(failure),
        )
        task = checkpoint_task(state.root, task)
        state.tasks[index] = task
        state.manifest = checkpoint_manifest(
            state.root,
            state.manifest,
            state="running",
            execution_id=state.execution_id,
            tasks=tuple(state.tasks),
            event=state.event,
        )


def _validate_published_run(stored: StoredRun, bundle_status: str, task: PlanTask, run_id: str) -> None:
    arrays = stored.manifest.artifact("result_bundle")
    contract = arrays.array_contract if arrays is not None else None
    valid = (
        stored.status == "succeeded"
        and stored.manifest.run_id == run_id
        and stored.manifest.task_id == task.task_id
        and canonical_json_bytes(stored.manifest.resolved_spec) == canonical_json_bytes(task.resolved_run_spec)
        and bundle_status == "valid"
        and isinstance(contract, Mapping)
        and {"F", "X"}.issubset(contract)
    )
    if not valid:
        raise ValueError("published run identity, status, resolved spec, or required arrays differ")


def _is_deterministic_failure(exc: Exception) -> bool:
    """Failures that the same resolved task would repeat, so retry cannot help (StudyManifest contract, retry policy)."""
    if isinstance(exc, (ConfigurationError, ProblemError)):
        return True
    # The evaluation wrote invalid objectives or constraints (non-finite values or a wrong shape).
    return isinstance(exc, EvaluationError) and str(exc).startswith(_INVALID_EVALUATION_OUTPUT)


def _raise_sites(exc: BaseException, *, frames: int = 3, depth: int = 4) -> str:
    """Where ``exc`` and its causes were raised: exception types, file names, lines and functions.

    No exception text and no directories, so nothing uncontrolled or personal reaches the log.
    """
    sites: list[str] = []
    current: BaseException | None = exc
    while current is not None and len(sites) < depth:
        stack = traceback.extract_tb(current.__traceback__)[-frames:]
        where = " < ".join(f"{Path(frame.filename).name}:{frame.lineno} in {frame.name}" for frame in reversed(stack))
        sites.append(f"{type(current).__name__} at {where or 'an unknown location'}")
        current = current.__cause__ or (None if current.__suppress_context__ else current.__context__)
    return "; caused by ".join(sites)


def _foreign_causes(exc: BaseException) -> list[str]:
    """Types of the non-VAMOS exceptions in the cause or context chain of ``exc``."""
    names: list[str] = []
    seen: set[int] = set()
    current = exc.__cause__ or (None if exc.__suppress_context__ else exc.__context__)
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if not isinstance(current, _VAMOS_ERRORS):
            names.append(type(current).__name__)
        current = current.__cause__ or (None if current.__suppress_context__ else current.__context__)
    return names


def _failure_message(exc: Exception) -> str:
    """The cause to persist: the sanitized text of VAMOS's own errors, only the type of any other exception.

    The text of other exceptions is not controlled by VAMOS and may carry credentials, tokens or personal
    paths, which the StudyManifest contract and AGENTS.md keep out of records and logs; the executing
    process logs where it was raised instead. A VAMOS error raised from such an exception may quote it,
    so only its type, its typed ``field`` and the types of the exceptions it wraps are kept.
    """
    unrecorded = "neither recorded nor logged (not a VAMOS error); the log of the executing process names where it was raised."
    if not isinstance(exc, _VAMOS_ERRORS):
        return f"{type(exc).__name__}; its message is {unrecorded}"
    foreign = _foreign_causes(exc)
    if not foreign:
        return f"{type(exc).__name__}: {sanitized_message(exc)}"
    field = getattr(exc, "field", None)
    where = f" (field {field})" if isinstance(field, str) and field else ""
    return f"{type(exc).__name__}{where}, raised from {', '.join(foreign)}; its message is {unrecorded}"


def _attempt_failure(exc: Exception, objective_began: bool) -> dict[str, Any]:
    retryable = objective_began and not _is_deterministic_failure(exc)
    return {
        "category": "execution" if retryable else "configuration",
        "code": "OBJECTIVE_EXECUTION_FAILED" if objective_began else "RESOLVED_SPEC_RECONSTRUCTION_FAILED",
        "message": _failure_message(exc),
        "retryable": retryable,
        "safe_action": (
            "Correct the transient execution cause, then explicitly retry this task."
            if retryable
            else "Create a new study after correcting the deterministic cause; a retry would repeat it."
        ),
    }


def _failed_outcome(task: PlanTask, objective_began: bool) -> dict[str, Any]:
    problem = task.resolved_run_spec.get("problem")
    config = problem.get("config") if isinstance(problem, Mapping) else {}
    algorithm = task.resolved_run_spec.get("algorithm")
    algorithm_config = algorithm.get("config") if isinstance(algorithm, Mapping) else {}
    result_mode = algorithm_config.get("result_mode", "unspecified") if isinstance(algorithm_config, Mapping) else "unspecified"
    return {
        "evaluations": None,
        "generations": None,
        "runtime_ms": 0.0,
        "termination_reason": "task_execution_error",
        "result_mode": result_mode,
        "interrupted": objective_began,
        "usable_result": False,
        "n_solutions": None,
        "n_objectives": config.get("n_obj") if isinstance(config, Mapping) else None,
        "n_variables": config.get("n_var") if isinstance(config, Mapping) else None,
        "metrics": {},
    }


__all__ = ["ExecutionState", "attach_run_metadata", "commit_task_failure", "publish_success"]
