"""Explicit reconciliation, resume, and bounded retry, in this process or with worker processes."""

from __future__ import annotations

import logging
from collections.abc import Collection
from typing import Literal

from vamos.experiment.artifacts.compatibility import compare_current_environment, environment_differences
from vamos.experiment.artifacts.errors import ReplacedOperatorError
from vamos.experiment.artifacts.persistence import load_run
from vamos.experiment.artifacts.reconstruction import reconstruct_resolved_run
from vamos.experiment.artifacts.reports import CompatibilityReport

from .cancellation import cancel_loaded
from .coordination import clear_cancellation, pending_cancellation
from .errors import (
    ResumeEnvironmentIncompatibilityError,
    RetryLimitError,
    RetryNotAllowedError,
    UnsupportedStudyExecutionStateError,
)
from .journal_sync import Selection
from .loading import reload_study
from .models import AttemptRecord, Study, TaskRecord
from .reconciliation import reconcile_study

_Operation = Literal["resume", "retry"]


def _logger() -> logging.Logger:
    return logging.getLogger(__name__)


def resume_study(snapshot: Study, *, retry_failed: bool = False, workers: int | None = None) -> Study:
    """Reconcile first, then execute pending/interrupted and explicit failures."""
    return _operate(
        snapshot, operation="resume", include_failed=retry_failed, include_pending=True, include_interrupted=True, workers=workers
    )


def retry_study(snapshot: Study, *, failed_only: bool = True, workers: int | None = None) -> Study:
    """Explicitly retry failed tasks, optionally including interrupted tasks."""
    return _operate(
        snapshot,
        operation="retry",
        include_failed=True,
        include_pending=False,
        include_interrupted=not failed_only,
        workers=workers,
    )


def _operate(
    snapshot: Study,
    *,
    operation: _Operation,
    include_failed: bool,
    include_pending: bool,
    include_interrupted: bool,
    workers: int | None,
) -> Study:
    from . import execution
    from .operations import execute_operation

    def select(original: Study, current: Study) -> tuple[Study, Selection] | Study:
        _validate_snapshot(original, current, operation)
        was_running = current.status == "running"
        current = reconcile_study(current)
        if was_running and current.status == "cancelled":
            return current  # The process that ran the study ended before it could honor a cancellation request.
        request = pending_cancellation(current.root, current.manifest.execution_id)
        if request is not None and current.status in {"created", "paused"}:
            cancelled = cancel_loaded(current, code=request.code)
            clear_cancellation(current.root)
            return cancelled
        if request is None:
            clear_cancellation(current.root)  # Only a request that names another, ended execution can remain.
        selected = _select_tasks(
            current,
            operation=operation,
            include_failed=include_failed,
            include_pending=include_pending,
            include_interrupted=include_interrupted,
        )
        if not selected:
            return reload_study(original)
        _verify_resume_environment(current, selected, operation)
        return current, Selection(frozenset(selected), include_failed=include_failed)

    def start(current: Study, _selection: Selection) -> execution._ExecutionState:
        return execution._start_execution(current, parent_execution_id=current.manifest.execution_id)

    return execute_operation(snapshot, operation=operation, workers=workers, select=select, start=start)


def _select_tasks(
    study: Study,
    *,
    operation: _Operation,
    include_failed: bool,
    include_pending: bool,
    include_interrupted: bool,
) -> set[str]:
    """The requested tasks that can run. The others are left as they are, and refused only when none can run."""
    _validate_operation_state(study, operation)
    requested = [
        task
        for task in study.tasks
        if (include_pending and task.state == "pending")
        or (include_failed and task.state == "failed")
        or (include_interrupted and task.state == "interrupted")
    ]
    selected = {task.task_id for task in requested if _can_run(task)}
    if selected:
        left_out = len(requested) - len(selected)
        if left_out:
            _logger().warning(
                "Study %s: %d of the %d tasks to %s cannot run again and stay as they are.",
                study.study_id,
                left_out,
                len(requested),
                operation,
            )
        return selected
    if operation == "retry" and not requested:
        # No failed task: an interrupted one without attempts left is what remains to explain.
        requested = [task for task in study.tasks if task.state == "interrupted"]
    _refuse_tasks(study, requested, operation)
    return set()


def _can_run(task: TaskRecord) -> bool:
    """Whether the task never ran, or its failure or interruption allows another attempt and one is left."""
    return task.state == "pending" or task.retryability.retryable


def _refuse_tasks(study: Study, requested: list[TaskRecord], operation: _Operation) -> None:
    """Raise the reason why none of the requested tasks can run; a retry without any is refused if a task ended."""
    for task in requested:
        if task.retryability.attempts_remaining < 1:
            raise RetryLimitError(
                operation=f"{operation} study task",
                reason="RETRY_LIMIT_REACHED",
                study_id=study.study_id,
                task_id=task.task_id,
                current_state=task.state,
                expected_state="eligible below max_attempts_per_task",
                expected=f"fewer than {study.manifest.max_attempts_per_task} attempts",
                actual=len(task.attempts),
                action="Create a new study for any scientifically changed configuration.",
            )
        if task.state in {"failed", "interrupted"} and not task.retryability.retryable:
            raise RetryNotAllowedError(
                operation=f"{operation} study task",
                reason="NONRETRYABLE_FAILURE",
                study_id=study.study_id,
                task_id=task.task_id,
                current_state=task.state,
                expected_state="retryable failed or interrupted task",
                expected="contract-approved transient execution failure or interruption",
                actual=task.retryability.category,
                action="Create a new study after correcting deterministic configuration or integrity.",
            )
    if operation == "retry":
        terminal = next((task for task in study.tasks if task.state in {"succeeded", "skipped", "cancelled"}), None)
        if terminal is not None:
            raise RetryNotAllowedError(
                operation="retry study task",
                reason="TERMINAL_TASK_NOT_RETRYABLE",
                study_id=study.study_id,
                task_id=terminal.task_id,
                current_state=terminal.state,
                expected_state="failed or interrupted",
                expected="retryable unsuccessful task",
                actual=terminal.state,
                action="Successful, skipped, and cancelled tasks have no force-retry operation in v1.",
            )


def first_run_of_another_environment(study: Study) -> tuple[AttemptRecord, CompatibilityReport] | None:
    """The first run of the study that the current environment would not repeat exactly, if there is one.

    While there is, ``resume`` and ``retry`` refuse the study: its runs would mix two environments.
    """
    # Every earlier run is compared: its backend, and so its evidence, is its own. load_study has just verified
    # every artifact of every run, so a run is read from its manifest only, and the operation reuses one capture.
    for attempt in study.attempts:
        run_id = attempt.run_reference.get("run_id") if attempt.run_reference is not None else None
        if not isinstance(run_id, str):
            continue
        stored = load_run(study.root / "runs" / run_id, verify="manifest", limits=study.run_limits)
        report = compare_current_environment(stored.manifest, stored.environment)
        if report.level != "exact":
            return attempt, report
    return None


def _verify_resume_environment(study: Study, selected: set[str], operation: _Operation) -> None:
    other = first_run_of_another_environment(study)
    if other is not None:
        attempt, report = other
        differences = environment_differences(report)
        raise ResumeEnvironmentIncompatibilityError(
            operation=f"{operation} study",
            reason="RESUME_ENVIRONMENT_INCOMPATIBLE",
            study_id=study.study_id,
            task_id=attempt.task_id,
            current_state=study.status,
            expected_state="exact prior material environment",
            path=f"runs/{(attempt.run_reference or {}).get('run_id')}/environment.json",
            expected={name: then for name, (then, _) in differences.items()},
            actual={name: now for name, (_, now) in differences.items()},
            action="All the runs of a study use one environment. Restore the expected one to run the remaining tasks, "
            "or create a new study for them in the current one; the finished runs stay readable.",
        )
    failure = _first_task_not_rebuilt(study, selected)
    if failure is not None:
        raise _not_rebuilt(
            study,
            *failure,
            operation=operation,
            reason="RESUME_ENVIRONMENT_INCOMPATIBLE",
            action="Restore the recorded supported environment; current defaults are never substituted.",
        ) from failure[1]


def _first_task_not_rebuilt(study: Study, selected: Collection[str] | None = None) -> tuple[str, Exception] | None:
    """The first task, of the selected ones or of all, that this VAMOS cannot rebuild as it was planned, and why.

    It generates the reference vectors of the tasks, which can take long: only for an operation that runs them.
    """
    for plan_task in study.plan.tasks:
        if selected is not None and plan_task.task_id not in selected:
            continue
        try:
            reconstruct_resolved_run(plan_task.resolved_run_spec, root=study.root)
        except Exception as exc:
            return plan_task.task_id, exc
    return None


def verify_new_study(study: Study) -> None:
    """Refuse to start a study with a task that this VAMOS cannot rebuild, before anything is written.

    A created study records neither the version of VAMOS nor the environment, and has no run to compare. A task
    planned by another version can still name what this one does not have: it would fail, and never run again.
    """
    failure = _first_task_not_rebuilt(study)
    if failure is not None:
        raise _not_rebuilt(
            study,
            *failure,
            operation="run",
            reason="RUN_ENVIRONMENT_INCOMPATIBLE",
            action="Run the study with the VAMOS version that created it, or create it again at another path from its "
            "specification. Nothing ran, and the study did not change.",
        ) from failure[1]


def _not_rebuilt(
    study: Study, task_id: str, cause: Exception, *, operation: str, reason: str, action: str
) -> ResumeEnvironmentIncompatibilityError:
    return ResumeEnvironmentIncompatibilityError(
        operation=f"{operation} study",
        reason=reason,
        study_id=study.study_id,
        task_id=task_id,
        current_state=study.status,
        expected_state="supported persisted built-in configuration",
        expected="exact reconstruction from the immutable resolved task",
        actual=type(cause).__name__,
        action=f"{cause.action} Nothing ran, and the study did not change." if isinstance(cause, ReplacedOperatorError) else action,
    )


def _validate_operation_state(study: Study, operation: _Operation) -> None:
    if operation == "resume" and study.status in {"paused", "completed", "completed_with_failures"}:
        return
    if operation == "retry" and study.status in {"paused", "completed", "completed_with_failures"}:
        return
    raise UnsupportedStudyExecutionStateError(
        operation=f"{operation} study",
        reason="INVALID_STATE_TRANSITION",
        study_id=study.study_id,
        current_state=study.status,
        expected_state="paused or completed_with_failures",
        expected="verified recoverable study",
        actual=study.status,
        action="Use run() only for a pristine created study; failed/cancelled studies are terminal.",
    )


def _validate_snapshot(snapshot: Study, current: Study, operation: _Operation) -> None:
    if (snapshot.study_id, snapshot.plan_id) == (current.study_id, current.plan_id):
        return
    raise UnsupportedStudyExecutionStateError(
        operation=f"{operation} study",
        reason="STUDY_IDENTITY_CHANGED",
        study_id=snapshot.study_id,
        current_state=current.status,
        expected_state=snapshot.status,
        expected={"study_id": snapshot.study_id, "plan_id": snapshot.plan_id},
        actual={"study_id": current.study_id, "plan_id": current.plan_id},
        action="Discard the stale handle and inspect the canonical study root.",
    )


__all__ = ["resume_study", "retry_study"]
