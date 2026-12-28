"""One process's ownership of a study operation (run, resume, or retry), in-process or with worker processes."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

from vamos.experiment.artifacts.compatibility import reuse_current_environment

from . import execution
from .cancellation import cancel_loaded
from .coordination import Participant, clear_cancellation, live_workers, pending_cancellation, request_cancellation
from .errors import (
    StudyError,
    StudyInfrastructureError,
    StudyLockedError,
    UnsupportedStudyExecutionStateError,
)
from .execution_errors import active_run_published, enrich_execution_error, state_error
from .failure_policy import complete_running, pause_after_task_failure, record_infrastructure_failure
from .journal_sync import Selection
from .leases import leased_digests, read_lease
from .loading import reload_study
from .models import Study
from .paths import refuse_unwritable_length
from .scheduler import Participation, participate

Operation = Literal["run", "resume", "retry"]
# Select returns the finished study when nothing runs, or the study to start from and the tasks to claim.
Select = Callable[[Study, Study], tuple[Study, Selection] | Study]
Start = Callable[[Study, Selection], execution._ExecutionState]


@dataclass(slots=True)
class _Ownership:
    snapshot: Study
    operation: Operation
    participant: Participant
    state: execution._ExecutionState | None = None
    participation: Participation | None = None


def execute_operation(snapshot: Study, *, operation: Operation, workers: int | None, select: Select, start: Start) -> Study:
    """Own the study for one operation: refuse a concurrent owner, select work, execute it, and finalize."""
    if workers is not None and (isinstance(workers, bool) or not isinstance(workers, int) or workers < 1):
        raise ValueError("workers must be a positive integer or None.")
    root = snapshot.root.resolve(strict=True)
    if snapshot.plan.tasks:
        refuse_unwritable_length(root, operation=operation, study_id=snapshot.study_id)
    if root in execution._ACTIVE_ROOTS:
        raise _reentrancy_error(snapshot, operation)
    execution._ACTIVE_ROOTS[root] = None
    ownership = _Ownership(snapshot, operation, Participant(root))
    try:
        with reuse_current_environment():
            return _execute(ownership, workers, select, start)
    finally:
        ownership.participant.close()
        execution._ACTIVE_ROOTS.pop(root, None)


def _execute(ownership: _Ownership, workers: int | None, select: Select, start: Start) -> Study:
    snapshot = ownership.snapshot
    try:
        with ownership.participant.lock.held():
            _refuse_other_owner(ownership)
            ownership.participant.register()
            current = reload_study(snapshot)
            selected = select(snapshot, current)
            if isinstance(selected, Study):
                return selected
            current, selection = selected
            if workers is None:
                ownership.state = start(current, selection)
                ownership.participation = Participation(ownership.participant, ownership.state, current, selection)
        if workers is None:
            return _run_in_process(ownership)
        from .workers import run_with_workers

        return run_with_workers(ownership, workers, current, selection, start, finalize)
    except KeyboardInterrupt as exc:
        return _cancel_after_interruption(ownership, exc)
    except StudyInfrastructureError as exc:
        if ownership.state is None:
            raise
        enrich_execution_error(exc, snapshot, ownership.state)
        from .workers import RESUMABLE_WORKER_FAILURES

        if exc.reason in RESUMABLE_WORKER_FAILURES:
            raise  # Every worker ended and their tasks were recovered: resume continues the study.
        recorded = _record(ownership, exc)
        if recorded is exc:
            raise
        raise recorded from exc
    except StudyError as exc:
        enrich_execution_error(exc, snapshot, ownership.state)
        raise
    except Exception as exc:
        state = ownership.state
        error = StudyInfrastructureError(
            operation=f"{ownership.operation} study",
            reason="STUDY_EXECUTION_INTERRUPTED",
            study_id=snapshot.study_id,
            task_id=state.active_task_id if state is not None else None,
            attempt_id=state.active_attempt_id if state is not None else None,
            current_state=state.manifest.state if state is not None else snapshot.status,
            expected_state="completed",
            objective_evaluation_began=state.objective_evaluation_began if state is not None else False,
            canonical_run_published=active_run_published(state),
            path=snapshot.root,
            expected="durable study execution or explicit terminal task failure",
            actual=type(exc).__name__,
            action="Load the study to inspect authoritative journal state.",
        )
        if state is None:
            raise error from exc
        raise _record(ownership, error) from exc


def _run_in_process(ownership: _Ownership) -> Study:
    participation = ownership.participation
    if participation is None:
        raise AssertionError("an in-process execution has a participation")
    try:
        participate(participation)
    except KeyboardInterrupt:
        participation.cancel_own("PROCESS_INTERRUPTION")
    return finalize(ownership)


def finalize(ownership: _Ownership) -> Study:
    """Settle ended workers' attempts, then cancel, pause, or complete the execution once no task runs."""
    state = ownership.state
    participation = ownership.participation
    if state is None or participation is None:
        raise AssertionError("finalization follows the start of an execution")
    with ownership.participant.lock.held():
        participation.recover_ended_leases()
        study = reload_study(state)
        if study.status != "running" or study.manifest.execution_id != state.execution_id:
            return study
        participation.reset(study)
        running = [task.task_id for task in study.tasks if task.state == "running"]
        if running:
            raise StudyLockedError(
                operation=f"finalize study {ownership.operation}",
                reason="ACTIVE_LEASE",
                study_id=study.study_id,
                task_id=running[0],
                current_state="running",
                expected_state="no running task",
                expected="every worker of the execution ended",
                actual={"running_tasks": len(running)},
                action="A live worker still holds a task lease; wait for it, then resume the study.",
            )
        request = pending_cancellation(state.root, state.execution_id)
        if request is not None:
            cancelled = cancel_loaded(study, code=request.code)
            clear_cancellation(state.root)
            return cancelled
        if state.manifest.on_error == "fail_fast" and participation.view.failed:
            result = pause_after_task_failure(state, state.tasks[state.task_indexes[participation.view.failed[0]]])
        else:
            result = complete_running(state, execution._execution_phase, reload_study)
        clear_cancellation(state.root)
        return result


def _cancel_after_interruption(ownership: _Ownership, exc: KeyboardInterrupt) -> Study:
    """Ctrl+C outside a task: cancel the study durably, as a cancellation request would."""
    snapshot = ownership.snapshot
    state = ownership.state
    try:
        with ownership.participant.lock.held():
            current = reload_study(snapshot)
            if current.status not in {"created", "running", "paused"}:
                return current  # The operation ended before the interruption took effect.
            if current.status == "running" and current.manifest.execution_id is not None:
                code = request_cancellation(current.root, current.manifest.execution_id, "PROCESS_INTERRUPTION").code
            else:
                code = "PROCESS_INTERRUPTION"
            cancelled = cancel_loaded(current, code=code)
            clear_cancellation(current.root)
            return cancelled
    except Exception as cancellation_error:
        raise StudyInfrastructureError(
            operation=f"cancel interrupted study {'execution' if ownership.operation == 'run' else ownership.operation}",
            reason="CANCELLATION_PUBLICATION_FAILED",
            study_id=snapshot.study_id,
            task_id=state.active_task_id if state is not None else None,
            attempt_id=state.active_attempt_id if state is not None else None,
            current_state=state.manifest.state if state is not None else snapshot.status,
            expected_state="cancelled",
            objective_evaluation_began=state.objective_evaluation_began if state is not None else False,
            canonical_run_published=active_run_published(state),
            path=snapshot.root,
            expected="durable cancellation without a fabricated outcome",
            actual=type(cancellation_error).__name__,
            action="Load the authoritative journal; cancellation could not be published safely.",
        ) from exc


def _record(ownership: _Ownership, error: StudyInfrastructureError) -> StudyInfrastructureError:
    try:
        with ownership.participant.lock.held():
            return record_infrastructure_failure(ownership.snapshot, error)
    except StudyError:
        return error


def _refuse_other_owner(ownership: _Ownership) -> None:
    """A study has one owner process at a time; its worker processes take part in its execution."""
    root = ownership.participant.root
    others = live_workers(root, exclude=ownership.participant.worker_id)
    if not others:
        return
    holders = {lease.worker_id for digest in leased_digests(root) if (lease := read_lease(root, f"sha256:{digest}")) is not None}
    raise StudyLockedError(
        operation=f"{ownership.operation} study",
        reason="ACTIVE_LEASE" if holders.intersection(others) else "ACTIVE_STUDY_OWNER",
        study_id=ownership.snapshot.study_id,
        current_state=ownership.snapshot.status,
        expected_state="no other live process",
        expected="no live worker of another process",
        actual={"live_workers": len(others)},
        action="Another process runs this study. Wait for it to end, or cancel it with `vamos study cancel STUDY_DIR`.",
    )


def _reentrancy_error(snapshot: Study, operation: Operation) -> UnsupportedStudyExecutionStateError:
    if operation == "run":
        return state_error(snapshot, "REENTRANT_STUDY_EXECUTION", snapshot.status)
    return UnsupportedStudyExecutionStateError(
        operation=f"{operation} study",
        reason="ACTIVE_IN_PROCESS_OWNERSHIP",
        study_id=snapshot.study_id,
        current_state=snapshot.status,
        expected_state="no active local mutation",
        expected="one explicit recovery owner in this process",
        actual="root is already active",
        action="Wait for the current in-process operation to end.",
    )


__all__ = ["Operation", "execute_operation", "finalize"]
