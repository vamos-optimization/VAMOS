"""One participant's part in a coordinated execution: claim, run, and commit tasks under the study lock."""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager

from . import leases
from .cancellation import cancel_attempt
from .commits import commit_section
from .coordination import Participant, pending_cancellation, request_cancellation
from .errors import LeaseLostError
from .execution import _claim_task, _execute_and_commit, _ExecutionState
from .indicators import indicator_plan
from .journal_sync import ExecutionView, JournalLagError, Selection, sync_state
from .leases import Lease, LeaseStatus
from .loading import reload_study
from .models import AttemptRecord, PlanTask, Study, TaskRecord

Claim = tuple[int, PlanTask, TaskRecord, AttemptRecord, str]


def _logger() -> logging.Logger:
    return logging.getLogger(__name__)


class Participation:
    """One participant's part in one execution.

    Every claim, outcome, and cancellation happens under the study lock after the participant brings its view
    up to the journal head, so the checkpoints it writes always extend what the other participants wrote.
    """

    def __init__(self, participant: Participant, state: _ExecutionState, study: Study, selection: Selection) -> None:
        self.participant = participant
        self.state = state
        self.plan = study.plan.tasks
        self.selection = selection
        self.view = ExecutionView.from_study(study, state.execution_id)
        self.claims = 0
        self.stopping = False
        self._cursor = 0  # Tasks before it are claimed or unclaimable until a reclaim settles one of them.
        self._keeper_stop = threading.Event()
        state.guard = self.guard
        state.cancel = self.cancel_own

    @contextmanager
    def locked(self) -> Iterator[None]:
        with self.participant.lock.held():
            self.sync()
            yield

    def sync(self) -> None:
        try:
            sync_state(self.state, self.view)
        except JournalLagError:
            # A participant ended between an event and its checkpoints; the journal is authoritative.
            from .reconciliation import _refresh_lagging_checkpoints

            self.reset(_refresh_lagging_checkpoints(reload_study(self.state)))

    def reset(self, study: Study) -> None:
        self.state.manifest = study.manifest
        self.state.tasks[:] = study.tasks
        self.state.event = study.events[-1]
        self.view = ExecutionView.from_study(study, self.state.execution_id)

    @contextmanager
    def guard(self) -> Iterator[None]:
        """Scope of one commit about this participant's attempt: the lock, the journal head, and the lease fence."""
        with self.locked():
            lease = self.state.lease
            if lease is not None:
                leases.verify_lease(self.state.root, lease)
            with commit_section():
                yield
            if lease is not None and self._task(lease.task_id).state != "running":
                if self._task(lease.task_id).state == "failed" and lease.task_id not in self.view.failed:
                    self.view.failed.append(lease.task_id)  # This participant's own failure stops fail-fast claims.
                leases.release_lease(self.state.root, lease)
                self.state.lease = None

    def claim_next(self) -> Claim | str:
        """Claim the claimable task with the lowest task ID, or say why this participant stops."""
        state = self.state
        with self.locked():
            stop = self._settle_then_stop_reason()
            if stop is not None:
                return stop
            leased = leases.leased_digests(state.root)
            while self._cursor < len(self.plan):
                plan_task = self.plan[self._cursor]
                index = state.task_indexes[plan_task.task_id]
                if plan_task.task_id.removeprefix("sha256:") in leased or not self._claimable(state.tasks[index]):
                    self._cursor += 1
                    continue
                task, attempt, run_id = _claim_task(state, index, plan_task, self._grant)
                self.claims += 1
                self._cursor += 1
                return index, plan_task, task, attempt, run_id
            return "exhausted"

    def claimable_count(self) -> int:
        """How many tasks remain claimable now, after recovering the leases of ended workers."""
        with self.locked():
            if self._settle_then_stop_reason() is not None:
                return 0
            leased = leases.leased_digests(self.state.root)
            return sum(
                1
                for plan_task in self.plan
                if plan_task.task_id.removeprefix("sha256:") not in leased
                and self._claimable(self.state.tasks[self.state.task_indexes[plan_task.task_id]])
            )

    def durable_claims(self) -> int:
        """How many claims of this execution the journal records, whichever participant made them."""
        with self.locked():
            return self.view.claims

    def recover_ended_leases(self) -> None:
        """Settle the attempts whose workers ended or whose leases expired."""
        with self.locked():
            self._reclaim_settled()

    def execute(self, claim: Claim) -> bool:
        """Run one claimed task; return whether the participant must stop because of a cancellation."""
        index, plan_task, task, attempt, run_id = claim
        try:
            return _execute_and_commit(self.state, index, task, attempt, plan_task, run_id)
        except LeaseLostError as exc:
            _logger().warning("Study task %s: %s The run of attempt %s stays unreferenced.", exc.task_id, exc.action, exc.attempt_id)
            self.state.lease = None
            return False

    def cancel_own(self, code: str) -> None:
        """Request cancellation of the execution and cancel this participant's open attempt, if it still owns one."""
        state = self.state
        with self.locked():
            if state.manifest.state == "running" and state.manifest.execution_id == state.execution_id:
                code = request_cancellation(state.root, state.execution_id, code).code
            lease = state.lease
            state.lease = None
            if lease is None:
                return
            current = leases.read_lease(state.root, lease.task_id)
            if current is None or current.fence() != lease.fence():
                return
            study = reload_study(state)
            attempt = next(
                (item for item in study.attempts if item.attempt_id == lease.attempt_id and item.status in {"created", "running"}),
                None,
            )
            if attempt is not None:
                cancel_attempt(study, attempt, code=code)
            leases.remove_lease(state.root, lease.task_id)
            self.reset(reload_study(state))

    def start_keeper(self) -> None:
        """Heartbeat the lease of the attempt in progress from a background thread."""
        self._keeper_stop.clear()
        threading.Thread(target=self._keep, name="vamos-study-lease", daemon=True).start()

    def stop_keeper(self) -> None:
        self._keeper_stop.set()

    def _keep(self) -> None:
        next_beat = time.monotonic() + leases.HEARTBEAT_SECONDS
        while not self._keeper_stop.wait(min(1.0, leases.HEARTBEAT_SECONDS)):
            if time.monotonic() < next_beat:
                continue
            next_beat = time.monotonic() + leases.HEARTBEAT_SECONDS
            try:
                with self.participant.lock.held():
                    lease = self.state.lease
                    if lease is not None:
                        self.state.lease = leases.renew_lease(self.state.root, lease)
            except LeaseLostError:
                continue  # The outcome commit reports the lost lease.
            except Exception:  # A missed heartbeat only ages the lease; the next one retries.
                _logger().debug("Cannot renew the study task lease.", exc_info=True)

    def _settle_then_stop_reason(self) -> str | None:
        """Why this participant stops, judged after recovering ended leases: a recovered failure counts for fail_fast."""
        stop = self._stop_reason()
        if stop is not None:
            return stop  # The execution ended, or stops anyway; its owner settles the ended leases.
        self._reclaim_settled()
        return self._stop_reason()

    def _stop_reason(self) -> str | None:
        state = self.state
        if state.manifest.state != "running" or state.manifest.execution_id != state.execution_id:
            return "not_running"
        if pending_cancellation(state.root, state.execution_id) is not None:
            return "cancelled"
        if self.stopping:
            return "stopped"
        if state.manifest.on_error == "fail_fast" and self.view.failed:
            return "failed_fast"
        return None

    def _claimable(self, task: TaskRecord) -> bool:
        if task.task_id not in self.selection.task_ids or task.retryability.attempts_remaining < 1:
            return False
        if task.state == "pending":
            return True
        if task.state == "interrupted":
            return task.retryability.retryable
        return (
            task.state == "failed"
            and self.selection.include_failed
            and task.retryability.retryable
            and task.task_id not in self.view.failed
        )

    def _grant(self, task_id: str, attempt_id: str, claim_epoch: int) -> None:
        self.state.lease = leases.grant_lease(
            self.state.root, task_id, worker_id=self.participant.worker_id, attempt_id=attempt_id, claim_epoch=claim_epoch
        )

    def _task(self, task_id: str) -> TaskRecord:
        return self.state.tasks[self.state.task_indexes[task_id]]

    def _reclaim_settled(self) -> None:
        own = self.state.lease
        for digest in sorted(leases.leased_digests(self.state.root)):
            lease = leases.read_lease(self.state.root, f"sha256:{digest}")
            if lease is None or (own is not None and lease.fence() == own.fence()):
                continue
            status = leases.lease_status(self.state.root, lease)
            if status != "active":
                self._reclaim(lease, status)

    def _reclaim(self, lease: Lease, status: LeaseStatus) -> None:
        """Recover the expected run of an ended or expired lease, or interrupt its attempt, then take the lease."""
        from .reconciliation import _ensure_running_attempt, _reconcile_attempt

        study = reload_study(self.state)
        open_attempts = [item for item in study.attempts if item.task_id == lease.task_id and item.status in {"created", "running"}]
        if not open_attempts or open_attempts[-1].attempt_id != lease.attempt_id:
            leases.remove_lease(self.state.root, lease.task_id)  # The lease outlived its attempt.
            self.reset(study)
            return
        study, attempt = _ensure_running_attempt(study, open_attempts[-1])
        _reconcile_attempt(study, attempt)
        study = reload_study(study)
        leases.append_lease_reclaimed(study, lease, status)
        self.reset(reload_study(study))
        self._cursor = 0  # The settled task may be claimable again.


def participate(participation: Participation) -> str:
    """Claim and run tasks until none is claimable; return why the participant stopped."""
    participation.start_keeper()
    try:
        while True:
            claim = participation.claim_next()
            if isinstance(claim, str):
                return claim
            if participation.execute(claim):
                return "cancelled"
    finally:
        participation.stop_keeper()


def state_from_study(study: Study) -> _ExecutionState:
    """The execution state of a participant that joins the study's current execution."""
    if study.manifest.execution_id is None:
        raise AssertionError("a running study names its execution")
    tasks = list(study.tasks)
    return _ExecutionState(
        study.root,
        study.study_id,
        study.manifest.execution_id,
        study.manifest,
        tasks,
        {task.task_id: index for index, task in enumerate(tasks)},
        study.events[-1],
        limits=study.limits,
        run_limits=study.run_limits,
        indicators=indicator_plan(study),  # A worker computes its runs' indicators as the owner would.
    )


__all__ = ["Claim", "Participation", "participate", "state_from_study"]
