"""Study lock, task leases, fencing, reclaim, and cross-process cancellation within one test process."""

from __future__ import annotations

import getpass
import json
import os
import socket
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

import vamos
from vamos.experiment.cli.study_command import map_exit_code
from vamos.experiment.optimization_result import OptimizationResult
from vamos.experiment.study.errors import (
    LeaseLostError,
    StudyInfrastructureError,
    StudyIntegrityError,
    StudyLockedError,
    TaskAlreadyClaimedError,
    UnsafeStudyPathError,
)
from vamos.experiment.study.models import StudyEvent

_OTHER_WORKER = "11111111-1111-4111-8111-111111111111"


def _spec(*, seeds: tuple[int, ...] = (0, 1)) -> vamos.StudySpec:
    return vamos.StudySpec(problems=["zdt1"], algorithms=["nsgaii"], seeds=seeds, max_evaluations=8, pop_size=4)


def _result(reconstructed: Any) -> OptimizationResult:
    return OptimizationResult(
        {
            "F": np.zeros((1, reconstructed.n_obj), dtype=np.float64),
            "X": np.zeros((1, reconstructed.n_var), dtype=np.float64),
            "evaluations": 8,
            "generations": 2,
        }
    )


def _mock(monkeypatch: pytest.MonkeyPatch) -> None:
    import vamos.experiment.study.execution as execution

    monkeypatch.setattr(execution, "_execute_optimization", lambda reconstructed, *, root: _result(reconstructed))


def _canonical(root: Path) -> dict[str, bytes | None]:
    return {
        path.relative_to(root).as_posix(): path.read_bytes() if path.is_file() else None
        for path in sorted(root.rglob("*"))
        if path.relative_to(root).parts[0] != "coordination"
    }


def _time(text: str) -> datetime:
    return datetime.fromisoformat(text)


def _leases(root: Path) -> list[Path]:
    directory = root / "coordination" / "leases"
    # A heartbeat writes its renewal to a temporary file of this folder and then renames it.
    return sorted(directory.glob("*.json"))


def test_sa_056_sequential_run_leases_each_claim_and_never_holds_the_lock_while_optimizing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import vamos.experiment.study.execution as execution
    from vamos.experiment.study.coordination import StudyLock

    root = tmp_path / "study"
    created = vamos.create_study(_spec(), output=root)
    seen: list[tuple[dict[str, Any], dict[str, Any], float]] = []

    def execute(reconstructed: Any, *, root: Path) -> OptimizationResult:
        started = time.monotonic()
        with StudyLock(root, _OTHER_WORKER).held():  # Optimization never holds the short study lock.
            record = json.loads((root / "coordination" / "study.lock").read_bytes())
        (lease,) = _leases(root)
        seen.append((record, json.loads(lease.read_bytes()), time.monotonic() - started))
        return _result(reconstructed)

    monkeypatch.setattr(execution, "_execute_optimization", execute)
    completed = created.run()

    assert completed.status == "completed"
    assert len(seen) == 2
    record, lease, waited = seen[0]
    assert waited < 10.0
    assert set(record) == {"document_type", "schema_version", "worker_id", "token", "acquired_at", "expires_at"}
    assert record["worker_id"] == _OTHER_WORKER
    assert 25.0 <= (_time(record["expires_at"]) - _time(record["acquired_at"])).total_seconds() <= 35.0
    assert set(lease) == {
        "document_type",
        "schema_version",
        "task_id",
        "worker_id",
        "attempt_id",
        "claim_epoch",
        "token",
        "acquired_at",
        "heartbeat_at",
        "expires_at",
    }
    first_attempt = next(attempt for attempt in completed.attempts if attempt.task_id == lease["task_id"])
    assert (lease["attempt_id"], lease["claim_epoch"]) == (first_attempt.attempt_id, 1)
    assert (_time(lease["expires_at"]) - _time(lease["acquired_at"])).total_seconds() == pytest.approx(300.0, abs=1.0)
    text = json.dumps(lease) + json.dumps(record)
    for private in {socket.gethostname(), getpass.getuser(), str(tmp_path)}:
        assert private not in text
    assert _leases(root) == []
    assert list((root / "coordination" / "workers").iterdir()) == []
    assert all(task.claim_epoch == 1 for task in completed.tasks)
    assert "lease_reclaimed" not in [event.event_type for event in completed.events]


def test_sa_038_another_owner_is_refused_while_a_live_worker_holds_a_lease(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import vamos.experiment.study.execution as execution

    root = tmp_path / "study"
    created = vamos.create_study(_spec(), output=root)
    refusals: list[tuple[str, str, bool, int]] = []

    def execute(reconstructed: Any, *, root: Path) -> OptimizationResult:
        if not refusals:
            resolved = root.resolve()
            execution._ACTIVE_ROOTS.pop(resolved)  # Act as another process, which this process's registry never covers.
            try:
                for operation in ("resume", "run"):
                    before = _canonical(root)
                    with pytest.raises(StudyLockedError) as refused:
                        getattr(vamos.load_study(root), operation)()
                    error = refused.value
                    refusals.append((operation, error.reason, _canonical(root) == before, map_exit_code("resume", error)))
            finally:
                execution._ACTIVE_ROOTS[resolved] = None
        return _result(reconstructed)

    monkeypatch.setattr(execution, "_execute_optimization", execute)
    completed = created.run()

    assert completed.status == "completed"
    assert refusals == [("resume", "ACTIVE_LEASE", True, 5), ("run", "ACTIVE_LEASE", True, 5)]


def test_sa_031_036_an_ended_workers_lease_is_reclaimed_on_resume(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import vamos.experiment.study.execution as execution
    from vamos.experiment.study.coordination import live_workers, worker_alive

    root = tmp_path / "study"
    created = vamos.create_study(_spec(), output=root)
    _mock(monkeypatch)

    def die(phase: str) -> None:
        if phase == "before_objective_evaluation":
            raise SystemExit("injected process death")  # Escapes every handler: nothing is written after it.

    monkeypatch.setattr(execution, "_execution_phase", die)
    with pytest.raises(SystemExit):
        created.run()
    monkeypatch.setattr(execution, "_execution_phase", lambda phase: None)

    crashed = vamos.load_study(root)
    (lease_file,) = _leases(root)
    lease = json.loads(lease_file.read_bytes())
    assert crashed.status == "running"
    assert [attempt.status for attempt in crashed.attempts] == ["running"]
    assert crashed.events[-1].event_type == "attempt_started"
    assert not worker_alive(root, lease["worker_id"])
    assert live_workers(root) == []

    resumed = crashed.resume()

    types = [event.event_type for event in resumed.events]
    reclaimed = resumed.events[types.index("lease_reclaimed")]
    assert types[types.index("lease_reclaimed") - 1] == "attempt_interrupted"
    assert reclaimed.entity_id == lease["task_id"]
    assert reclaimed.reason is not None and reclaimed.reason["code"] == "LEASE_HOLDER_ENDED"
    assert dict(reclaimed.payload) == {"attempt_id": lease["attempt_id"], "claim_epoch": 1, "worker_id": lease["worker_id"]}
    assert resumed.status == "completed"
    task = next(item for item in resumed.tasks if item.task_id == lease["task_id"])
    statuses = [attempt.status for attempt in resumed.attempts if attempt.task_id == task.task_id]
    assert statuses == ["interrupted", "succeeded"]
    assert task.claim_epoch == 2
    assert _leases(root) == []


def test_sa_058_059_expired_lease_is_reclaimed_by_another_worker_and_the_late_worker_cannot_publish(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import vamos.experiment.study.execution as execution
    from vamos.experiment.study.coordination import Participant
    from vamos.experiment.study.journal_sync import Selection
    from vamos.experiment.study.scheduler import Participation, participate, state_from_study

    root = tmp_path / "study"
    created = vamos.create_study(_spec(seeds=(0, 1, 2)), output=root)
    _mock(monkeypatch)
    late: dict[str, Any] = {}

    def phase(name: str) -> None:
        if name != "after_optimization_result_exists" or late:
            return
        # The worker is alive but silent past its lease: another worker of the execution may take the task over.
        (lease_file,) = _leases(root)
        late.update(json.loads(lease_file.read_bytes()))
        lease_file.write_text(json.dumps({**late, "expires_at": "2000-01-01T00:00:00Z"}), encoding="utf-8")
        study = vamos.load_study(root)
        other = Participant(study.root)
        with other.lock.held():
            other.register()
        try:
            selection = Selection(frozenset(task.task_id for task in study.tasks), include_failed=False)
            late["other"] = participate(Participation(other, state_from_study(study), study, selection))
        finally:
            other.close()

    monkeypatch.setattr(execution, "_execution_phase", phase)
    completed = created.run()

    assert late["other"] == "exhausted"
    assert completed.status == "completed"
    reclaimed = next(event for event in completed.events if event.event_type == "lease_reclaimed")
    assert reclaimed.reason is not None and reclaimed.reason["code"] == "LEASE_EXPIRED"
    assert reclaimed.payload["attempt_id"] == late["attempt_id"]
    attempts = [attempt for attempt in completed.attempts if attempt.task_id == late["task_id"]]
    assert [attempt.status for attempt in attempts] == ["interrupted", "succeeded"]
    task = next(item for item in completed.tasks if item.task_id == late["task_id"])
    assert (task.claim_epoch, task.selected_success_attempt_id) == (2, attempts[1].attempt_id)
    referenced = {str(attempt.run_reference["run_id"]) for attempt in completed.attempts if attempt.run_reference is not None}
    published = {path.name for path in (root / "runs").iterdir()}
    # The fenced worker published its run but could not commit it: the run stays unreferenced.
    assert len(published - referenced) == 1
    assert len(referenced) == 3
    assert _leases(root) == []


def test_sa_057_058_active_leases_are_never_granted_twice_and_publication_is_fenced(tmp_path: Path) -> None:
    from vamos.experiment.study import leases
    from vamos.experiment.study.coordination import Participant

    root = tmp_path / "study"
    task_id = vamos.create_study(_spec(seeds=(0,)), output=root).tasks[0].task_id
    holder = Participant(root.resolve())
    with holder.lock.held():
        holder.register()
        lease = leases.grant_lease(holder.root, task_id, worker_id=holder.worker_id, attempt_id=_OTHER_WORKER, claim_epoch=1)
        with pytest.raises(TaskAlreadyClaimedError) as claimed:
            leases.grant_lease(holder.root, task_id, worker_id=_OTHER_WORKER, attempt_id=_OTHER_WORKER, claim_epoch=2)
        leases.verify_lease(holder.root, lease)
        fenced: list[LeaseLostError] = []
        for changed in ({"claim_epoch": 2}, {"token": _OTHER_WORKER}, {"attempt_id": "22222222-2222-4222-8222-222222222222"}):
            with pytest.raises(LeaseLostError) as lost:
                leases.verify_lease(holder.root, leases.Lease(**{**_lease_fields(lease), **changed}))
            fenced.append(lost.value)
    assert (claimed.value.reason, map_exit_code("run", claimed.value)) == ("ACTIVE_LEASE", 5)
    assert {(error.reason, map_exit_code("run", error)) for error in fenced} == {("LEASE_FENCE_REJECTED", 5)}
    assert leases.lease_status(holder.root, lease) == "active"
    holder.close()
    assert leases.lease_status(holder.root, lease) == "ended"
    with holder.lock.held():
        assert leases.grant_lease(holder.root, task_id, worker_id=_OTHER_WORKER, attempt_id=_OTHER_WORKER, claim_epoch=2).claim_epoch == 2


def _lease_fields(lease: Any) -> dict[str, Any]:
    return {name: value for name, value in lease.document().items() if name not in {"document_type", "schema_version"}}


def test_a_cancellation_request_is_durable_when_the_runner_ends_before_honoring_it(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import vamos.experiment.study.execution as execution

    root = tmp_path / "study"
    created = vamos.create_study(_spec(seeds=(0, 1, 2)), output=root)
    observed: list[str] = []

    def execute(_reconstructed: Any, *, root: Path) -> OptimizationResult:
        observed.append(vamos.load_study(root).cancel().status)
        raise SystemExit("the runner ends before it honors the request")

    monkeypatch.setattr(execution, "_execute_optimization", execute)
    with pytest.raises(SystemExit):
        created.run()

    crashed = vamos.load_study(root)
    assert observed == ["running"]
    assert crashed.status == "running"
    assert json.loads((root / "coordination" / "cancel.json").read_bytes())["code"] == "USER_CANCELLATION"

    cancelled = crashed.resume()

    assert cancelled.status == "cancelled"
    assert sorted(task.state for task in cancelled.tasks) == ["cancelled", "cancelled", "interrupted"]
    assert not (root / "coordination" / "cancel.json").exists()
    assert _leases(root) == []


def test_cancel_reconciles_a_running_study_whose_process_ended(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import vamos.experiment.study.execution as execution

    root = tmp_path / "study"
    created = vamos.create_study(_spec(), output=root)

    def terminate(_reconstructed: Any, *, root: Path) -> OptimizationResult:
        raise SystemExit(9)

    monkeypatch.setattr(execution, "_execute_optimization", terminate)
    with pytest.raises(SystemExit):
        created.run()

    cancelled = vamos.load_study(root).cancel()

    assert cancelled.status == "cancelled"
    assert sorted(task.state for task in cancelled.tasks) == ["cancelled", "interrupted"]
    # As in finalization, the cancellation takes precedence over pausing the execution with runnable work.
    assert [event.event_type for event in cancelled.events][-3:] == [
        "attempt_interrupted",
        "lease_reclaimed",
        "study_cancelled",
    ]


def test_study_lock_waiters_never_break_a_live_lock_and_give_up_on_a_holder_that_stopped_renewing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from vamos.experiment.study import coordination

    root = tmp_path / "study"
    root.mkdir()
    holder = coordination.StudyLock(root, _OTHER_WORKER)
    waiter = coordination.StudyLock(root, "22222222-2222-4222-8222-222222222222")
    acquired: list[float] = []
    record = root / "coordination" / "study.lock"

    def wait_for_lock() -> None:
        started = time.monotonic()
        with waiter.held():
            acquired.append(time.monotonic() - started)

    # A waiter never takes a held lock whose record is current; no timing decides this.
    with holder.held():
        thread = threading.Thread(target=wait_for_lock)
        thread.start()
        time.sleep(1.0)
        assert acquired == []
    thread.join(timeout=30)
    assert len(acquired) == 1 and acquired[0] >= 0.9

    # The holder renews its record while it holds the lock, so a live holder's record stays current.
    monkeypatch.setattr(coordination, "_RENEW_SECONDS", 0.05)
    with holder.held():
        first = json.loads(record.read_bytes())["expires_at"]
        deadline = time.monotonic() + 30
        while json.loads(record.read_bytes())["expires_at"] == first and time.monotonic() < deadline:
            time.sleep(0.05)
        assert json.loads(record.read_bytes())["expires_at"] > first

    # A waiter gives up only on a holder that stopped renewing and let its record expire.
    monkeypatch.setattr(coordination, "LOCK_EXPIRY_SECONDS", 0.3)
    monkeypatch.setattr(coordination, "_RENEW_SECONDS", 3600.0)
    stuck = coordination.StudyLock(root, _OTHER_WORKER)
    with stuck.held():
        with pytest.raises(StudyLockedError) as expired:
            with waiter.held():
                pass
    assert expired.value.reason == "STUDY_LOCK_EXPIRED"


_HOLDER = """
import sys, time
from pathlib import Path
from vamos.experiment.study.coordination import Participant
participant = Participant(Path(sys.argv[1]))
lock = participant.lock.held()
lock.__enter__()
participant.register()
print(participant.worker_id, flush=True)
time.sleep(600)
"""


def test_the_system_releases_the_lock_and_liveness_of_a_killed_process(tmp_path: Path) -> None:
    from vamos.experiment.study import coordination

    root = tmp_path / "study"
    root.mkdir()
    holder = subprocess.Popen([sys.executable, "-c", _HOLDER, str(root)], stdout=subprocess.PIPE, text=True, env=os.environ.copy())
    try:
        assert holder.stdout is not None
        worker_id = holder.stdout.readline().strip()
        assert coordination.worker_alive(root, worker_id)
        assert coordination.live_workers(root) == [worker_id]
        descriptor = os.open(root / "coordination" / "study.lock", os.O_RDWR | getattr(os, "O_BINARY", 0))
        try:
            assert not coordination._try_lock(descriptor)
        finally:
            os.close(descriptor)
    finally:
        holder.kill()
        holder.wait(timeout=60)
    deadline = time.monotonic() + 30
    while coordination.worker_alive(root, worker_id) and time.monotonic() < deadline:
        time.sleep(0.05)
    assert not coordination.worker_alive(root, worker_id)
    started = time.monotonic()
    with coordination.StudyLock(root, _OTHER_WORKER).held():
        pass
    assert time.monotonic() - started < 10.0


def test_loading_retries_a_read_that_overlapped_a_commit_but_reports_a_lasting_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import vamos.experiment.study.loading as loading

    _mock(monkeypatch)
    root = vamos.create_study(_spec(seeds=(0,)), output=tmp_path / "study").run().root
    real = loading._load_once
    calls = 0

    def overlapped(*args: Any, **kwargs: Any) -> vamos.Study:
        nonlocal calls
        calls += 1
        if calls == 1:
            manifest = root / "study-manifest.json"
            manifest.write_bytes(manifest.read_bytes())  # A writer replaced the checkpoint during this read.
            os.utime(manifest, ns=(time.time_ns(), time.time_ns() + 1_000_000))
            raise StudyIntegrityError(operation="load study", reason="TEST", expected=None, actual=None, action="none")
        return real(*args, **kwargs)

    monkeypatch.setattr(loading, "_load_once", overlapped)
    assert vamos.load_study(root).status == "completed"
    assert calls == 2

    def broken(*_args: Any, **_kwargs: Any) -> vamos.Study:
        nonlocal calls
        calls += 1
        raise StudyIntegrityError(operation="load study", reason="TEST", expected=None, actual=None, action="none")

    calls = 0
    monkeypatch.setattr(loading, "_load_once", broken)
    with pytest.raises(StudyIntegrityError):
        vamos.load_study(root)
    assert calls == 1


def test_lease_reclaimed_replay_accepts_only_a_settled_attempts_reclaim() -> None:
    from vamos.experiment.study.journal_leases import validate_lease_reclaimed

    attempt = SimpleNamespace(task_id="task", attempt_id="attempt")
    state = SimpleNamespace(
        task_states={"task": "interrupted"},
        attempt_states={"attempt": "interrupted"},
        attempts={"attempt": attempt},
    )

    def event(**changes: Any) -> StudyEvent:
        fields: dict[str, Any] = {
            "sequence": 7,
            "event_id": "33333333-3333-4333-8333-333333333333",
            "event_type": "lease_reclaimed",
            "entity_kind": "task",
            "entity_id": "task",
            "transition_from": "interrupted",
            "transition_to": "interrupted",
            "execution_id": "44444444-4444-4444-8444-444444444444",
            "timestamp": "2026-11-30T00:00:00Z",
            "reason": {"code": "LEASE_HOLDER_ENDED"},
            "payload": {"attempt_id": "attempt", "claim_epoch": 1, "worker_id": _OTHER_WORKER},
            "previous_event_sha256": "0" * 64,
            "document_sha256": "1" * 64,
        }
        return StudyEvent(**{**fields, **changes})

    validate_lease_reclaimed(state, event())
    for invalid in (
        {"transition_to": "running"},
        {"payload": {"attempt_id": "attempt", "claim_epoch": 0, "worker_id": _OTHER_WORKER}},
        {"payload": {"attempt_id": "other", "claim_epoch": 1, "worker_id": _OTHER_WORKER}},
        {"payload": {"attempt_id": "attempt", "claim_epoch": 1, "worker_id": "worker"}},
        {"reason": None},
    ):
        with pytest.raises(StudyIntegrityError, match="INVALID_EVENT_PAYLOAD"):
            validate_lease_reclaimed(state, event(**invalid))
    state.task_states["task"] = "running"
    with pytest.raises(StudyIntegrityError):
        validate_lease_reclaimed(state, event(transition_from="running", transition_to="running"))


@pytest.mark.parametrize("link", ["symbolic_link", "junction"])
def test_sa_066_a_linked_coordination_directory_is_refused_before_any_write(tmp_path: Path, link: str) -> None:
    root = tmp_path / "study"
    outside = tmp_path / "outside"
    outside.mkdir()
    created = vamos.create_study(_spec(seeds=(0,)), output=root)
    try:
        if link == "junction":
            import _winapi  # Windows only; creating a junction needs no administrator rights.

            _winapi.CreateJunction(str(outside), str(root / "coordination"))
        else:
            os.symlink(outside, root / "coordination", target_is_directory=True)
    except (ImportError, OSError, NotImplementedError):
        pytest.skip(f"{link.replace('_', ' ')}s are unavailable")
    before = _canonical(root)

    with pytest.raises(UnsafeStudyPathError):
        created.run()

    assert list(outside.iterdir()) == []
    assert _canonical(root) == before


@pytest.mark.parametrize("method", ["claim_next", "claimable_count"])
def test_a_failure_recovered_from_an_ended_worker_stops_fail_fast_claims(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, method: str
) -> None:
    import vamos.experiment.study.execution as execution
    import vamos.experiment.study.run_publication as run_publication
    from vamos.experiment.study.coordination import Participant
    from vamos.experiment.study.journal_sync import Selection
    from vamos.experiment.study.scheduler import Participation, state_from_study

    root = tmp_path / "study"
    spec = vamos.StudySpec(problems=["zdt1"], algorithms=["nsgaii"], seeds=(0, 1, 2), max_evaluations=8, pop_size=4, on_error="fail_fast")
    created = vamos.create_study(spec, output=root)
    real_reference = run_publication.run_reference

    def fail(_reconstructed: Any, *, root: Path) -> OptimizationResult:
        raise RuntimeError("injected task failure")

    def die_after_failed_publication(stored: Any, *, study_root: Path) -> Any:
        if stored.status == "failed":
            raise SystemExit("injected process death")  # The failed run is published; its failure event is not.
        return real_reference(stored, study_root=study_root)

    monkeypatch.setattr(execution, "_execute_optimization", fail)
    monkeypatch.setattr(run_publication, "run_reference", die_after_failed_publication)
    with pytest.raises(SystemExit):
        created.run()
    monkeypatch.setattr(run_publication, "run_reference", real_reference)
    crashed = vamos.load_study(root)
    (lease_file,) = _leases(root)
    failed_task = json.loads(lease_file.read_bytes())["task_id"]
    assert crashed.status == "running"
    assert [attempt.status for attempt in crashed.attempts] == ["running"]

    # Another participant of the execution recovers that failure; fail_fast must stop it before any other claim.
    other = Participant(crashed.root)
    with other.lock.held():
        other.register()
    try:
        selection = Selection(frozenset(task.task_id for task in crashed.tasks), include_failed=False)
        outcome = getattr(Participation(other, state_from_study(crashed), crashed, selection), method)()
    finally:
        other.close()

    assert outcome == ("failed_fast" if method == "claim_next" else 0)
    study = vamos.load_study(root)
    assert [(attempt.task_id, attempt.status) for attempt in study.attempts] == [(failed_task, "failed")]
    types = [event.event_type for event in study.events]
    assert types.count("task_claimed") == 1
    assert types[-2:] == ["attempt_failed", "lease_reclaimed"]


_ENDED_WITHOUT_REPORT = {"event": "exit", "reason": "ended", "claims": 0, "error": None}


def _in_process_worker(root: Path, message: dict[str, Any], behavior: str) -> dict[str, Any]:
    """One worker of the execution, run in this process: it claims and dies, never claims, or runs every task."""
    from vamos.experiment.study.coordination import Participant
    from vamos.experiment.study.journal_sync import Selection
    from vamos.experiment.study.scheduler import Participation, participate, state_from_study

    participant = Participant(root)
    with participant.lock.held():
        participant.register()
        study = vamos.load_study(root)
    selection = Selection(frozenset(message["task_ids"]), bool(message["include_failed"]))
    participation = Participation(participant, state_from_study(study), study, selection)
    try:
        if behavior == "claims_then_dies":
            assert not isinstance(participation.claim_next(), str)
        if behavior in {"claims_then_dies", "never_claims"}:
            # A killed worker sends no exit report; the owner's pool reports this in its place.
            return dict(_ENDED_WITHOUT_REPORT)
        reason = participate(participation)
        return {"event": "exit", "reason": reason, "claims": participation.claims, "error": None}
    finally:
        participant.close()  # The process ends: the system releases its liveness lock.


def _fake_pools(monkeypatch: pytest.MonkeyPatch, rounds: list[str | BaseException]) -> None:
    """Replace the worker pool: each pool the owner starts is one round of in-process workers."""
    import vamos.experiment.study.workers as workers

    class FakePool:
        def __init__(self, root: Path, _owner: str, _count: int) -> None:
            behavior = rounds.pop(0)
            if isinstance(behavior, BaseException):
                raise behavior
            self.root, self.behavior = root, behavior

        def go(self, message: dict[str, Any]) -> None:
            self.message = message

        def wait(self, _on_interrupt: Any) -> list[dict[str, Any]]:
            return [_in_process_worker(self.root, self.message, self.behavior)]

        def shutdown(self) -> None:
            return None

    monkeypatch.setattr(workers, "WorkerPool", FakePool)


def test_a_worker_killed_after_its_claim_is_replaced_and_its_task_runs_again(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _mock(monkeypatch)
    _fake_pools(monkeypatch, ["claims_then_dies", "runs"])

    completed = vamos.create_study(_spec(seeds=(0, 1, 2)), output=tmp_path / "study").run(workers=1)

    assert completed.status == "completed"
    (reclaimed,) = [event for event in completed.events if event.event_type == "lease_reclaimed"]
    assert reclaimed.reason is not None and reclaimed.reason["code"] == "LEASE_HOLDER_ENDED"
    statuses = [attempt.status for attempt in completed.attempts if attempt.task_id == reclaimed.entity_id]
    assert statuses == ["interrupted", "succeeded"]
    assert all(task.state == "succeeded" for task in completed.tasks)
    assert _leases(completed.root) == []


@pytest.mark.parametrize("case", ["no_progress", "replacement_start_failure"])
def test_workers_that_cannot_go_on_leave_the_study_resumable(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str) -> None:
    from vamos.experiment.study.workers import _start_failure

    _mock(monkeypatch)
    rounds: list[str | BaseException] = ["never_claims"] if case == "no_progress" else ["claims_then_dies", _start_failure("exit code 1")]
    _fake_pools(monkeypatch, rounds)
    root = tmp_path / "study"
    created = vamos.create_study(_spec(seeds=(0, 1, 2)), output=root)

    with pytest.raises(StudyInfrastructureError) as raised:
        created.run(workers=1)

    assert raised.value.reason == ("WORKER_NO_PROGRESS" if case == "no_progress" else "WORKER_START_FAILED")
    assert map_exit_code("run", raised.value) == 7
    stopped = vamos.load_study(root)
    assert stopped.status == "running"
    assert "study_failed" not in [event.event_type for event in stopped.events]
    resumed = stopped.resume()
    assert resumed.status == "completed"
    assert all(task.state == "succeeded" for task in resumed.tasks)


@pytest.mark.parametrize(
    ("outcome", "on_error"),
    [("succeeded", "fail_fast"), ("failed", "continue"), ("failed", "fail_fast")],
    ids=["completed", "completed_with_failures", "paused_by_fail_fast"],
)
@pytest.mark.parametrize("operation", ["resume", "cancel"])
def test_cancellation_takes_precedence_when_reconciliation_settles_the_last_task(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, operation: str, outcome: str, on_error: str
) -> None:
    """The owner dies after publishing the last task's run, before it finalizes; the study must not complete.

    With ``resume``, a cancellation request was recorded before the death; with ``cancel``, the user asks after it.
    Normal finalization gives a cancellation precedence over completing or pausing the execution, and so must
    reconciliation; the ids name what reconciliation did instead.
    """
    import vamos.experiment.study.execution as execution
    import vamos.experiment.study.run_publication as run_publication

    root = tmp_path / "study"
    spec = vamos.StudySpec(problems=["zdt1"], algorithms=["nsgaii"], seeds=(0, 1), max_evaluations=8, pop_size=4, on_error=on_error)
    created = vamos.create_study(spec, output=root)
    real_reference = run_publication.run_reference
    optimizations: list[int] = []
    publications: list[str] = []

    def die(request: bool) -> None:
        if request:
            assert vamos.load_study(root).cancel().status == "running"  # The owner lives: a request is recorded.
        raise SystemExit("injected process death")

    def execute(reconstructed: Any, *, root: Path) -> OptimizationResult:
        optimizations.append(1)
        if outcome == "failed" and len(optimizations) == 2:
            raise RuntimeError("injected task failure")  # Tasks run in task-ID order: this is the last one.
        return _result(reconstructed)

    def phase(observed: str) -> None:
        if observed == "after_canonical_run_publication":
            publications.append(observed)
            if outcome == "succeeded" and len(publications) == 2:
                die(operation == "resume")

    def reference(stored: Any, *, study_root: Path) -> Any:
        if stored.status == "failed":
            die(operation == "resume")  # The failed run is published; its failure event is not.
        return real_reference(stored, study_root=study_root)

    monkeypatch.setattr(execution, "_execute_optimization", execute)
    monkeypatch.setattr(execution, "_execution_phase", phase)
    monkeypatch.setattr(run_publication, "run_reference", reference)
    with pytest.raises(SystemExit):
        created.run()
    monkeypatch.setattr(execution, "_execution_phase", lambda observed: None)
    monkeypatch.setattr(run_publication, "run_reference", real_reference)
    crashed = vamos.load_study(root)
    assert crashed.status == "running"
    assert [attempt.status for attempt in crashed.attempts] == ["succeeded", "running"]
    assert (root / "coordination" / "cancel.json").exists() is (operation == "resume")

    settled = crashed.resume() if operation == "resume" else crashed.cancel()

    assert settled.status == "cancelled"
    assert [task.state for task in settled.tasks] == ["succeeded", outcome]  # The recovered run is kept.
    last = settled.attempts[-1]
    assert last.status == outcome and last.run_reference is not None
    types = [event.event_type for event in settled.events]
    assert "study_completed" not in types
    assert types[-3:] == [f"attempt_{outcome}", "lease_reclaimed", "study_cancelled"]
    assert settled.events[-1].reason is not None and settled.events[-1].reason["code"] == "USER_CANCELLATION"
    assert not (root / "coordination" / "cancel.json").exists()
    assert _leases(root) == []


def test_a_worker_records_the_indicators_of_a_run_without_solutions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A worker computes indicators through the owner's function, so a run without solutions gets HV 0."""
    pytest.importorskip("moocore")
    import vamos.experiment.study.execution as execution
    from vamos.experiment.artifacts.models import deep_thaw

    def without_solutions(reconstructed: Any, *, root: Path) -> OptimizationResult:
        return OptimizationResult(
            {
                "F": np.zeros((0, reconstructed.n_obj)),
                "X": np.zeros((0, reconstructed.n_var)),
                "G": np.zeros((0, 1)),
                "evaluations": 8,
                "generations": 2,
            }
        )

    monkeypatch.setattr(execution, "_execute_optimization", without_solutions)
    _fake_pools(monkeypatch, ["runs"])
    spec = vamos.StudySpec(problems=["zdt1"], algorithms=["nsgaii"], seeds=(0,), max_evaluations=8, pop_size=4, indicators=["hv", "igd+"])

    completed = vamos.create_study(spec, output=tmp_path / "study").run(workers=1)

    assert completed.status == "completed"
    (attempt,) = completed.attempts
    expected = {"hv": {"value": 0.0, "reason": None}, "igd_plus": {"value": None, "reason": "NO_FEASIBLE_SOLUTION"}}
    assert deep_thaw(attempt.indicators) == expected
    (succeeded,) = [event for event in completed.events if event.event_type == "attempt_succeeded"]
    assert deep_thaw(succeeded.payload["indicators"]) == expected
