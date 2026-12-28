"""The guarantees of single-host coordinated execution: heartbeats, fencing, the worker bound, and one owner.

Each test exercises one completion criterion of the study-execution roadmap with the real lease, lock and
liveness files; only the optimization itself is replaced by an instant result.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from datetime import UTC, datetime, timedelta, tzinfo
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import vamos
from vamos.experiment.cli.study_command import map_exit_code
from vamos.experiment.optimization_result import OptimizationResult
from vamos.experiment.study.errors import LeaseLostError, StudyLockedError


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


def _leases(root: Path) -> list[Path]:
    directory = root / "coordination" / "leases"
    # A heartbeat writes its renewal to a temporary file of this folder and then renames it.
    return sorted(directory.glob("*.json"))


def _canonical(root: Path) -> dict[str, bytes | None]:
    return {
        path.relative_to(root).as_posix(): path.read_bytes() if path.is_file() else None
        for path in sorted(root.rglob("*"))
        if path.relative_to(root).parts[0] != "coordination"
    }


def _sibling(root: Path) -> str:
    """Another participant of the running execution, in this process: it claims and runs what it may."""
    from vamos.experiment.study.coordination import Participant
    from vamos.experiment.study.journal_sync import Selection
    from vamos.experiment.study.scheduler import Participation, participate, state_from_study

    study = vamos.load_study(root)
    other = Participant(study.root)
    with other.lock.held():
        other.register()
    try:
        selection = Selection(frozenset(task.task_id for task in study.tasks), include_failed=False)
        return participate(Participation(other, state_from_study(study), study, selection))
    finally:
        other.close()


class _Clock(datetime):
    """The clock of the leases, which a test moves forward, so that a machine that stops for a moment ends no lease."""

    ahead = timedelta(0)

    @classmethod
    def now(cls, tz: tzinfo | None = None) -> datetime:  # type: ignore[override]
        return datetime.now(tz) + cls.ahead


def _renewed_after(lease_file: Path, moment: str) -> dict[str, Any]:
    """The lease once a heartbeat has renewed it later than ``moment``."""
    deadline = time.monotonic() + 60.0
    while time.monotonic() < deadline:
        time.sleep(0.05)
        try:
            lease = json.loads(lease_file.read_bytes())
        except OSError:  # Windows refuses to open the file while the heartbeat replaces it.
            continue
        if lease["heartbeat_at"] > moment:
            return dict(lease)
    raise AssertionError("no heartbeat renewed the lease in 60 seconds")


@pytest.mark.parametrize("heartbeat", [True, False], ids=["renewed", "silent"])
def test_a_heartbeat_keeps_a_live_workers_lease_and_a_silent_one_is_reclaimed_after_it_expires(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, heartbeat: bool
) -> None:
    import vamos.experiment.study.execution as execution
    from vamos.experiment.study import leases
    from vamos.experiment.study.scheduler import Participation

    monkeypatch.setattr(leases, "datetime", _Clock)
    monkeypatch.setattr(_Clock, "ahead", timedelta(0))
    monkeypatch.setattr(leases, "HEARTBEAT_SECONDS", 0.2)
    if not heartbeat:
        monkeypatch.setattr(Participation, "start_keeper", lambda self: None)
    root = tmp_path / "study"
    created = vamos.create_study(_spec(), output=root)
    seen: dict[str, Any] = {}

    def execute(reconstructed: Any, *, root: Path) -> OptimizationResult:
        if not seen:
            (lease_file,) = _leases(root)
            seen["granted"] = kept = json.loads(lease_file.read_bytes())
            for _ in range(2):  # The task outlives its lease: only heartbeats keep the lease active.
                _Clock.ahead += timedelta(seconds=0.6 * leases.LEASE_SECONDS)
                if heartbeat:
                    kept = _renewed_after(lease_file, _Clock.now(UTC).isoformat())
            seen["before_sibling"] = kept if heartbeat else json.loads(lease_file.read_bytes())
            seen["sibling"] = _sibling(root)
        return _result(reconstructed)

    monkeypatch.setattr(execution, "_execute_optimization", execute)
    completed = created.run()

    granted, kept = seen["granted"], seen["before_sibling"]
    assert seen["sibling"] == "exhausted"
    assert completed.status == "completed"
    assert all(task.state == "succeeded" for task in completed.tasks)
    reclaimed = [event for event in completed.events if event.event_type == "lease_reclaimed"]
    attempts = [attempt.status for attempt in completed.attempts if attempt.task_id == granted["task_id"]]
    if heartbeat:
        assert kept["token"] == granted["token"]
        assert kept["expires_at"] > granted["expires_at"] and kept["heartbeat_at"] > granted["heartbeat_at"]
        assert reclaimed == []
        assert attempts == ["succeeded"]
    else:
        assert kept == granted
        assert [event.reason["code"] for event in reclaimed if event.reason is not None] == ["LEASE_EXPIRED"]
        assert attempts == ["interrupted", "succeeded"]
    assert _leases(root) == []


def test_a_heartbeat_never_renews_a_lease_another_worker_took_over(tmp_path: Path) -> None:
    from vamos.experiment.study import leases
    from vamos.experiment.study.coordination import Participant

    root = tmp_path / "study"
    task_id = vamos.create_study(_spec(seeds=(0,)), output=root).tasks[0].task_id
    late, current = Participant(root.resolve()), Participant(root.resolve())
    try:
        with late.lock.held():
            late.register()
            current.register()
            stale = leases.grant_lease(late.root, task_id, worker_id=late.worker_id, attempt_id=late.worker_id, claim_epoch=1)
            leases.remove_lease(late.root, task_id)  # Recovery settled the attempt and took the lease over.
            taken = leases.grant_lease(late.root, task_id, worker_id=current.worker_id, attempt_id=current.worker_id, claim_epoch=2)
            stored = leases.lease_path(late.root, task_id).read_bytes()
            with pytest.raises(LeaseLostError) as lost:
                leases.renew_lease(late.root, stale)
            assert leases.lease_path(late.root, task_id).read_bytes() == stored
            assert leases.read_lease(late.root, task_id) == taken
    finally:
        late.close()
        current.close()
    assert (lost.value.reason, map_exit_code("run", lost.value)) == ("LEASE_FENCE_REJECTED", 5)


def test_a_late_workers_failure_is_fenced_once_its_task_was_reclaimed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import vamos.experiment.study.execution as execution

    root = tmp_path / "study"
    created = vamos.create_study(_spec(), output=root)
    late: dict[str, Any] = {}

    def execute(reconstructed: Any, *, root: Path) -> OptimizationResult:
        if late:
            return _result(reconstructed)
        # The worker is alive but silent past its lease: another participant takes the task over.
        (lease_file,) = _leases(root)
        late.update(json.loads(lease_file.read_bytes()))
        lease_file.write_text(json.dumps({**late, "expires_at": "2000-01-01T00:00:00Z"}), encoding="utf-8")
        late["sibling"] = _sibling(root)
        raise RuntimeError("the late worker's run fails after its task was reclaimed")

    monkeypatch.setattr(execution, "_execute_optimization", execute)
    completed = created.run()

    assert late["sibling"] == "exhausted"
    assert completed.status == "completed"
    attempts = [attempt for attempt in completed.attempts if attempt.task_id == late["task_id"]]
    assert [attempt.status for attempt in attempts] == ["interrupted", "succeeded"]
    assert attempts[0].attempt_id == late["attempt_id"]
    # The late failure reached no journal: the reclaim interrupted its attempt first.
    assert "attempt_failed" not in [event.event_type for event in completed.events]
    assert _leases(root) == []


class _RecordingPool:
    """A worker pool that records how many workers each round asks for and runs one in-process worker."""

    sizes: list[int] = []
    rounds: list[str] = []

    def __init__(self, root: Path, _owner: str, count: int) -> None:
        self.root = root
        self.sizes.append(count)
        self.behavior = self.rounds.pop(0)

    def go(self, message: dict[str, Any]) -> None:
        self.message = message

    def wait(self, _on_interrupt: Any) -> list[dict[str, Any]]:
        from vamos.experiment.study.coordination import Participant
        from vamos.experiment.study.journal_sync import Selection
        from vamos.experiment.study.scheduler import Participation, participate, state_from_study

        participant = Participant(self.root)
        with participant.lock.held():
            participant.register()
            study = vamos.load_study(self.root)
        selection = Selection(frozenset(self.message["task_ids"]), bool(self.message["include_failed"]))
        participation = Participation(participant, state_from_study(study), study, selection)
        try:
            if self.behavior == "runs_one_then_dies":
                claim = participation.claim_next()
                assert not isinstance(claim, str)
                participation.execute(claim)
                return [{"event": "exit", "reason": "ended", "claims": 0, "error": None}]
            reason = participate(participation)
            return [{"event": "exit", "reason": reason, "claims": participation.claims, "error": None}]
        finally:
            participant.close()

    def shutdown(self) -> None:
        return None


def _recording_pools(monkeypatch: pytest.MonkeyPatch, rounds: list[str]) -> list[int]:
    import vamos.experiment.study.workers as workers

    sizes: list[int] = []
    monkeypatch.setattr(_RecordingPool, "sizes", sizes)
    monkeypatch.setattr(_RecordingPool, "rounds", list(rounds))
    monkeypatch.setattr(workers, "WorkerPool", _RecordingPool)
    return sizes


def test_each_round_asks_for_at_most_the_workers_requested_and_the_tasks_left(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import vamos.experiment.study.execution as execution

    monkeypatch.setattr(execution, "_execute_optimization", lambda reconstructed, *, root: _result(reconstructed))
    sizes = _recording_pools(monkeypatch, ["runs_one_then_dies", "runs"])

    completed = vamos.create_study(_spec(seeds=(0, 1, 2)), output=tmp_path / "study").run(workers=5)

    assert completed.status == "completed"
    assert sizes == [3, 2]  # Three tasks for five workers, then the two the first round left.
    assert all(task.state == "succeeded" for task in completed.tasks)


@pytest.mark.parametrize("operation", ["resume", "retry"])
def test_workers_retry_failed_tasks_and_keep_their_attempt_history(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, operation: str) -> None:
    import vamos.experiment.study.execution as execution

    calls: list[int] = []

    def fail_second_once(reconstructed: Any, *, root: Path) -> OptimizationResult:
        calls.append(reconstructed.seed)
        if len(calls) == 2:
            raise RuntimeError("transient objective failure")
        return _result(reconstructed)

    monkeypatch.setattr(execution, "_execute_optimization", fail_second_once)
    paused = vamos.create_study(_spec(seeds=(0, 1, 2)), output=tmp_path / "study").run()
    (failed,) = [task for task in paused.tasks if task.state == "failed"]
    sizes = _recording_pools(monkeypatch, ["runs"])

    if operation == "resume":
        completed = paused.resume(retry_failed=True, workers=2)
    else:
        completed = paused.resume().retry(workers=2)

    assert completed.status == "completed"
    assert sizes and max(sizes) <= 2
    lineage = [attempt for attempt in completed.attempts if attempt.task_id == failed.task_id]
    assert [attempt.status for attempt in lineage] == ["failed", "succeeded"]
    assert all(task.state == "succeeded" for task in completed.tasks)


_OWNER = """
import sys
from pathlib import Path
from vamos.experiment.study.coordination import Participant
participant = Participant(Path(sys.argv[1]))
with participant.lock.held():
    participant.register()
print(participant.worker_id, flush=True)
sys.stdin.read()
"""


def test_a_live_owner_in_another_process_is_refused_without_any_canonical_write(tmp_path: Path) -> None:
    root = tmp_path / "study"
    created = vamos.create_study(_spec(), output=root)
    owner = subprocess.Popen(
        [sys.executable, "-c", _OWNER, str(root)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=os.environ.copy()
    )
    try:
        assert owner.stdout is not None and owner.stdout.readline().strip()
        before = _canonical(root)
        refusals = []
        for operation in ("run", "resume"):
            with pytest.raises(StudyLockedError) as refused:
                getattr(vamos.load_study(root), operation)()
            refusals.append((refused.value.reason, map_exit_code(operation, refused.value)))
        assert refusals == [("ACTIVE_STUDY_OWNER", 5), ("ACTIVE_STUDY_OWNER", 5)]
        assert _canonical(root) == before
    finally:
        assert owner.stdin is not None
        owner.stdin.close()
        owner.wait(timeout=60)
    assert created.run().status == "completed"


def test_the_command_line_of_another_process_is_refused_while_this_process_runs_the_study(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import vamos.experiment.study.execution as execution

    root = tmp_path / "study"
    created = vamos.create_study(_spec(), output=root)
    outcomes: list[tuple[str, int, bool, bool]] = []

    def execute(reconstructed: Any, *, root: Path) -> OptimizationResult:
        if not outcomes:
            for command in ("run", "resume"):
                before = _canonical(root)
                finished = subprocess.run(
                    [sys.executable, "-m", "vamos.experiment.cli.main", "study", command, str(root), "--json"],
                    capture_output=True,
                    text=True,
                    env=os.environ.copy(),
                    timeout=300,
                )
                text = finished.stdout + finished.stderr
                outcomes.append((command, finished.returncode, "ACTIVE_LEASE" in text, _canonical(root) == before))
        return _result(reconstructed)

    monkeypatch.setattr(execution, "_execute_optimization", execute)
    completed = created.run()

    assert completed.status == "completed"
    assert outcomes == [("run", 5, True, True), ("resume", 5, True, True)]
