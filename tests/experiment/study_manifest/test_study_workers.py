"""Coordinated execution with real worker processes and from independent processes.

These tests run tiny real optimizations, start real processes, and bound every wait. A test that kills a
process waits until its workers ended, and kills a lingering one by PID, so no process outlives the test.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import vamos
from vamos.experiment.artifacts.models import deep_thaw
from vamos.experiment.study.coordination import live_workers

_VOLATILE_ROW_FIELDS = {
    "study_id",
    "latest_attempt_id",
    "selected_attempt_id",
    "selected_run_id",
    "evidence_run_id",
    "run_manifest_path",
    "runtime_ms",
    "run_manifest_sha256",
}
_WAIT_SECONDS = 600.0


def _spec(seeds: tuple[int, ...], evaluations: int) -> vamos.StudySpec:
    return vamos.StudySpec(problems=["zdt1", "zdt2"], algorithms=["nsgaii"], seeds=seeds, max_evaluations=evaluations, pop_size=20)


def _study_command(*args: str) -> list[str]:
    return [sys.executable, "-m", "vamos.experiment.cli.main", "study", *args]


def _stable_rows(study: vamos.Study) -> list[dict[str, Any]]:
    return [{name: value for name, value in row.as_dict().items() if name not in _VOLATILE_ROW_FIELDS} for row in study.summarize().rows]


def _selected_runs(study: vamos.Study) -> dict[str, Path]:
    runs: dict[str, Path] = {}
    for task in study.tasks:
        attempt = next(item for item in study.attempts if item.attempt_id == task.selected_success_attempt_id)
        assert attempt.run_reference is not None
        runs[task.task_id] = study.root / "runs" / str(attempt.run_reference["run_id"])
    return runs


def _no_coordination_left(root: Path) -> None:
    assert list((root / "coordination" / "leases").glob("*.json")) == []
    assert live_workers(root) == []


def _await_workers_end(root: Path) -> None:
    """Wait until the workers of a killed owner ended; kill any that lingers, by PID, and fail."""
    deadline = time.monotonic() + 120.0
    while live_workers(root) and time.monotonic() < deadline:
        time.sleep(0.2)
    if not live_workers(root):
        return
    psutil = pytest.importorskip("psutil")
    for process in psutil.process_iter(["cmdline"]):
        command = " ".join(process.info.get("cmdline") or [])
        if "vamos.experiment.study.worker" in command and str(root) in command:
            process.kill()
    pytest.fail("worker processes outlived their owner")


def test_workers_produce_the_rows_runs_and_arrays_of_a_sequential_run(tmp_path: Path) -> None:
    spec = _spec((0, 1), 200)
    serial = vamos.create_study(spec, output=tmp_path / "s").run()
    parallel = vamos.create_study(spec, output=tmp_path / "p").run(workers=2)

    assert serial.status == parallel.status == "completed"
    assert (serial.plan_id, [task.task_id for task in serial.tasks]) == (parallel.plan_id, [task.task_id for task in parallel.tasks])
    assert _stable_rows(serial) == _stable_rows(parallel)
    serial_runs = _selected_runs(serial)
    parallel_runs = _selected_runs(parallel)
    for task_id, serial_root in serial_runs.items():
        expected = vamos.load_run(serial_root)
        actual = vamos.load_run(parallel_runs[task_id])
        assert actual.manifest.task_id == expected.manifest.task_id == task_id
        assert actual.manifest.resolved_spec == expected.manifest.resolved_spec
        expected_result = vamos.load_result(serial_root)
        actual_result = vamos.load_result(parallel_runs[task_id])
        np.testing.assert_array_equal(actual_result.F, expected_result.F)
        np.testing.assert_array_equal(actual_result.X, expected_result.X)
    claimed = [event.entity_id for event in parallel.events if event.event_type == "task_claimed"]
    assert claimed == sorted(claimed) and len(claimed) == len(parallel.tasks)
    assert len({event.execution_id for event in parallel.events if event.execution_id is not None}) == 1
    _no_coordination_left(parallel.root)


def test_workers_store_the_indicators_of_a_sequential_run(tmp_path: Path) -> None:
    pytest.importorskip("moocore")
    spec = vamos.StudySpec(
        problems=["zdt1", {"problem": "dtlz2", "n_obj": 3, "label": "dtlz2-3"}],
        algorithms=["nsgaii"],
        seeds=(0,),
        max_evaluations=200,
        pop_size=20,
        indicators=["hv", "igd+"],
    )
    serial = vamos.create_study(spec, output=tmp_path / "s").run()
    parallel = vamos.create_study(spec, output=tmp_path / "p").run(workers=2)

    def stored(study: vamos.Study) -> tuple[dict[str, Any], dict[str, Any]]:
        attempts = {attempt.task_id: deep_thaw(attempt.indicators) for attempt in study.attempts if attempt.status == "succeeded"}
        events = {
            str(event.payload["task_id"]): deep_thaw(event.payload.get("indicators"))
            for event in study.events
            if event.event_type == "attempt_succeeded"
        }
        return attempts, events

    assert serial.status == parallel.status == "completed"
    serial_attempts, serial_events = stored(serial)
    parallel_attempts, parallel_events = stored(parallel)
    assert len(serial_attempts) == 2 and all(record is not None for record in serial_attempts.values())
    assert all(record["hv"]["value"] is not None for record in serial_attempts.values())
    # The worker processes compute the same values from the same fronts, in the event and in the attempt record.
    assert parallel_attempts == serial_attempts == serial_events == parallel_events
    assert _stable_rows(parallel) == _stable_rows(serial)


def test_progress_is_readable_from_another_process_and_a_cancellation_request_stops_a_running_study(tmp_path: Path) -> None:
    root = tmp_path / "study"
    vamos.create_study(_spec(tuple(range(6)), 3000), output=root)
    runner = subprocess.Popen(
        _study_command("run", str(root), "--workers", "2", "--json"),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=os.environ.copy(),
    )
    progress: list[dict[str, Any]] = []
    try:
        deadline = time.monotonic() + _WAIT_SECONDS
        while time.monotonic() < deadline and runner.poll() is None:
            # Data-only reads from this process while the workers write the study.
            report = vamos.load_study(root).inspect().as_dict()
            progress.append(report)
            if report["counts"]["succeeded"] >= 1:
                break
            time.sleep(0.2)
        cancel = subprocess.run(
            _study_command("cancel", str(root), "--json"), capture_output=True, text=True, timeout=_WAIT_SECONDS, env=os.environ.copy()
        )
        output, errors = runner.communicate(timeout=_WAIT_SECONDS)
    finally:
        if runner.poll() is None:
            runner.kill()
            runner.wait()

    requested = json.loads(cancel.stdout)
    assert (cancel.returncode, requested["operation"], requested["status"]) == (0, "cancel", "running"), cancel.stderr
    assert requested["payload"]["cancellation_requested"] is True
    assert runner.returncode == 8, errors
    assert json.loads(output)["status"] == "cancelled"
    succeeded = [report["counts"]["succeeded"] for report in progress]
    assert succeeded == sorted(succeeded) and succeeded[-1] >= 1
    assert {report["state"] for report in progress} <= {"created", "running"}
    study = vamos.load_study(root)
    states = [task.state for task in study.tasks]
    assert study.status == "cancelled"
    assert "succeeded" in states and "cancelled" in states
    assert not {"pending", "running"}.intersection(states)
    cancelled_attempts = [attempt for attempt in study.attempts if attempt.status == "cancelled"]
    assert all(attempt.run_reference is None for attempt in cancelled_attempts)
    assert study.events[-1].reason is not None and study.events[-1].reason["code"] == "USER_CANCELLATION"
    _no_coordination_left(root)
    assert not (root / "coordination" / "cancel.json").exists()


def test_a_killed_owner_leaves_a_study_that_resume_recovers_with_workers(tmp_path: Path) -> None:
    root = tmp_path / "study"
    vamos.create_study(_spec(tuple(range(4)), 3000), output=root)
    runner = subprocess.Popen(
        _study_command("run", str(root), "--workers", "2", "--json"),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        env=os.environ.copy(),
    )
    try:
        deadline = time.monotonic() + _WAIT_SECONDS
        while not list((root / "coordination" / "leases").glob("*.json")) and time.monotonic() < deadline:
            time.sleep(0.05)
        assert list((root / "coordination" / "leases").glob("*.json")), "no worker claimed a task"
    finally:
        runner.kill()  # A forced death: the owner writes nothing more.
        runner.wait()
    _await_workers_end(root)

    crashed = vamos.load_study(root)
    assert crashed.status == "running"
    abandoned = {attempt.task_id for attempt in crashed.attempts if attempt.status in {"created", "running"}}

    resumed = crashed.resume(workers=2)

    assert resumed.status == "completed"
    assert all(task.state == "succeeded" for task in resumed.tasks)
    reclaimed = {event.entity_id for event in resumed.events if event.event_type == "lease_reclaimed"}
    assert abandoned and abandoned <= reclaimed
    _no_coordination_left(root)
