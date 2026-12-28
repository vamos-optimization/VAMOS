from __future__ import annotations

import csv
import json
import os
import signal
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import vamos
from vamos.experiment.cli.study import study_main
from vamos.experiment.cli.study_command import StudyCommandRequest, execute_study_command, map_exit_code
from vamos.experiment.optimization_result import OptimizationResult
from vamos.experiment.study.errors import (
    InvalidStudySpecError,
    LeaseLostError,
    MalformedStudyError,
    StudyInfrastructureError,
    StudyLockedError,
    StudyOutputCollisionError,
    TaskAlreadyClaimedError,
    UnsupportedStudyExecutionStateError,
)


def _run(*args: str) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    return subprocess.run(
        [sys.executable, "-m", "vamos.experiment.cli.main", "study", *args],
        capture_output=True,
        text=True,
        timeout=120,
        env=env,
    )


def _canonical(root: Path) -> dict[str, bytes | None]:
    # The canonical tree; operational coordination files record each acquisition of the study lock.
    return {path: content for path, content in _tree(root).items() if not path.startswith("coordination")}


def _write_spec(path: Path, *, seeds: list[int] | None = None, empty: bool = False) -> None:
    value: dict[str, object] = {
        "problems": [] if empty else ["zdt1"],
        "algorithms": [] if empty else ["nsgaii"],
        "seeds": [] if empty else (seeds or [0]),
        "max_evaluations": 8,
        "pop_size": 4,
    }
    path.write_text(json.dumps(value), encoding="utf-8")


def _tree(root: Path) -> dict[str, bytes | None]:
    return {item.relative_to(root).as_posix(): item.read_bytes() if item.is_file() else None for item in sorted(root.rglob("*"))}


def _result(reconstructed: Any) -> OptimizationResult:
    return OptimizationResult(
        {
            "F": np.full((1, reconstructed.n_obj), reconstructed.seed, dtype=np.float64),
            "X": np.full((1, reconstructed.n_var), reconstructed.seed, dtype=np.float64),
            "evaluations": 8,
            "generations": 2,
            "metrics": {"score": float(reconstructed.seed)},
        }
    )


@pytest.mark.parametrize("command", ["plan", "create", "run", "inspect", "resume", "retry", "cancel", "summarize"])
def test_every_study_command_has_side_effect_free_help(tmp_path: Path, command: str) -> None:
    before = set(tmp_path.iterdir())
    proc = _run(command, "--help")
    assert proc.returncode == 0
    assert f"vamos study {command}" in proc.stdout
    assert "--json" in proc.stdout
    assert set(tmp_path.iterdir()) == before


def test_sa_069_plan_create_and_inspect_share_identity_and_one_envelope(tmp_path: Path) -> None:
    config = tmp_path / "study.json"
    root = tmp_path / "study"
    _write_spec(config)

    planned = _run("plan", str(config), "--output", str(root), "--json")
    created = _run("create", str(config), "--output", str(root), "--json")
    before = _tree(root)
    inspected = _run("inspect", str(root), "--json")

    assert planned.returncode == created.returncode == inspected.returncode == 0
    envelopes = [json.loads(item.stdout) for item in (planned, created, inspected)]
    assert {item["document_type"] for item in envelopes} == {"vamos.study-command-result"}
    assert {item["schema_version"] for item in envelopes} == {"1.0.0"}
    assert envelopes[0]["plan_id"] == envelopes[1]["plan_id"] == envelopes[2]["plan_id"]
    assert envelopes[1]["study_id"] == envelopes[2]["study_id"]
    assert envelopes[1]["changed"] is True
    assert envelopes[1]["payload"]["execution_began"] is False
    assert envelopes[2]["changed"] is False
    assert envelopes[2]["payload"]["report"] == vamos.load_study(root).inspect().as_dict()
    assert envelopes[0]["payload"]["output"]["requested_path"] == root.name
    assert str(root) not in planned.stdout
    assert _tree(root) == before
    assert all(item.stdout.count("\n") == 1 for item in (planned, created, inspected))
    assert "One process owns a study at a time" in created.stderr
    assert planned.stderr.count("Warning:") == 2
    assert inspected.stderr == ""


def test_human_create_and_inspect_disclose_single_owner_without_traceback(tmp_path: Path) -> None:
    config = tmp_path / "study.json"
    root = tmp_path / "study"
    _write_spec(config)

    created = _run("create", str(config), "--output", str(root))
    inspected = _run("inspect", str(root))

    assert created.returncode == inspected.returncode == 0
    assert "Study create: created" in created.stdout
    assert "Canonical state changed: yes" in created.stdout
    assert "One process owns a study at a time" in created.stderr
    assert "Study inspect: created" in inspected.stdout
    assert "Traceback" not in created.stderr + inspected.stderr


def test_successful_run_and_read_only_summary_human_and_json(tmp_path: Path) -> None:
    config = tmp_path / "study.json"
    first = tmp_path / "first"
    second = tmp_path / "second"
    _write_spec(config)
    assert _run("create", str(config), "--output", str(first), "--json").returncode == 0
    assert _run("create", str(config), "--output", str(second), "--json").returncode == 0

    human = _run("run", str(first))
    machine = _run("run", str(second), "--json")
    before = _tree(second)
    summary = _run("summarize", str(second), "--json")

    assert human.returncode == machine.returncode == summary.returncode == 0
    assert "Study run: completed" in human.stdout
    assert "Execution began: yes" in human.stdout
    run_result = json.loads(machine.stdout)
    assert run_result["status"] == "completed"
    assert run_result["changed"] is True
    assert run_result["payload"]["execution_began"] is True
    summary_result = json.loads(summary.stdout)
    assert summary_result["operation"] == "summarize"
    assert summary_result["changed"] is False
    assert len(summary_result["payload"]["summary"]["rows"]) == 1
    assert summary_result["payload"]["summary"] == vamos.load_study(second).summarize().as_dict()
    assert _tree(second) == before


def test_summary_json_and_csv_are_explicit_atomic_traceable_and_collision_safe(tmp_path: Path) -> None:
    config = tmp_path / "study.json"
    root = tmp_path / "study"
    json_output = tmp_path / "summary.json"
    csv_output = tmp_path / "summary.csv"
    _write_spec(config)
    assert _run("create", str(config), "--output", str(root), "--json").returncode == 0
    canonical_before = _tree(root)

    json_proc = _run("summarize", str(root), "--format", "json", "--output", str(json_output), "--json")
    csv_proc = _run("summarize", str(root), "--format", "csv", "--output", str(csv_output), "--json")
    collision = _run("summarize", str(root), "--format", "json", "--output", str(json_output), "--json")

    assert json_proc.returncode == csv_proc.returncode == 0
    assert collision.returncode == 5
    summary = json.loads(json_output.read_text(encoding="utf-8"))
    assert summary["document_type"] == "vamos.study-summary"
    assert summary["derived"] is True
    assert summary["canonical_authority"] is False
    assert summary["study_id"] == vamos.load_study(root).study_id
    with csv_output.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 1
    assert rows[0]["study_id"] == summary["study_id"]
    assert rows[0]["plan_id"] == summary["plan_id"]
    assert rows[0]["event_head_sha256"] == summary["event_head"]["sha256"]
    assert rows[0]["derived"] == "True"
    assert rows[0]["canonical_authority"] == "False"
    assert json.loads(collision.stdout)["errors"][0]["reason"] == "OUTPUT_COLLISION"
    assert _tree(root) == canonical_before

    first_bytes = json_output.read_bytes()
    json_output.unlink()
    regenerated = _run("summarize", str(root), "--format", "json", "--output", str(json_output), "--json")
    assert regenerated.returncode == 0
    assert json_output.read_bytes() == first_bytes

    unsafe = _run("summarize", str(root), "--output", str(root / "not-derived.json"), "--json")
    assert unsafe.returncode == 3
    assert json.loads(unsafe.stdout)["errors"][0]["reason"] == "UNSAFE_SUMMARY_DESTINATION"
    assert not (root / "not-derived.json").exists()


def test_empty_run_resume_and_retry_use_current_services(tmp_path: Path) -> None:
    config = tmp_path / "study.json"
    root = tmp_path / "study"
    _write_spec(config, empty=True)
    assert _run("create", str(config), "--output", str(root), "--json").returncode == 0

    completed = _run("run", str(root), "--json")
    resumed = _run("resume", str(root), "--json")
    retried = _run("retry", str(root), "--failed", "--json")

    assert completed.returncode == resumed.returncode == retried.returncode == 0
    assert json.loads(completed.stdout)["status"] == "completed"
    assert json.loads(resumed.stdout)["changed"] is False
    assert json.loads(retried.stdout)["changed"] is False


@pytest.mark.parametrize("value", ["0", "-1", "two"])
def test_workers_option_takes_a_positive_integer_before_anything_is_read(tmp_path: Path, value: str) -> None:
    proc = _run("run", str(tmp_path / "missing"), "--workers", value, "--json")

    assert proc.returncode == 2
    assert "--workers" in proc.stderr and "positive integer" in proc.stderr
    assert list(tmp_path.iterdir()) == []


def test_workers_reach_the_service_and_the_payload(tmp_path: Path) -> None:
    config = tmp_path / "study.json"
    root = tmp_path / "study"
    _write_spec(config, empty=True)
    assert _run("create", str(config), "--output", str(root), "--json").returncode == 0

    completed = _run("run", str(root), "--workers", "2", "--json")
    resumed = _run("resume", str(root), "--workers", "3", "--json")
    default = _run("retry", str(root), "--failed", "--json")

    assert completed.returncode == resumed.returncode == default.returncode == 0, completed.stderr
    assert json.loads(completed.stdout)["status"] == "completed"
    assert [json.loads(item.stdout)["payload"]["workers"] for item in (completed, resumed, default)] == [2, 3, None]


def test_cancel_cancels_an_idle_study_and_refuses_a_terminal_one(tmp_path: Path) -> None:
    config = tmp_path / "study.json"
    root = tmp_path / "study"
    _write_spec(config, seeds=[0, 1])
    assert _run("create", str(config), "--output", str(root), "--json").returncode == 0

    cancelled = _run("cancel", str(root), "--json")
    human = _run("cancel", str(root))
    again = _run("cancel", str(root), "--json")

    envelope = json.loads(cancelled.stdout)
    assert (cancelled.returncode, envelope["operation"], envelope["status"], envelope["changed"]) == (8, "cancel", "cancelled", True)
    assert envelope["payload"]["cancellation_requested"] is False
    assert envelope["payload"]["single_owner"] is False
    assert cancelled.stderr == ""
    assert [task.state for task in vamos.load_study(root).tasks] == ["cancelled", "cancelled"]
    assert human.returncode == 4
    assert "Error [study_execution_state]: UNSUPPORTED_STUDY_CANCELLATION_STATE" in human.stderr
    assert "Traceback" not in human.stderr
    assert again.returncode == 4
    assert json.loads(again.stdout)["errors"][0]["reason"] == "UNSUPPORTED_STUDY_CANCELLATION_STATE"


def test_cancel_of_a_running_study_records_a_request_that_the_running_command_honors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import vamos.experiment.study.execution as execution

    root = tmp_path / "study"
    vamos.create_study(
        vamos.StudySpec(problems=["zdt1"], algorithms=["nsgaii"], seeds=[0, 1, 2], max_evaluations=8, pop_size=4),
        output=root,
    )
    requests: list[Any] = []

    def execute(reconstructed: Any, *, root: Path) -> OptimizationResult:
        if not requests:
            requests.append(execute_study_command(StudyCommandRequest(operation="cancel", study_dir=root, json_output=True)))
        return _result(reconstructed)

    monkeypatch.setattr(execution, "_execute_optimization", execute)
    ran = execute_study_command(StudyCommandRequest(operation="run", study_dir=root, json_output=True))

    (requested,) = requests
    assert (requested.exit_code, requested.status, requested.changed) == (0, "running", False)
    assert requested.payload["cancellation_requested"] is True
    assert (ran.exit_code, ran.status) == (8, "cancelled")
    study = vamos.load_study(root)
    # As with Ctrl+C, the attempt in progress is cancelled without a run, and the unclaimed tasks with it.
    assert [task.state for task in study.tasks] == ["cancelled", "cancelled", "cancelled"]
    assert [(attempt.status, attempt.run_reference) for attempt in study.attempts] == [("cancelled", None)]
    assert study.events[-1].reason is not None and study.events[-1].reason["code"] == "USER_CANCELLATION"
    assert not (root / "coordination" / "cancel.json").exists()


class _ProcessEnded(BaseException):
    """Stops a run as a killed process does: nothing records that it ended."""


def test_inspect_names_resume_when_the_process_of_a_running_study_ended(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import vamos.experiment.study.execution as execution

    root = tmp_path / "study"
    study = vamos.create_study(
        vamos.StudySpec(problems=["zdt1"], algorithms=["nsgaii"], seeds=[0, 1], max_evaluations=8, pop_size=4),
        output=root,
    )

    def killed(_reconstructed: Any, *, root: Path) -> OptimizationResult:
        raise _ProcessEnded

    with monkeypatch.context() as patch:
        patch.setattr(execution, "_execute_optimization", killed)
        with pytest.raises(_ProcessEnded):
            study.run()

    study_main(["inspect", str(root)])
    (step,) = [line for line in capsys.readouterr().out.splitlines() if line.startswith("Next: ")]
    # A process that still runs the study looks the same, so the command names both cases.
    assert step == "Next: wait for the process that runs the study; if it has ended, run vamos study resume STUDY_DIR"

    inspected = execute_study_command(StudyCommandRequest(operation="inspect", study_dir=root, json_output=True))
    assert inspected.payload["report"]["next_actions"] == ("wait_for_current_owner_or_resume_after_interruption",)

    study_main(["resume", str(root)])
    assert vamos.load_study(root).status == "completed"


def test_inspect_does_not_name_a_resume_that_the_environment_would_refuse(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import vamos.experiment.study.execution as execution

    study = vamos.create_study(
        vamos.StudySpec(problems=["zdt1"], algorithms=["nsgaii"], seeds=[0, 1], max_evaluations=8, pop_size=4),
        output=tmp_path / "study",
    )
    run_task, tasks = execution._execute_optimization, []

    def killed_in_the_second_task(reconstructed: Any, *, root: Path) -> OptimizationResult:
        tasks.append(reconstructed)
        if len(tasks) == 2:
            raise _ProcessEnded
        return run_task(reconstructed, root=root)

    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    monkeypatch.setattr(execution, "_execute_optimization", killed_in_the_second_task)
    with pytest.raises(_ProcessEnded):
        study.run()

    monkeypatch.setenv("OMP_NUM_THREADS", "4")
    result = execute_study_command(StudyCommandRequest(operation="inspect", study_dir=study.root))

    assert result.status == "running"
    assert result.next_actions == ("wait for the process that runs the study; if it has ended, run vamos study resume STUDY_DIR",)
    assert result.text_next_actions is not None
    (step,) = result.text_next_actions
    assert step.startswith("wait for the process that runs the study; if it has ended, restore the environment of the earlier runs")
    assert "OMP_NUM_THREADS (1 in the run, 4 now)" in result.text_warnings[0]


def test_a_second_owner_is_refused_with_exit_five_and_no_canonical_write(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import vamos.experiment.study.execution as execution

    root = tmp_path / "study"
    vamos.create_study(
        vamos.StudySpec(problems=["zdt1"], algorithms=["nsgaii"], seeds=[0, 1], max_evaluations=8, pop_size=4),
        output=root,
    )
    refused: list[tuple[Any, bool]] = []

    def execute(reconstructed: Any, *, root: Path) -> OptimizationResult:
        if not refused:
            resolved = root.resolve()
            execution._ACTIVE_ROOTS.pop(resolved)  # Act as another process, which this process's registry never covers.
            try:
                before = _canonical(root)
                result = execute_study_command(StudyCommandRequest(operation="resume", study_dir=root, json_output=True))
                refused.append((result, _canonical(root) == before))
            finally:
                execution._ACTIVE_ROOTS[resolved] = None
        return _result(reconstructed)

    monkeypatch.setattr(execution, "_execute_optimization", execute)
    ran = execute_study_command(StudyCommandRequest(operation="run", study_dir=root, json_output=True))

    ((result, unchanged),) = refused
    assert (result.exit_code, result.status, result.changed) == (5, "error", False)
    assert result.errors[0]["reason"] == "ACTIVE_LEASE"
    assert unchanged
    assert (ran.exit_code, ran.status) == (0, "completed")


def test_cli_run_ctrl_c_uses_durable_graceful_cancellation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import vamos.experiment.study.execution as execution

    root = tmp_path / "study"
    vamos.create_study(
        vamos.StudySpec(problems=["zdt1"], algorithms=["nsgaii"], seeds=[0], max_evaluations=8, pop_size=4),
        output=root,
    )

    def interrupt(_reconstructed: Any, *, root: Path) -> OptimizationResult:
        raise KeyboardInterrupt

    monkeypatch.setattr(execution, "_execute_optimization", interrupt)
    result = execute_study_command(StudyCommandRequest(operation="run", study_dir=root, json_output=True))

    assert result.exit_code == 8
    assert result.status == "cancelled"
    assert result.changed is True
    assert result.payload["execution_began"] is True
    assert vamos.load_study(root).status == "cancelled"


def test_cli_run_ctrl_c_between_an_event_and_its_checkpoint_still_cancels(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import vamos.experiment.study.execution as execution

    root = tmp_path / "study"
    vamos.create_study(
        vamos.StudySpec(problems=["zdt1"], algorithms=["nsgaii"], seeds=[0], max_evaluations=8, pop_size=4),
        output=root,
    )
    publish = execution.append_event

    def publish_then_ctrl_c(*args: Any, **kwargs: Any) -> Any:
        event = publish(*args, **kwargs)
        if kwargs["event_type"] == "execution_started":
            # Python runs the SIGINT handler when Ctrl+C arrives. Here it arrives once the
            # journal says "running" and before the root checkpoint records that event.
            handler = signal.getsignal(signal.SIGINT)
            assert callable(handler)
            handler(signal.SIGINT, None)
        return event

    monkeypatch.setattr(execution, "_execute_optimization", lambda reconstructed, *, root: _result(reconstructed))
    monkeypatch.setattr(execution, "append_event", publish_then_ctrl_c)
    result = execute_study_command(StudyCommandRequest(operation="run", study_dir=root, json_output=True))

    assert result.status == "cancelled", result.errors
    assert result.exit_code == 8
    cancelled = vamos.load_study(root)
    assert cancelled.status == "cancelled"
    assert [event.event_type for event in cancelled.events] == ["study_created", "execution_started", "study_cancelled"]


def test_interrupted_study_message_does_not_promise_resume(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import vamos.experiment.cli.study_command as study_command
    import vamos.experiment.study.execution as execution

    root = tmp_path / "study"
    vamos.create_study(
        vamos.StudySpec(problems=["zdt1"], algorithms=["nsgaii"], seeds=[0], max_evaluations=8, pop_size=4),
        output=root,
    )

    def interrupt(_reconstructed: Any, *, root: Path) -> OptimizationResult:
        raise KeyboardInterrupt

    monkeypatch.setattr(execution, "_execute_optimization", interrupt)
    cancelled = execute_study_command(StudyCommandRequest(operation="run", study_dir=root))

    assert cancelled.status == "cancelled"
    assert not any("resume" in action for action in cancelled.next_actions), cancelled.next_actions
    assert "resume_to_reconcile" not in vamos.load_study(root).inspect().next_actions

    def interrupted(_request: StudyCommandRequest) -> None:
        raise KeyboardInterrupt

    monkeypatch.setitem(study_command._COMMANDS, "resume", interrupted)
    escaped = execute_study_command(StudyCommandRequest(operation="resume", study_dir=root))
    action = escaped.errors[0]["action"]

    assert escaped.status == "interrupted"
    assert "resuming" not in action
    assert "inspect" in action.lower()


@pytest.mark.parametrize(
    ("operation", "loader"),
    [("inspect", "load_study_projection"), ("summarize", "load_study_projection"), ("run", "load_study"), ("resume", "load_study")],
)
def test_an_interruption_before_execution_does_not_claim_a_cancellation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, operation: str, loader: str
) -> None:
    # Ctrl+C while a read-only command, or the initial load of run or resume, reads the study: nothing cancels it.
    import vamos.experiment.cli.study_command as study_command

    root = tmp_path / "study"
    vamos.create_study(
        vamos.StudySpec(problems=["zdt1"], algorithms=["nsgaii"], seeds=[0], max_evaluations=8, pop_size=4),
        output=root,
    )

    def interrupted(*_args: Any, **_kwargs: Any) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(study_command, loader, interrupted)
    result = execute_study_command(StudyCommandRequest(operation=operation, study_dir=root))
    action = result.errors[0]["action"]

    assert result.status == "interrupted"
    assert "cancel" not in action.lower(), action
    assert "resum" not in action.lower(), action
    assert vamos.load_study(root).status == "created"


def test_sa_067_cli_inspect_and_summarize_do_not_materialize_arrays(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import vamos.experiment.artifacts.reader as reader
    import vamos.experiment.study.execution as execution

    root = tmp_path / "study"
    monkeypatch.setattr(execution, "_execute_optimization", lambda reconstructed, *, root: _result(reconstructed))
    vamos.create_study(
        vamos.StudySpec(problems=["zdt1"], algorithms=["nsgaii"], seeds=[0], max_evaluations=8, pop_size=4),
        output=root,
    ).run()

    def forbidden(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("CLI projection must not materialize F or X")

    monkeypatch.setattr(reader, "load_result_bundle", forbidden)
    before = _tree(root)
    inspected = execute_study_command(StudyCommandRequest(operation="inspect", study_dir=root, json_output=True))
    summarized = execute_study_command(StudyCommandRequest(operation="summarize", study_dir=root, json_output=True))

    assert inspected.exit_code == summarized.exit_code == 0
    assert inspected.changed is summarized.changed is False
    assert _tree(root) == before


def test_corrupt_referenced_run_is_reported_with_exit_three_without_repair(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import vamos.experiment.study.execution as execution

    root = tmp_path / "study"
    monkeypatch.setattr(execution, "_execute_optimization", lambda reconstructed, *, root: _result(reconstructed))
    completed = vamos.create_study(
        vamos.StudySpec(problems=["zdt1"], algorithms=["nsgaii"], seeds=[0], max_evaluations=8, pop_size=4),
        output=root,
    ).run()
    reference = completed.attempts[0].run_reference
    assert reference is not None
    (root / str(reference["path"])).unlink()
    before = _tree(root)

    inspected = execute_study_command(StudyCommandRequest(operation="inspect", study_dir=root, json_output=True))

    assert inspected.exit_code == 3
    assert inspected.changed is False
    assert inspected.errors[0]["reason"] == "REFERENCED_RUN_MISSING"
    assert _tree(root) == before


@pytest.mark.parametrize(
    "manifest_text",
    ['{"nested": ' + "[" * 100_000 + "]" * 100_000 + "}", '{"count": 1' + "0" * 5000 + "}"],
    ids=["deep_nesting", "huge_integer"],
)
def test_study_json_beyond_reader_limits_is_corrupt_data_not_infrastructure(manifest_text: str, tmp_path: Path) -> None:
    root = tmp_path / "study"
    vamos.create_study(
        vamos.StudySpec(problems=["zdt1"], algorithms=["nsgaii"], seeds=[0], max_evaluations=8, pop_size=4),
        output=root,
    )
    (root / "study-manifest.json").write_text(manifest_text, encoding="utf-8")

    inspected = execute_study_command(StudyCommandRequest(operation="inspect", study_dir=root, json_output=True))

    assert inspected.exit_code == 3
    assert inspected.errors[0]["reason"] == "RESOURCE_LIMIT"


def test_fail_fast_partial_maps_to_six_and_explicit_retry_uses_new_attempt(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import vamos.experiment.study.execution as execution

    root = tmp_path / "study"
    vamos.create_study(
        vamos.StudySpec(problems=["zdt1"], algorithms=["nsgaii"], seeds=[0], max_evaluations=8, pop_size=4),
        output=root,
    )
    monkeypatch.setattr(execution, "_execute_optimization", lambda _reconstructed, *, root: (_ for _ in ()).throw(RuntimeError("task")))
    failed = execute_study_command(StudyCommandRequest(operation="run", study_dir=root))
    inspected = execute_study_command(StudyCommandRequest(operation="inspect", study_dir=root))
    first_attempt = vamos.load_study(root).attempts[0].attempt_id
    monkeypatch.setattr(execution, "_execute_optimization", lambda reconstructed, *, root: _result(reconstructed))
    retried = execute_study_command(StudyCommandRequest(operation="retry", study_dir=root, failed_only=True))

    assert failed.exit_code == 6
    assert failed.status == "paused"
    assert inspected.exit_code == 6
    assert inspected.status == "paused"
    assert retried.exit_code == 0
    assert retried.status == "completed"
    attempts = vamos.load_study(root).attempts
    assert len(attempts) == 2
    assert attempts[0].attempt_id == first_attempt
    assert attempts[1].attempt_id != first_attempt


def test_sa_072_exit_code_table_is_stable() -> None:
    common = {
        "operation": "test study",
        "expected": "expected",
        "actual": "actual",
        "action": "inspect",
    }
    assert map_exit_code("inspect", "completed_with_failures") == 6
    assert map_exit_code("run", InvalidStudySpecError(reason="INVALID_STUDY_SPEC", **common)) == 2
    assert map_exit_code("run", MalformedStudyError(reason="MALFORMED_JSON", **common)) == 3
    assert map_exit_code("run", UnsupportedStudyExecutionStateError(reason="INVALID_STATE_TRANSITION", **common)) == 4
    assert map_exit_code("run", StudyOutputCollisionError(reason="OUTPUT_COLLISION", **common)) == 5
    for reason in ("ACTIVE_LEASE", "ACTIVE_STUDY_OWNER", "STUDY_LOCK_EXPIRED"):
        assert map_exit_code("resume", StudyLockedError(reason=reason, **common)) == 5
    assert map_exit_code("run", TaskAlreadyClaimedError(reason="ACTIVE_LEASE", **common)) == 5
    assert map_exit_code("run", LeaseLostError(reason="LEASE_FENCE_REJECTED", **common)) == 5
    assert map_exit_code("run", StudyInfrastructureError(reason="INFRASTRUCTURE", **common)) == 7
    assert map_exit_code("run", "cancelled") == 8


def test_unexpected_cli_failure_is_sanitized_without_traceback(monkeypatch: pytest.MonkeyPatch) -> None:
    import vamos.experiment.cli.study_command as command

    def fail(_request: StudyCommandRequest) -> Any:
        raise RuntimeError("private secret traceback")

    monkeypatch.setitem(command._COMMANDS, "inspect", fail)
    result = execute_study_command(StudyCommandRequest(operation="inspect", study_dir=Path("study")))
    encoded = json.dumps(result.as_dict())
    assert result.exit_code == 7
    assert "private secret" not in encoded
    assert "Traceback" not in encoded


def test_cli_parser_contains_no_study_transition_logic() -> None:
    source = Path("src/vamos/experiment/cli/study.py").read_text(encoding="utf-8")
    assert "experiment.study.models" not in source
    assert "experiment.study.loading" not in source
    assert "current_state" not in source
    assert "transition" not in source


def test_study_summarize_human_output_lists_tasks(tmp_path: Path) -> None:
    config = tmp_path / "study.json"
    root = tmp_path / "study"
    _write_spec(config, seeds=[0, 1])
    assert _run("create", str(config), "--output", str(root), "--json").returncode == 0
    assert _run("run", str(root), "--json").returncode == 0

    human = _run("summarize", str(root))

    assert human.returncode == 0, human.stderr
    assert "Tasks:" in human.stdout
    assert sum(" succeeded " in line for line in human.stdout.splitlines()) == 2
    assert "Next: vamos study inspect STUDY_DIR" in human.stdout


def test_every_study_operation_prints_human_output(tmp_path: Path) -> None:
    config = tmp_path / "study.json"
    root = tmp_path / "study"
    _write_spec(config)
    commands = [
        ("plan", ["plan", str(config)]),
        ("create", ["create", str(config), "--output", str(root)]),
        ("inspect", ["inspect", str(root)]),
        ("run", ["run", str(root)]),
        ("resume", ["resume", str(root)]),
        ("summarize", ["summarize", str(root)]),
    ]

    for operation, argv in commands:
        proc = _run(*argv)
        assert proc.returncode == 0, (operation, proc.stdout, proc.stderr)
        assert f"Study {operation}:" in proc.stdout, (operation, proc.stdout)
        assert "Traceback" not in proc.stdout + proc.stderr
    # A completed study has no failed task to retry: a refusal, reported without a traceback.
    retry = _run("retry", str(root), "--failed")
    assert retry.returncode == 4
    assert "Error [study_retry_not_allowed]" in retry.stderr and "Traceback" not in retry.stderr
