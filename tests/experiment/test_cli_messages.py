"""What the commands say about themselves and about a study is true."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest

import vamos
import vamos.experiment.study.failure_policy as failure_policy
from vamos.experiment.cli.main import _SUBCOMMANDS, main
from vamos.experiment.study.errors import StudyFinalizationError, UnsupportedStudyExecutionStateError
from vamos.experiment.study.execution_errors import state_error


def _run(command: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "argv", ["vamos", *command.split()])
    main()


@pytest.mark.parametrize("command", [*_SUBCOMMANDS, "zoo list", "zoo info", "zoo run", "zoo fetch-fronts"])
def test_the_usage_line_is_the_command(command: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as caught:
        _run(f"{command} --help", monkeypatch)

    assert caught.value.code == 0
    assert capsys.readouterr().out.startswith(f"usage: vamos {command} ")


def test_a_json_summary_without_runs_is_json(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.chdir(tmp_path)
    _run("summarize --format json", monkeypatch)
    output = capsys.readouterr()
    assert json.loads(output.out) == []
    assert output.err.strip() == "No runs found under results."

    _run("summarize", monkeypatch)
    assert capsys.readouterr().out.strip() == "No runs found under results."


def _spec() -> vamos.StudySpec:
    return vamos.StudySpec(problems=["zdt1"], algorithms=["nsgaii"], seeds=(0, 1), max_evaluations=8, pop_size=4)


def test_running_a_completed_study_again_says_that_nothing_is_left(tmp_path: Path) -> None:
    study = vamos.create_study(_spec(), output=tmp_path / "study").run()

    with pytest.raises(UnsupportedStudyExecutionStateError) as caught:
        study.run()

    assert caught.value.action == "The study has no tasks left to run or resume. Summarize it, or create a new study to run others."


@pytest.mark.parametrize("state", ["running", "paused", "completed_with_failures"])
def test_running_an_unfinished_study_again_names_resume_and_retry(state: str, tmp_path: Path) -> None:
    action = state_error(vamos.create_study(_spec(), output=tmp_path / "study"), "REASON", state).action

    assert "resume" in action and "retry" in action and "not implemented" not in action


@pytest.mark.parametrize("state", ["failed", "cancelled"])
def test_running_an_ended_study_again_asks_for_a_new_one(state: str, tmp_path: Path) -> None:
    assert "Create a new study" in state_error(vamos.create_study(_spec(), output=tmp_path / "study"), "REASON", state).action


def test_running_a_study_inside_its_own_run_asks_to_wait(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import vamos.experiment.study.execution as execution

    study = vamos.create_study(_spec(), output=tmp_path / "study")
    monkeypatch.setitem(execution._ACTIVE_ROOTS, study.root.resolve(), None)
    with pytest.raises(UnsupportedStudyExecutionStateError, match="REENTRANT_STUDY_EXECUTION") as caught:
        study.run()

    assert caught.value.action == "This process is already running the study. Wait for that call to return."


def test_a_failed_close_says_what_works(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    checkpoint = failure_policy.checkpoint_manifest

    def fail_at_the_end(*args: Any, **kwargs: Any) -> Any:
        if kwargs.get("state") == "completed":
            raise OSError("disk full")
        return checkpoint(*args, **kwargs)

    monkeypatch.setattr(failure_policy, "checkpoint_manifest", fail_at_the_end)
    with pytest.raises(StudyFinalizationError) as caught:
        vamos.create_study(_spec(), output=tmp_path / "study").run()
    monkeypatch.undo()

    assert "resume updates the checkpoint" in caught.value.action
    study = vamos.load_study(tmp_path / "study")
    assert study.inspect().next_actions == ("resume_to_reconcile",)
    assert study.resume().inspect().next_actions == ("summarize",)
