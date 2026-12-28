"""A study continued in another environment: what changed is named, and nothing that would fail is suggested."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import vamos
from vamos.algorithms import NSGAIIConfig
from vamos.experiment.artifacts.errors import EnvironmentIncompatibilityError
from vamos.experiment.cli.run_artifact_cli import run_results
from vamos.experiment.cli.study import study_main
from vamos.experiment.cli.study_command import StudyCommandRequest, StudyCommandResult, execute_study_command
from vamos.experiment.study.errors import ResumeEnvironmentIncompatibilityError
from vamos.study_artifacts import split_study


@pytest.fixture(autouse=True)
def _one_thread(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        monkeypatch.delenv(name, raising=False)
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        monkeypatch.setenv(name, "1")


def _spec() -> vamos.StudySpec:
    return vamos.StudySpec(problems=["zdt1"], algorithms=["nsgaii"], seeds=(0, 1, 2), max_evaluations=8, pop_size=4)


def _study(root: Path, monkeypatch: pytest.MonkeyPatch) -> vamos.Study:
    """Three tasks. The second one fails, so the first has a run and the third is pending."""
    import vamos.experiment.study.execution as execution

    calls = 0
    execute = execution._execute_optimization

    def fail_once(reconstructed: Any, *, root: Path) -> Any:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("transient")
        return execute(reconstructed, root=root)

    monkeypatch.setattr(execution, "_execute_optimization", fail_once)
    return vamos.create_study(_spec(), output=root).run()


def _another_vamos(monkeypatch: pytest.MonkeyPatch, *, version: str | None = "9.0.0") -> None:
    """The evidence of another VAMOS (its version, revision and code), NumPy and BLAS."""
    import vamos.experiment.artifacts.compatibility as compatibility

    capture = compatibility.capture_runtime_evidence

    def changed(*, backend: str) -> Any:
        evidence, environment = capture(backend=backend)
        evidence["implementation"]["distribution"]["sha256"] = "0" * 64
        if version is not None:
            evidence["implementation"]["vamos_version"] = version
            environment["packages"]["numpy"] = environment["backend"]["package"]["version"] = "9.9"
            environment["blas"] = {"vendor": "other", "integer_width": 64}
        return evidence, environment

    monkeypatch.setattr(compatibility, "capture_runtime_evidence", changed)


def _inspect(study: vamos.Study) -> StudyCommandResult:
    return execute_study_command(StudyCommandRequest(operation="inspect", study_dir=study.root))


@pytest.mark.parametrize("operation", ["resume", "retry"])
def test_the_refusal_names_the_thread_variables_that_changed(operation: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    study = _study(tmp_path / "study", monkeypatch)
    monkeypatch.setenv("OMP_NUM_THREADS", "4")
    monkeypatch.setenv("MKL_NUM_THREADS", "2")

    with pytest.raises(ResumeEnvironmentIncompatibilityError, match="RESUME_ENVIRONMENT_INCOMPATIBLE") as caught:
        getattr(study, operation)()

    assert caught.value.expected == {"MKL_NUM_THREADS": "unset", "OMP_NUM_THREADS": "1"}
    assert caught.value.actual == {"MKL_NUM_THREADS": "2", "OMP_NUM_THREADS": "4"}
    assert "'OMP_NUM_THREADS': '1'" in str(caught.value) and "'OMP_NUM_THREADS': '4'" in str(caught.value)
    assert "create a new study" in caught.value.action

    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    monkeypatch.delenv("MKL_NUM_THREADS")
    assert study.resume(retry_failed=True).status == "completed"


def test_the_refusal_names_the_versions_that_changed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    study = _study(tmp_path / "study", monkeypatch)
    _another_vamos(monkeypatch)

    with pytest.raises(ResumeEnvironmentIncompatibilityError) as caught:
        study.resume()

    # Not the revision, the code or the engine's package too: the versions already say it.
    assert set(caught.value.expected) == {"VAMOS", "numpy", "BLAS"}
    assert (caught.value.expected["VAMOS"], caught.value.actual["VAMOS"]) == (vamos.__version__, "9.0.0")
    assert (caught.value.expected["numpy"], caught.value.actual["numpy"]) == (np.__version__, "9.9")
    assert caught.value.actual["BLAS"] == "vendor=other integer_width=64"


def test_the_refusal_names_the_code_of_the_same_version(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    study = _study(tmp_path / "study", monkeypatch)
    _another_vamos(monkeypatch, version=None)

    with pytest.raises(ResumeEnvironmentIncompatibilityError) as caught:
        study.resume()

    assert caught.value.actual == {"SHA-256 of VAMOS's code": "0" * 64}


def test_inspect_does_not_suggest_what_would_be_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    study = _study(tmp_path / "study", monkeypatch)
    commands = ("vamos study resume STUDY_DIR", "vamos study retry STUDY_DIR --failed")
    before = _inspect(study)
    assert (before.next_actions, before.text_next_actions, before.text_warnings) == (commands, None, ())

    monkeypatch.setenv("OMP_NUM_THREADS", "4")
    result = _inspect(study)

    actions = result.text_next_actions
    assert actions is not None and len(actions) == 1 and "restore the environment of the earlier runs" in actions[0]
    assert len(result.text_warnings) == 1 and "OMP_NUM_THREADS (1 in the run, 4 now)" in result.text_warnings[0]

    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    assert _inspect(study) == before


def test_the_json_document_does_not_depend_on_the_environment_that_reads_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    study = _study(tmp_path / "study", monkeypatch)

    def inspect(*options: str) -> tuple[str, str]:
        with pytest.raises(SystemExit) as caught:
            study_main(["inspect", str(study.root), *options])
        assert caught.value.code == 6
        output = capsys.readouterr()
        return output.out, output.err

    document, _ = inspect("--json")
    monkeypatch.setenv("OMP_NUM_THREADS", "4")

    assert inspect("--json")[0] == document
    text, _ = inspect()
    assert "Next: restore the environment of the earlier runs" in text and "vamos study resume" not in text
    for options in ((), ("--json",)):
        assert "Warning: resume and retry need the environment of the earlier runs" in inspect(*options)[1]


@pytest.mark.parametrize("run", [False, True])
def test_inspect_suggests_the_same_without_runs_or_without_work_left(run: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    study = vamos.create_study(_spec(), output=tmp_path / "study")
    if run:
        study = study.run()

    monkeypatch.setenv("OMP_NUM_THREADS", "4")

    result = _inspect(study)
    assert result.next_actions == (f"vamos study {'summarize' if run else 'run'} STUDY_DIR",)
    assert (result.text_next_actions, result.text_warnings) == (None, ())


def test_inspect_still_reports_a_study_whose_run_is_damaged(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    study = _study(tmp_path / "study", monkeypatch)
    next((study.root / "runs").glob("*/environment.json")).unlink()
    next((study.root / "runs").glob("*/manifest.json")).write_text("{}", encoding="utf-8")
    monkeypatch.setenv("OMP_NUM_THREADS", "4")

    result = _inspect(study)

    assert result.status == "paused"
    assert "restore the exact referenced run evidence, then inspect again" in result.next_actions
    assert (result.text_next_actions, result.text_warnings) == (None, ())


def test_verify_and_reproduce_name_what_changed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    run = vamos.optimize("zdt1", algorithm="nsgaii", max_evaluations=8, pop_size=4, seed=0, engine="numpy")
    root = vamos.save_result(run, tmp_path / "run").root
    monkeypatch.setenv("OMP_NUM_THREADS", "4")

    run_results(["verify", str(root)])
    assert "not an exact match: OMP_NUM_THREADS (1 in the run, 4 now)." in capsys.readouterr().out
    with pytest.raises(EnvironmentIncompatibilityError, match=r"OMP_NUM_THREADS \(1 in the run, 4 now\)"):
        vamos.reproduce(root)


def _spec_with_moead() -> vamos.StudySpec:
    return vamos.StudySpec(problems=["zdt1"], algorithms=["moead", "nsgaii"], seeds=(0,), max_evaluations=8, pop_size=4)


@contextmanager
def _vamos_1_6_0(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Plan as VAMOS 1.6.0 did: NSGA-II's configuration had ``replacement_size``, which VAMOS 2.0 removed."""
    to_dict = NSGAIIConfig.to_dict
    with monkeypatch.context() as patch:
        patch.setattr(NSGAIIConfig, "to_dict", lambda self: {**to_dict(self), "replacement_size": None})
        yield


def _tree(root: Path) -> dict[str, bytes | None]:
    return {path.relative_to(root).as_posix(): path.read_bytes() if path.is_file() else None for path in sorted(root.rglob("*"))}


@pytest.mark.parametrize("workers", [None, 2])
def test_run_refuses_a_study_with_a_task_that_it_cannot_rebuild(
    workers: int | None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with _vamos_1_6_0(monkeypatch):
        study = vamos.create_study(_spec_with_moead(), output=tmp_path / "study")
    before = _tree(study.root)

    with pytest.raises(ResumeEnvironmentIncompatibilityError) as caught:
        study.run(workers=workers)

    # One task cannot run, so none does: neither the study nor its directory changes.
    assert _tree(study.root) == before
    assert vamos.load_study(study.root).status == "created"
    (nsgaii,) = [task.task_id for task in study.plan.tasks if "nsgaii" in task.resolved_run_spec["algorithm"]["component_id"]]
    assert (caught.value.reason, caught.value.task_id) == ("RUN_ENVIRONMENT_INCOMPATIBLE", nsgaii)
    assert caught.value.actual == "ResolvedSpecMismatchError"
    assert "the VAMOS version that created it" in caught.value.action and "create it again" in caught.value.action

    again = vamos.create_study(study.spec, output=tmp_path / "again")
    assert again.run(workers=workers).status == "completed"


def test_run_refuses_a_part_with_a_task_that_it_cannot_rebuild(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with _vamos_1_6_0(monkeypatch):
        parts = split_study(_spec_with_moead(), parts=2, output=tmp_path / "parts")
    before = _tree(tmp_path / "parts")
    outcomes = []
    for part in parts:
        algorithm = part.plan.tasks[0].resolved_run_spec["algorithm"]["component_id"]
        if "nsgaii" in algorithm:
            with pytest.raises(ResumeEnvironmentIncompatibilityError, match="RUN_ENVIRONMENT_INCOMPATIBLE"):
                part.run()
            assert _tree(tmp_path / "parts") == before
            outcomes.append("refused")
    for part in parts:
        if "moead" in part.plan.tasks[0].resolved_run_spec["algorithm"]["component_id"]:
            outcomes.append(part.run().status)
    assert outcomes == ["refused", "completed"]


def test_the_command_line_names_what_to_do_with_a_study_of_another_version(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    with _vamos_1_6_0(monkeypatch):
        study = vamos.create_study(_spec_with_moead(), output=tmp_path / "study")

    with pytest.raises(SystemExit) as stopped:
        study_main(["run", str(study.root)])
    assert stopped.value.code == 7
    assert "the VAMOS version that created it" in capsys.readouterr().err


def test_inspect_does_not_rebuild_the_tasks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Rebuilding a task generates its reference vectors: several seconds for some hundreds of Riesz vectors.
    study = vamos.create_study(_spec_with_moead(), output=tmp_path / "study")

    def rebuild(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("inspect must not rebuild a task")

    with monkeypatch.context() as patch:
        patch.setattr("vamos.experiment.study.recovery.reconstruct_resolved_run", rebuild)
        assert _inspect(study).next_actions == ("vamos study run STUDY_DIR",)
        with pytest.raises(ResumeEnvironmentIncompatibilityError):
            study.run()  # The patch reaches the check of run.
    assert study.run().status == "completed"
