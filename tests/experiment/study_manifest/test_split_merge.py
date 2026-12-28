"""A study split into parts that run apart and merged again (VAMOS 2.0)."""

from __future__ import annotations

import itertools
import json
import os
import platform
import sys
from collections.abc import Collection
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import numpy as np
import pytest

import vamos
from vamos.experiment.artifacts.models import deep_thaw
from vamos.experiment.cli.study import study_main
from vamos.experiment.optimization_result import OptimizationResult
from vamos.experiment.study.errors import (
    InvalidStudySpecError,
    MalformedStudyError,
    PlanMismatchError,
    ResumeEnvironmentIncompatibilityError,
    StudyOutputCollisionError,
    UnsupportedStudyExecutionStateError,
)
from vamos.experiment.study.splitting import SPLIT_KEY, divide
from vamos.foundation.problem.modact import MODACT
from vamos.study_artifacts import merge_study, split_study


def _spec(**changes: Any) -> vamos.StudySpec:
    values: dict[str, Any] = {
        "problems": ["zdt1", {"problem": "dtlz2", "n_obj": 3, "label": "dtlz2-3"}],
        "algorithms": ["nsgaii", "spea2"],
        "seeds": [3, 5, 8],
        "max_evaluations": 40,
        "pop_size": 10,
        "engine": "numpy",
        "metadata": {"project": "split"},
    }
    values.update(changes)
    return vamos.StudySpec(**values)


def _small(**changes: Any) -> vamos.StudySpec:
    return _spec(problems=["zdt1"], algorithms=["nsgaii"], seeds=[0, 1, 2, 3], max_evaluations=8, pop_size=4, **changes)


def _mock(monkeypatch: pytest.MonkeyPatch, failing: Collection[int] = (), failing_call: int | None = None) -> None:
    """Runs that fail for some seeds, or in one call: the order of the tasks depends on the environment."""
    import vamos.experiment.study.execution as execution

    calls = itertools.count(1)

    def execute(reconstructed: Any, *, root: Path) -> OptimizationResult:
        if reconstructed.seed in failing or next(calls) == failing_call:
            raise OSError("no space left")
        F = np.full((1, reconstructed.n_obj), reconstructed.seed, dtype=np.float64)
        return OptimizationResult({"F": F, "X": np.zeros((1, reconstructed.n_var)), "evaluations": 8, "generations": 2})

    monkeypatch.setattr(execution, "_execute_optimization", execute)


def _fronts(study: vamos.Study) -> dict[str, np.ndarray]:
    runs = {item.task_id: study.root / "runs" / str(item.run_reference["run_id"]) for item in study.attempts if item.status == "succeeded"}
    return {task: vamos.load_result(path).F for task, path in runs.items()}


def _files(root: Path) -> dict[str, bytes]:
    return {path.relative_to(root).as_posix(): path.read_bytes() for path in sorted(root.rglob("*")) if path.is_file()}


@pytest.mark.parametrize("shape", [(1, 1, 1), (1, 1, 30), (2, 3, 4), (3, 1, 2), (4, 5, 1)])
def test_the_blocks_cover_every_task_once(shape: tuple[int, int, int]) -> None:
    tasks = shape[0] * shape[1] * shape[2]
    for parts in range(1, tasks + 1):
        blocks = divide(shape, parts)
        covered = [block.whole_index(index, shape) for block in blocks for index in range(np.prod(block.shape))]
        assert len(blocks) == parts and sorted(covered) == list(range(tasks))
    # With at most one part per seed, each part has every problem and algorithm.
    assert all(block.shape[:2] == shape[:2] for block in divide(shape, shape[2]))


def test_the_merged_parts_are_the_whole_study(tmp_path: Path) -> None:
    spec = _spec(seeds=[3, 5])
    whole = vamos.create_study(spec, output=tmp_path / "whole").run()
    tasks = [(task.task_id, task.state, task.plan_index) for task in whole.tasks]
    rows = [(row.problem_label, row.contender, row.seed) for row in whole.summarize().rows]
    expected = _fronts(whole)
    for parts in (2, 5):
        root = tmp_path / f"parts-{parts}"
        split = split_study(spec, parts=parts, output=root)
        assert [part.root.name for part in split] == [f"part-{number}" for number in range(1, parts + 1)]
        done = [part.run() for part in split]
        before = _files(root)

        merged = merge_study(done[::-1], output=tmp_path / f"merged-{parts}")

        assert _files(root) == before
        assert merged.status == "completed" and merged.study_id not in {part.study_id for part in split}
        assert merged.spec == whole.spec
        assert (merged.root / "plan.json").read_bytes() == (whole.root / "plan.json").read_bytes()
        assert [(task.task_id, task.state, task.plan_index) for task in merged.tasks] == tasks
        assert [(row.problem_label, row.contender, row.seed) for row in merged.summarize().rows] == rows
        found = _fronts(merged)
        assert expected.keys() == found.keys() and all(np.array_equal(expected[key], found[key]) for key in expected)
        times = {item.attempt_id: item.timestamps for part in done for item in part.attempts}
        assert {item.attempt_id: item.timestamps for item in merged.attempts} == times


def test_configured_algorithms_and_indicators_survive(tmp_path: Path) -> None:
    pytest.importorskip("moocore")
    spec = _spec(
        algorithms={"nsgaii": {"algorithm": "nsgaii"}, "nsgaii-de": {"algorithm": "nsgaii", "config": {"crossover": ["de", {}]}}},
        indicators=["hv", "igd+"],
        seeds=[1],
        max_evaluations=400,
        pop_size=20,
    )
    whole = vamos.create_study(spec, output=tmp_path / "whole").run()
    parts = split_study(spec, parts=4, output=tmp_path / "parts")
    for part in parts:
        part.run()
    merged = merge_study([tmp_path / "parts"], output=tmp_path / "merged")
    assert (merged.root / "plan.json").read_bytes() == (whole.root / "plan.json").read_bytes()
    values = [[row.indicators for row in study.summarize().rows] for study in (merged, whole)]
    assert values[0] == values[1] and values[0][0]


def test_a_part_keeps_the_configurations_of_the_whole_study(tmp_path: Path) -> None:
    configs = {"nsgaii": {"crossover": ["de", {}]}, "spea2": {"archive_size": 10}}
    spec = _spec(problems=["zdt1"], seeds=[1], algorithm_configs=configs)
    parts = split_study(spec, parts=2, output=tmp_path / "parts")
    assert [part.spec.algorithms for part in parts] == [("nsgaii",), ("spea2",)]
    merged = merge_study([part.run() for part in parts], output=tmp_path / "merged")
    assert deep_thaw(merged.spec.algorithm_configs) == configs


def test_failed_and_retried_tasks_keep_their_attempts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    spec = _small(on_error="continue")
    parts = split_study(spec, parts=2, output=tmp_path / "parts")
    _mock(monkeypatch, failing=(0, 3))
    failed = [part.run() for part in parts]
    assert [part.status for part in failed] == ["completed_with_failures"] * 2
    _mock(monkeypatch, failing=(3,))
    failed[0].retry()

    merged = merge_study(tmp_path / "parts", output=tmp_path / "merged")

    assert merged.status == "completed_with_failures"
    attempts = {task.task_id: len(task.attempts) for task in merged.tasks}
    assert [(row.seed, row.state, attempts[row.task_id]) for row in merged.summarize().rows] == [
        (0, "succeeded", 2),
        (1, "succeeded", 1),
        (2, "succeeded", 1),
        (3, "failed", 1),
    ]
    # The merged study goes on like any other: its failed task can be retried in it.
    _mock(monkeypatch)
    assert merged.retry().status == "completed"


def test_the_parts_that_do_not_make_a_study_are_named(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _mock(monkeypatch)
    others = {"b": _small(metadata={"project": "other"}), "c": _spec(problems=["zdt2"], algorithms=["nsgaii"], seeds=[0, 1])}
    for name, spec in {"a": _small(), **others}.items():
        for part in split_study(spec, parts=2, output=tmp_path / name):
            part.run()
    split_study(_small(), parts=3, output=tmp_path / "e")
    one, two = tmp_path / "a" / "part-1", tmp_path / "a" / "part-2"
    output = tmp_path / "merged"

    def refused(error: type[Exception], reason: str, *parts: Path) -> Any:
        with pytest.raises(error) as caught:
            merge_study(parts, output=output)
        assert caught.value.reason == reason and not output.exists()
        return caught.value

    for other, difference in {"b": "another metadata", "c": "plan sha256:", "e": "one of 3 parts"}.items():
        assert f"part-2: {difference}" in str(refused(PlanMismatchError, "PART_OF_ANOTHER_STUDY", one, tmp_path / other / "part-2"))
    repeated = refused(UnsupportedStudyExecutionStateError, "REPEATED_TASKS", one, two, one)
    assert list(repeated.actual) == ["zdt1, nsgaii, seed 0 (part-1, part-1)", "zdt1, nsgaii, seed 1 (part-1, part-1)"]
    missing = refused(UnsupportedStudyExecutionStateError, "MISSING_TASKS", two)
    assert list(missing.actual) == ["zdt1, nsgaii, seed 0", "zdt1, nsgaii, seed 1"] and missing.action.startswith("Add part-1.")
    whole = vamos.create_study(_small(), output=tmp_path / "whole")
    refused(UnsupportedStudyExecutionStateError, "NOT_A_STUDY_PART", whole.root)
    _, fresh = split_study(_small(), parts=2, output=tmp_path / "d")
    unfinished = refused(UnsupportedStudyExecutionStateError, "UNFINISHED_TASKS", one, tmp_path / "d" / "part-2")
    assert list(unfinished.actual) == ["zdt1, nsgaii, seed 2 (part-2: pending)", "zdt1, nsgaii, seed 3 (part-2: pending)"]
    assert unfinished.action.startswith("First, run part-2.")
    fresh.cancel()
    cancelled = refused(UnsupportedStudyExecutionStateError, "UNFINISHED_TASKS", one, fresh.root)
    assert "split the study again at another output and run its part-2" in cancelled.action


@pytest.mark.parametrize("what", ["OMP_NUM_THREADS", "numpy"])
def test_parts_of_two_environments_are_not_merged(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, what: str) -> None:
    _mock(monkeypatch)
    one, two = split_study(_small(), parts=2, output=tmp_path / "parts")
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    one.run()
    # The second part runs on another processor too, which is not what the refusal names.
    _another_node(monkeypatch, "Intel Xeon Gold 6230R", "node-b", 52)
    if what == "numpy":
        _another_numpy(monkeypatch, "9.9")
    else:
        monkeypatch.setenv("OMP_NUM_THREADS", "4")
    two.run()
    with pytest.raises(ResumeEnvironmentIncompatibilityError, match="those of part-2 are of another than those of part-1") as caught:
        merge_study(tmp_path / "parts", output=tmp_path / "merged")
    assert caught.value.reason == "PARTS_OF_ANOTHER_ENVIRONMENT" and not (tmp_path / "merged").exists()
    values = ("1", "4") if what == "OMP_NUM_THREADS" else (np.__version__, "9.9")
    assert (dict(caught.value.expected), dict(caught.value.actual)) == ({what: values[0]}, {what: values[1]})


def _another_numpy(monkeypatch: pytest.MonkeyPatch, version: str) -> None:
    """Runs from now on record another version of NumPy, which is also the package of their backend."""
    import vamos.experiment.artifacts.provenance as provenance

    capture = provenance.capture_environment

    def changed(*, backend: str) -> Any:
        environment = capture(backend=backend)
        environment["packages"]["numpy"] = environment["backend"]["package"]["version"] = version
        return environment

    monkeypatch.setattr(provenance, "capture_environment", changed)


@pytest.mark.parametrize("first", ["zdt1", "modact_cs1"])
@pytest.mark.parametrize("same", [False, True])
def test_the_packages_that_evaluate_each_problem_are_compared(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, same: bool, first: str
) -> None:
    """Only MODAct needs modact, so the run of ZDT1 says nothing about its version, nor needs it installed."""
    _mock(monkeypatch)
    _define_modact(monkeypatch)
    versions = {"zdt1": None, "modact_cs1": "1.0", "modact_cs3": "1.0" if same else "2.0"}
    problems = sorted(versions, key=lambda name: name != first)
    spec = _spec(problems=problems, algorithms=["nsgaii"], seeds=[0], max_evaluations=8, pop_size=4)
    parts = split_study(spec, parts=3, output=tmp_path / "parts")
    for part, name in zip(parts, problems, strict=True):
        with monkeypatch.context() as node:
            _evaluator_packages(node, versions[name])
            part.run()

    if same:
        assert merge_study(tmp_path / "parts", output=tmp_path / "merged").status == "completed"
        return
    with pytest.raises(
        ResumeEnvironmentIncompatibilityError, match=f"those of part-3 are of another than those of part-{1 + problems.index('modact_cs1')}"
    ) as caught:
        merge_study(tmp_path / "parts", output=tmp_path / "merged")
    assert (dict(caught.value.expected), dict(caught.value.actual)) == ({"modact": "1.0"}, {"modact": "2.0"})
    assert not (tmp_path / "merged").exists()


def _define_modact(monkeypatch: pytest.MonkeyPatch) -> None:
    """The definitions of modact's problems, which a plan needs: the package is not installed, and nothing is evaluated."""

    def get_problem(name: str) -> SimpleNamespace:
        n_obj, n_constraints = MODACT[name]
        return SimpleNamespace(bounds=lambda: (np.zeros(20), np.ones(20)), weights=(-1,) * n_obj, c_weights=(-1,) * n_constraints)

    problems = ModuleType("modact.problems")
    problems.get_problem = get_problem  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "modact", ModuleType("modact"))
    monkeypatch.setitem(sys.modules, "modact.problems", problems)


def _evaluator_packages(monkeypatch: pytest.MonkeyPatch, version: str | None) -> None:
    """Runs from now on record this version of modact and its mesh packages, or that they are not installed."""
    import vamos.experiment.artifacts.provenance as provenance

    capture = provenance.capture_environment

    def changed(*, backend: str) -> Any:
        environment = capture(backend=backend)
        for name in ("modact", "trimesh", "python-fcl"):
            environment["packages"].pop(name, None)
        if version is not None:
            environment["packages"].update({"modact": version, "trimesh": "4.0", "python-fcl": "0.7"})
        return environment

    monkeypatch.setattr(provenance, "capture_environment", changed)


def _another_node(monkeypatch: pytest.MonkeyPatch, processor: str, name: str, cores: int) -> None:
    """Runs from now on record another node of the cluster, with the same software."""
    import vamos.experiment.artifacts.provenance as provenance

    monkeypatch.setattr(provenance, "cpu_model", lambda: processor)
    monkeypatch.setattr(platform, "node", lambda: name)
    monkeypatch.setattr(platform, "release", lambda: f"5.15 of {name}")
    monkeypatch.setattr(os, "cpu_count", lambda: cores)


def test_parts_of_different_nodes_are_merged(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    _mock(monkeypatch)
    one, two = split_study(_small(), parts=2, output=tmp_path / "parts")
    _another_node(monkeypatch, "AMD EPYC 7H12", "node-a", 128)
    one.run()
    _another_node(monkeypatch, "Intel Xeon Gold 6230R", "node-b", 52)
    two.run()

    merged = merge_study(tmp_path / "parts", output=tmp_path / "merged")

    assert merged.status == "completed"
    assert "do not compare the times of their runs: AMD EPYC 7H12 (part-1); Intel Xeon Gold 6230R (part-2)." in caplog.text
    recorded = {vamos.load_run(path).environment["platform"]["cpu_model"] for path in (merged.root / "runs").iterdir()}
    assert recorded == {"AMD EPYC 7H12", "Intel Xeon Gold 6230R"}


@pytest.mark.parametrize("operation", ["resume", "retry"])
def test_a_study_goes_on_in_another_node(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, operation: str) -> None:
    _mock(monkeypatch, failing_call=2)
    _another_node(monkeypatch, "AMD EPYC 7H12", "node-a", 128)
    paused = split_study(_small(), parts=1, output=tmp_path / "parts")[0].run()
    before = paused.manifest.counts.succeeded
    assert paused.status == "paused" and before == 1

    _mock(monkeypatch)
    _another_node(monkeypatch, "Intel Xeon Gold 6230R", "node-b", 52)

    assert getattr(paused, operation)().manifest.counts.succeeded > before


def test_the_commands_split_run_and_merge_a_study(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _mock(monkeypatch)
    monkeypatch.chdir(tmp_path)
    Path("study.json").write_text(
        json.dumps({"problems": ["zdt1"], "algorithms": ["nsgaii"], "seeds": [0, 1, 2], "max_evaluations": 8, "pop_size": 4})
    )

    def study(*arguments: str) -> dict[str, Any]:
        study_main([*arguments, "--json"])
        return json.loads(capsys.readouterr().out)

    split = study("split", "study.json", "--parts", "2", "--output", "parts")
    assert (split["operation"], split["status"], split["exit_code"], split["changed"]) == ("split", "created", 0, True)
    assert [(part["part"], part["tasks"]) for part in split["payload"]["parts"]] == [("part-1", 1), ("part-2", 2)]
    study("run", "parts/part-1")
    with pytest.raises(SystemExit) as refused:
        study("merge", "parts", "--output", "merged")
    result = json.loads(capsys.readouterr().out)
    assert refused.value.code == result["exit_code"] == 4 and not Path("merged").exists()
    assert result["errors"][0]["actual"] == ["zdt1, nsgaii, seed 1 (part-2: pending)", "zdt1, nsgaii, seed 2 (part-2: pending)"]
    study("run", "parts/part-2")
    merged = study("merge", "parts/part-2", "parts/part-1", "--output", "merged")
    assert (merged["status"], merged["exit_code"]) == ("completed", 0)
    assert merged["plan_id"] == study("plan", "study.json")["plan_id"]
    assert merged["payload"]["report"]["counts"]["succeeded"] == 3

    study_main(["split", "study.json", "--parts", "3", "--output", "again"])
    assert "part-3: 1 task\n" in capsys.readouterr().out


def test_a_split_that_cannot_be_made_leaves_no_directory(tmp_path: Path) -> None:
    for parts in (0, 5, True, 1.5):
        with pytest.raises(InvalidStudySpecError) as caught:
            split_study(_small(), parts=parts, output=tmp_path / "parts")  # type: ignore[arg-type]
        assert caught.value.reason == "INVALID_PART_COUNT"
    assert list(tmp_path.iterdir()) == []
    part = split_study(_small(), parts=2, output=tmp_path / "parts")[0]
    with pytest.raises(InvalidStudySpecError, match="ALREADY_A_STUDY_PART"):
        split_study(part.spec, parts=2, output=tmp_path / "again")
    with pytest.raises(StudyOutputCollisionError):
        split_study(_small(), parts=2, output=tmp_path / "parts")
    assert [path.name for path in tmp_path.iterdir()] == ["parts"]


def test_a_part_with_another_record_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _mock(monkeypatch)
    part = split_study(_small(), parts=2, output=tmp_path / "parts")[0]
    metadata: Any = deep_thaw(part.spec.metadata)
    metadata[SPLIT_KEY]["block"] = {}
    forged = vamos.create_study(_small(metadata=metadata), output=tmp_path / "forged")
    with pytest.raises(MalformedStudyError, match="INVALID_SPLIT_RECORD"):
        merge_study([forged], output=tmp_path / "merged")
