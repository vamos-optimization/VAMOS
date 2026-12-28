"""Quality indicators of a study's successful runs (VAMOS 1.6.0)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

import vamos
from vamos.experiment.artifacts.models import deep_thaw
from vamos.experiment.optimization_result import OptimizationResult
from vamos.experiment.study.errors import InvalidStudySpecError, MalformedStudyError, StudyRunVerificationError
from vamos.foundation.problem.resolver import resolve_reference_front_path
from vamos.foundation.quality_indicators import get_indicator
from vamos.foundation.quality_indicators.pareto import pareto_filter
from vamos.foundation.quality_indicators.reference_points import near_nadir_reference

pytest.importorskip("moocore")


def _spec(**changes: Any) -> vamos.StudySpec:
    values: dict[str, Any] = {
        "problems": ["zdt1", {"problem": "dtlz2", "n_obj": 3, "label": "dtlz2-3"}],
        "algorithms": ["nsgaii"],
        "seeds": [0, 1],
        "max_evaluations": 1_200,
        "pop_size": 20,
        "engine": "numpy",
        "indicators": ["hv", "igd+"],
    }
    values.update(changes)
    return vamos.StudySpec(**values)


def _expected(run_root: Path, problem: str, n_obj: int, source: str = "vamos") -> dict[str, float]:
    """The indicators by the documented recipe: the stored run's non-dominated feasible F and the packaged front."""
    result = vamos.load_result(run_root)
    front = np.asarray(result.F, dtype=float)
    constraints = result.data.get("G")
    if constraints is not None:
        front = front[np.all(np.asarray(constraints, dtype=float) <= 0.0, axis=1)]
    front = np.asarray(pareto_filter(front), dtype=float)
    path = resolve_reference_front_path(problem, None, n_obj=n_obj, source=source)
    assert path is not None
    reference = np.loadtxt(path, delimiter=",", ndmin=2)
    point = near_nadir_reference(reference)
    return {
        "hv": float(get_indicator("hv", reference_point=point).compute(front).value),
        "igd_plus": float(get_indicator("igd_plus", reference_front=reference).compute(front).value),
    }


def _run_root(study: vamos.Study, row: Any) -> Path:
    return study.root / Path(str(row.run_manifest_path)).parent


def _tree(root: Path) -> dict[str, bytes]:
    return {path.relative_to(root).as_posix(): path.read_bytes() for path in sorted(root.rglob("*")) if path.is_file()}


def _mock(reconstructed: Any, *, root: Path) -> OptimizationResult:
    # Inside the box of ZDT1's reference point, so the hypervolume is not zero.
    seed = float(reconstructed.seed)
    F = np.array([[0.1 + 0.01 * seed, 0.8], [0.5, 0.3 + 0.01 * seed], [0.6, 0.9]], dtype=np.float64)
    return OptimizationResult({"F": F, "X": np.zeros((3, reconstructed.n_var)), "evaluations": 8, "generations": 2})


def test_indicators_are_validated_and_stored_in_one_form() -> None:
    spec = _spec(indicators=["HV", " igd+ ", "epsilon"], reference_front="jmetal")

    assert spec.indicators == ("hv", "igd_plus", "epsilon_additive")
    assert spec.as_intent_dict()["indicators"] == {"names": ["hv", "igd_plus", "epsilon_additive"], "reference_front": "jmetal"}
    assert "indicators" not in _spec(indicators=[]).as_intent_dict()


@pytest.mark.parametrize(
    ("changes", "field", "reason"),
    [
        ({"indicators": ["gd"]}, "indicators[0]", "UNKNOWN_INDICATOR"),
        ({"indicators": ["hv_contributions"]}, "indicators[0]", "UNKNOWN_INDICATOR"),
        ({"indicators": ["hv", "hypervolume"]}, "indicators[1]", "DUPLICATE_INDICATOR"),
        ({"indicators": "hv"}, "indicators", "INVALID_STUDY_SPEC"),
        ({"indicators": [""]}, "indicators[0]", "INVALID_STUDY_SPEC"),
        ({"reference_front": "pymoo"}, "reference_front", "INVALID_STUDY_SPEC"),
        ({"indicators": [], "reference_front": "jmetal"}, "reference_front", "INVALID_STUDY_SPEC"),
    ],
)
def test_invalid_indicator_requests_are_rejected(changes: dict[str, Any], field: str, reason: str) -> None:
    with pytest.raises(InvalidStudySpecError) as caught:
        _spec(**changes)
    assert (caught.value.field, caught.value.reason) == (field, reason)


def test_pl_025_the_plan_records_the_policy_of_each_problem() -> None:
    spec = _spec(
        problems=[
            "zdt1",
            {"problem": "dtlz2", "n_obj": 3, "label": "dtlz2-3"},
            "lz09_f1",
            {"problem": "zcat1", "problem_kwargs": {"level": 2}},
        ]
    )
    report = vamos.plan_study(spec)
    policy = deep_thaw(report.plan.indicators)

    assert report.as_dict()["indicators"] == policy
    assert {key: policy[key] for key in ("names", "reference_front_source", "front", "hv_reference_point", "normalization")} == {
        "names": ["hv", "igd_plus"],
        "reference_front_source": "vamos",
        "front": "non_dominated_feasible",
        "hv_reference_point": "reference_front_nadir_plus_10_percent_of_range",
        "normalization": "none",
    }
    zdt1 = policy["problems"]["zdt1"]
    assert (zdt1["reference_front"]["file"], zdt1["reference_front"]["points"], zdt1["hv_reference_point"]) == (
        "ZDT1.csv",
        1000,
        [1.1, 1.1],
    )
    assert policy["problems"]["dtlz2-3"]["n_obj"] == 3
    assert policy["problems"]["lz09_f1"]["unavailable_reason"] == "NO_REFERENCE_FRONT"
    assert policy["problems"]["zcat1"]["unavailable_reason"] == "PROBLEM_OPTIONS"
    # The policy is not science: the plan and task identities are those of the study without indicators.
    plain = vamos.plan_study(_spec(problems=spec.problems, indicators=[]))
    assert (plain.plan_id, plain.task_ids) == (report.plan_id, report.task_ids)
    assert plain.plan.indicators is None and "indicators" not in plain.as_dict()


def test_pl_025_every_successful_run_has_its_indicators(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    completed = vamos.create_study(_spec(), output=tmp_path / "s").run()

    assert completed.status == "completed"
    rows = completed.summarize().rows
    assert len(rows) == 4
    for row in rows:
        problem, n_obj = ("zdt1", 2) if row.problem_label == "zdt1" else ("dtlz2", 3)
        expected = _expected(_run_root(completed, row), problem, n_obj)
        assert row.metrics is not None and row.indicators is not None
        assert {name: row.metrics[name] for name in ("hv", "igd_plus")} == expected
        assert row.metrics["hv_reached"] is False
        assert deep_thaw(row.indicators) == {name: {"value": value, "reason": None} for name, value in expected.items()}
        stored = json.loads(
            (completed.root / "tasks" / row.task_id.removeprefix("sha256:") / "attempts" / f"{row.selected_attempt_id}.json").read_text(
                "utf-8"
            )
        )
        assert stored["indicators"] == deep_thaw(row.indicators)
    assert any(row.metrics is not None and row.metrics["hv"] > 0 for row in rows)
    # The run manifests stay as they were: the indicators belong to the study.
    manifest = vamos.load_run(_run_root(completed, rows[0])).manifest
    assert deep_thaw(manifest.get("outcome"))["metrics"] == {"hv_reached": False}

    # Summarizing reads the stored values: it computes nothing and writes nothing.
    import vamos.foundation.quality_indicators.moocore_indicators as indicators

    monkeypatch.setattr(indicators, "get_indicator", lambda *_args, **_kwargs: pytest.fail("summary computed an indicator"))
    before = _tree(completed.root)
    again = vamos.load_study(completed.root).summarize()
    assert [row.as_dict() for row in again.rows] == [row.as_dict() for row in rows]
    assert _tree(completed.root) == before


def test_a_problem_without_a_reference_front_gets_reasons_not_values(tmp_path: Path) -> None:
    completed = vamos.create_study(_spec(problems=["lz09_f1"], seeds=[0], max_evaluations=60), output=tmp_path / "s").run()

    row = completed.summarize().rows[0]
    assert row.state == "succeeded"
    assert row.metrics is not None and (row.metrics["hv"], row.metrics["igd_plus"]) == (None, None)
    assert row.indicators is not None
    assert deep_thaw(row.indicators) == {name: {"value": None, "reason": "NO_REFERENCE_FRONT"} for name in ("hv", "igd_plus")}


def test_jmetal_fronts_measure_with_the_jmetal_files(tmp_path: Path) -> None:
    spec = _spec(problems=["zdt1"], seeds=[0], indicators=["igd+", "hv"], reference_front="jmetal")
    completed = vamos.create_study(spec, output=tmp_path / "s").run()

    assert completed.plan.indicators is not None
    assert completed.plan.indicators["problems"]["zdt1"]["reference_front"]["file"] == "jmetal-zdt1.csv"
    row = completed.summarize().rows[0]
    assert row.metrics is not None
    assert {name: row.metrics[name] for name in ("hv", "igd_plus")} == _expected(_run_root(completed, row), "zdt1", 2, source="jmetal")


def test_retry_records_the_indicators_of_the_new_run_only(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import vamos.experiment.study.execution as execution

    calls: list[int] = []

    def fail_first(reconstructed: Any, *, root: Path) -> OptimizationResult:
        calls.append(reconstructed.seed)
        if len(calls) == 1:
            raise RuntimeError("transient objective failure")
        return _mock(reconstructed, root=root)

    monkeypatch.setattr(execution, "_execute_optimization", fail_first)
    partial = vamos.create_study(_spec(problems=["zdt1"], on_error="continue"), output=tmp_path / "s").run()
    assert partial.status == "completed_with_failures"
    failed = next(row for row in partial.summarize().rows if row.state == "failed")
    # A failed run has its manifest's (empty) metrics and no indicator.
    assert (failed.metrics, failed.indicators) == ({}, None)

    completed = partial.retry(failed_only=True)

    assert completed.status == "completed"
    lineage = [attempt for attempt in completed.attempts if attempt.task_id == failed.task_id]
    assert [(attempt.status, attempt.indicators is None) for attempt in lineage] == [("failed", True), ("succeeded", False)]
    for row in completed.summarize().rows:
        assert row.metrics is not None
        assert {name: row.metrics[name] for name in ("hv", "igd_plus")} == _expected(_run_root(completed, row), "zdt1", 2)
        assert row.metrics["hv"] > 0


def test_a_success_recovered_by_resume_gets_its_indicators(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import vamos.experiment.study.execution as execution
    import vamos.experiment.study.run_publication as publication

    created = vamos.create_study(_spec(problems=["zdt1"], seeds=[0]), output=tmp_path / "s")
    monkeypatch.setattr(execution, "_execute_optimization", _mock)
    original_verify = publication.verify_run
    monkeypatch.setattr(publication, "verify_run", lambda *_args, **_kwargs: (_ for _ in ()).throw(OSError("interrupted")))
    with pytest.raises(StudyRunVerificationError):
        created.run()
    monkeypatch.setattr(publication, "verify_run", original_verify)

    recovered = vamos.load_study(created.root).resume()

    assert recovered.status == "completed"
    assert sum(event.event_type == "attempt_succeeded" for event in recovered.events) == 1
    row = recovered.summarize().rows[0]
    assert row.metrics is not None
    assert {name: row.metrics[name] for name in ("hv", "igd_plus")} == _expected(_run_root(recovered, row), "zdt1", 2)


def test_the_journal_carries_the_indicators_when_checkpoints_lag(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import vamos.experiment.study.execution as execution

    created = vamos.create_study(_spec(problems=["zdt1"], seeds=[0]), output=tmp_path / "s")
    monkeypatch.setattr(execution, "_execute_optimization", _mock)

    def crash_after_event(phase: str) -> None:
        if phase == "after_terminal_success_event":
            raise SystemExit(7)

    monkeypatch.setattr(execution, "_execution_phase", crash_after_event)
    with pytest.raises(SystemExit):
        created.run()
    monkeypatch.setattr(execution, "_execution_phase", lambda _phase: None)

    lagging = vamos.load_study(created.root)
    event = next(event for event in lagging.events if event.event_type == "attempt_succeeded")
    assert lagging.attempts[0].indicators == event.payload["indicators"]
    row = lagging.summarize().rows[0]
    assert row.metrics is not None
    expected = _expected(_run_root(lagging, row), "zdt1", 2)
    assert {name: row.metrics[name] for name in ("hv", "igd_plus")} == expected

    reconciled = lagging.resume()

    attempt = json.loads((reconciled.root / reconciled.tasks[0].attempts[0].path).read_text("utf-8"))
    assert attempt["indicators"] == {name: {"value": value, "reason": None} for name, value in expected.items()}
    assert reconciled.summarize().rows[0].metrics == row.metrics


def test_run_front_and_values_of_infeasible_and_empty_runs() -> None:
    from vamos.experiment.study.indicators import IndicatorPlan, run_front

    feasible = SimpleNamespace(
        result=OptimizationResult({"F": np.array([[0.2, 0.5], [0.3, 0.6], [0.1, 0.9]]), "G": np.array([[0.0], [-1.0], [2.0]])})
    )
    assert run_front(feasible).tolist() == [[0.2, 0.5]]

    report = vamos.plan_study(_spec(problems=["zdt1"], seeds=[0]))
    assert report.plan.indicators is not None
    plan = IndicatorPlan(report.plan.indicators, {report.task_ids[0]: "zdt1"})
    infeasible = SimpleNamespace(result=OptimizationResult({"F": np.array([[0.2, 0.5]]), "G": np.array([[1.0]])}))
    assert deep_thaw(plan.compute(report.task_ids[0], infeasible)) == {
        "hv": {"value": 0.0, "reason": None},
        "igd_plus": {"value": None, "reason": "NO_FEASIBLE_SOLUTION"},
    }


def test_planning_refuses_indicators_without_moocore(monkeypatch: pytest.MonkeyPatch) -> None:
    import vamos.foundation.quality_indicators.moocore_indicators as indicators

    monkeypatch.setattr(indicators, "has_moocore", lambda: False)
    with pytest.raises(InvalidStudySpecError) as caught:
        vamos.plan_study(_spec())
    assert (caught.value.field, caught.value.reason) == ("indicators", "INDICATOR_UNAVAILABLE")
    assert vamos.plan_study(_spec(indicators=[])).task_count == 4


def test_stored_policy_and_values_are_checked_on_load(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import vamos.experiment.study.execution as execution

    monkeypatch.setattr(execution, "_execute_optimization", _mock)
    completed = vamos.create_study(_spec(problems=["zdt1"], seeds=[0]), output=tmp_path / "s").run()
    loaded = vamos.load_study(completed.root)
    assert loaded.spec == completed.spec and loaded.plan.indicators == completed.plan.indicators

    stored = json.loads((completed.root / "study-spec.json").read_text("utf-8"))
    assert stored["indicators"] == {"names": ["hv", "igd_plus"], "reference_front": "vamos"}
    plan_path = completed.root / "plan.json"
    plan = json.loads(plan_path.read_text("utf-8"))
    plan["indicators"]["normalization"] = "ideal_nadir"
    plan_path.write_text(json.dumps(plan), encoding="utf-8")
    with pytest.raises(MalformedStudyError):
        vamos.load_study(completed.root)


def test_cli_reads_indicators_and_the_summary_reports_them(tmp_path: Path) -> None:
    fields = {
        "problems": ["zdt1"],
        "algorithms": ["nsgaii"],
        "seeds": [0],
        "max_evaluations": 1_200,
        "pop_size": 20,
        "engine": "numpy",
        "indicators": ["hv", "igd_plus"],
        "reference_front": "vamos",
    }
    (tmp_path / "study.json").write_text(json.dumps(fields), encoding="utf-8")

    def command(*args: str) -> dict[str, Any]:
        completed = subprocess.run(
            [sys.executable, "-m", "vamos.experiment.cli.main", "study", *args, "--json"],
            cwd=tmp_path,
            env=os.environ.copy(),
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=180,
            check=False,
        )
        assert completed.returncode == 0, completed.stderr
        return dict(json.loads(completed.stdout))

    planned = command("plan", "study.json")
    assert planned["payload"]["indicators"]["names"] == ["hv", "igd_plus"]
    command("create", "study.json", "--output", "s")
    command("run", "s")
    summary = command("summarize", "s")
    row = summary["payload"]["summary"]["rows"][0]
    study = vamos.load_study(tmp_path / "s")
    assert {name: row["metrics"][name] for name in ("hv", "igd_plus")} == _expected(_run_root(study, study.summarize().rows[0]), "zdt1", 2)


@pytest.mark.parametrize(
    ("F", "G", "expected"),
    [
        (np.array([[0.2, 0.5], [0.3, 0.6]]), np.array([0.0, 1.0]), [[0.2, 0.5]]),  # one constraint as a 1-D array
        (np.array([[0.2, 0.5], [0.1, 0.9]]), np.zeros((2, 0)), [[0.1, 0.9], [0.2, 0.5]]),  # no constraint column
        (np.array([[0.2, 0.5]]), np.array([[-1.0]]), [[0.2, 0.5]]),  # a single row
        (np.zeros((0, 2)), np.zeros((0, 1)), []),  # no solution at all
    ],
)
def test_run_front_takes_every_stored_shape_of_g(F: Any, G: Any, expected: list[list[float]]) -> None:
    from vamos.experiment.study.indicators import run_front

    front = run_front(SimpleNamespace(result=OptimizationResult({"F": F, "G": G})))

    assert front.shape[1] == 2
    assert sorted(front.tolist()) == expected


def test_a_run_without_solutions_has_hypervolume_0_and_no_distance() -> None:
    from vamos.experiment.study.indicators import IndicatorPlan

    report = vamos.plan_study(_spec(problems=["zdt1"], seeds=[0]))
    assert report.plan.indicators is not None
    plan = IndicatorPlan(report.plan.indicators, {report.task_ids[0]: "zdt1"})
    empty = SimpleNamespace(result=OptimizationResult({"F": np.zeros((0, 2)), "G": np.zeros((0, 1))}))

    assert deep_thaw(plan.compute(report.task_ids[0], empty)) == {
        "hv": {"value": 0.0, "reason": None},
        "igd_plus": {"value": None, "reason": "NO_FEASIBLE_SOLUTION"},
    }
