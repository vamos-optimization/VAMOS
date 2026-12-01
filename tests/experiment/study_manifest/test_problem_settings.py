"""Problem entries with their own settings in one study (development after 1.5.3)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

import vamos
from vamos.experiment.artifacts.models import deep_thaw
from vamos.experiment.study.errors import DuplicateStudyTaskError, InvalidStudySpecError, MalformedStudyError


def _spec(**changes: Any) -> vamos.StudySpec:
    values: dict[str, Any] = {
        "problems": ["zdt1", {"problem": "dtlz2", "n_obj": 3}],
        "algorithms": ["nsgaii", "spea2"],
        "seeds": [0, 1],
        "max_evaluations": 24,
        "pop_size": 8,
        "engine": "numpy",
    }
    values.update(changes)
    return vamos.StudySpec(**values)


def _problem_config(task: Any) -> dict[str, Any]:
    return dict(deep_thaw(task.resolved_run_spec)["problem"]["config"])


def test_entries_are_validated_and_stored_in_one_form() -> None:
    spec = _spec(problems=[" zdt1 ", {"problem": " dtlz2 ", "label": " dtlz2-3 ", "n_obj": 3, "n_var": None, "problem_kwargs": {}}])

    assert spec.problems[0] == "zdt1"
    assert deep_thaw(spec.problems[1]) == {"problem": "dtlz2", "label": "dtlz2-3", "n_obj": 3}
    assert spec.as_intent_dict()["matrix"]["problems"] == ["zdt1", {"problem": "dtlz2", "label": "dtlz2-3", "n_obj": 3}]


@pytest.mark.parametrize(
    ("entry", "field", "reason"),
    [
        ({"problem": "dtlz2", "n_objs": 3}, "problems[0].n_objs", "UNKNOWN_FIELD"),
        ({"n_obj": 3}, "problems[0].problem", "MISSING_FIELD"),
        ({"problem": ""}, "problems[0].problem", "INVALID_STUDY_SPEC"),
        ({"problem": "dtlz2", "n_obj": 0}, "problems[0].n_obj", "INVALID_STUDY_SPEC"),
        ({"problem": "dtlz2", "n_var": True}, "problems[0].n_var", "INVALID_STUDY_SPEC"),
        ({"problem": "dtlz2", "label": 5}, "problems[0].label", "INVALID_STUDY_SPEC"),
        ({"problem": "dtlz2", "problem_kwargs": [1]}, "problems[0].problem_kwargs", "INVALID_STUDY_SPEC"),
        ({"problem": "dtlz2", "problem_kwargs": {"x": float("nan")}}, "problems[0].problem_kwargs", "NON_FINITE_NUMBER"),
        (7, "problems[0]", "INVALID_STUDY_SPEC"),
    ],
)
def test_invalid_entries_are_rejected(entry: object, field: str, reason: str) -> None:
    with pytest.raises(InvalidStudySpecError) as caught:
        _spec(problems=[entry])
    assert (caught.value.field, caught.value.reason) == (field, reason)


def test_pl_023_zdt1_and_three_objective_dtlz2_plan_and_run_with_their_settings(tmp_path: Path) -> None:
    spec = _spec(problems=["zdt1", {"problem": "dtlz2", "n_obj": 3, "n_var": 12}])
    report = vamos.plan_study(spec)

    assert report.task_count == 2 * 2 * 2
    configs = {task.plan_index: _problem_config(task) for task in report.plan.tasks}
    for index in range(8):
        problem, n_obj, n_var = ("zdt1", 2, 30) if index < 4 else ("dtlz2", 3, 12)
        task = next(item for item in report.plan.tasks if item.plan_index == index)
        assert task.resolved_run_spec["problem"]["component_id"] == f"vamos.problem:{problem}@1"
        assert (configs[index]["n_obj"], configs[index]["n_var"]) == (n_obj, n_var)
    # The requested run records what each entry asked for, as an optimize() call with those arguments would.
    dtlz2 = next(task for task in report.plan.tasks if task.plan_index == 4)
    assert deep_thaw(dtlz2.requested_run)["problems"] == {"dtlz2": {"n_var": 12, "n_obj": 3}}

    completed = vamos.create_study(spec, output=tmp_path / "s").run()

    assert completed.status == "completed"
    summary = completed.summarize()
    assert [row.problem_label for row in summary.rows] == ["zdt1"] * 4 + ["dtlz2"] * 4
    for row in summary.rows:
        task = next(item for item in completed.plan.tasks if item.task_id == row.task_id)
        stored = vamos.load_run(tmp_path / "s" / Path(str(row.run_manifest_path)).parent)
        assert stored.manifest.resolved_spec["problem"] == deep_thaw(task.resolved_run_spec)["problem"]
        assert vamos.load_result(stored.root).F.shape[1] == (2 if row.problem_label == "zdt1" else 3)


def test_pl_023_one_problem_with_three_and_five_objectives_needs_labels(tmp_path: Path) -> None:
    entries: list[Any] = [{"problem": "dtlz2", "n_obj": 3}, {"problem": "dtlz2", "n_obj": 5}]
    with pytest.raises(InvalidStudySpecError) as caught:
        vamos.plan_study(_spec(problems=entries, algorithms=["nsgaii"]))
    assert (caught.value.reason, caught.value.field) == ("DUPLICATE_PROBLEM_LABEL", "problems[1].label")

    entries = [{"problem": "dtlz2", "n_obj": 3, "label": "dtlz2-3"}, {"problem": "dtlz2", "n_obj": 5, "label": "dtlz2-5"}]
    spec = _spec(problems=entries, algorithms=["nsgaii"], seeds=[4])
    report = vamos.plan_study(spec)

    assert report.task_count == 2
    assert sorted(_problem_config(task)["n_obj"] for task in report.plan.tasks) == [3, 5]
    created = vamos.create_study(spec, output=tmp_path / "s")
    assert created.plan_id == report.plan_id
    rows = created.summarize().rows
    assert [(row.problem_label, row.state) for row in rows] == [("dtlz2-3", "pending"), ("dtlz2-5", "pending")]
    for row in rows:
        task = next(item for item in created.plan.tasks if item.task_id == row.task_id)
        assert _problem_config(task)["n_obj"] == int(str(row.problem_label)[-1])
    completed = created.run()
    assert completed.status == "completed"
    assert [row.problem_label for row in completed.summarize().rows] == ["dtlz2-3", "dtlz2-5"]


def test_study_wide_values_apply_to_entries_that_do_not_set_their_own() -> None:
    spec = vamos.StudySpec(
        problems=["zcat1", {"problem": "zcat2", "n_var": 12, "problem_kwargs": {"level": 3, "bias": True}}],
        algorithms=["nsgaii"],
        seeds=[0],
        max_evaluations=24,
        pop_size=8,
        n_var=10,
        n_obj=3,
        problem_kwargs={"level": 2},
    )
    configs = {task.plan_index: _problem_config(task) for task in vamos.plan_study(spec).plan.tasks}

    assert {key: configs[0][key] for key in ("n_var", "n_obj", "level")} == {"n_var": 10, "n_obj": 3, "level": 2}
    assert "bias" not in configs[0]
    # The entry's n_var replaces the study's, its problem_kwargs apply over the study's key by key, and n_obj stays.
    assert {key: configs[1][key] for key in ("n_var", "n_obj", "level", "bias")} == {"n_var": 12, "n_obj": 3, "level": 3, "bias": True}


def test_an_entry_without_settings_plans_as_the_name() -> None:
    named = vamos.plan_study(_spec(problems=["zdt1"]))
    entry = vamos.plan_study(_spec(problems=[{"problem": "zdt1"}]))
    labelled = vamos.plan_study(_spec(problems=[{"problem": "zdt1", "label": "ZDT1 (30 variables)"}]))

    assert named.plan_id == entry.plan_id == labelled.plan_id
    assert named.task_ids == entry.task_ids == labelled.task_ids


def test_duplicate_plain_problems_remain_duplicate_tasks() -> None:
    with pytest.raises(DuplicateStudyTaskError):
        vamos.plan_study(_spec(problems=["zdt1", "zdt1"]))
    with pytest.raises(DuplicateStudyTaskError):
        vamos.plan_study(_spec(problems=["zdt1", {"problem": "zdt1", "label": "again"}]))


def test_stored_entries_load_unchanged_and_tampering_is_refused(tmp_path: Path) -> None:
    spec = _spec(problems=[{"problem": "dtlz2", "n_obj": 4, "label": "dtlz2-4"}], algorithms=["nsgaii"], seeds=[0])
    root = tmp_path / "s"
    created = vamos.create_study(spec, output=root)
    stored = json.loads((root / "study-spec.json").read_text(encoding="utf-8"))

    assert stored["matrix"]["problems"] == [{"label": "dtlz2-4", "n_obj": 4, "problem": "dtlz2"}]
    loaded = vamos.load_study(root)
    assert loaded.spec == created.spec
    assert vamos.plan_study(loaded.spec).plan_id == created.plan_id

    stored["matrix"]["problems"][0]["n_objs"] = 4
    (root / "study-spec.json").write_text(json.dumps(stored), encoding="utf-8")
    with pytest.raises(MalformedStudyError):
        vamos.load_study(root)


def test_cli_plans_and_creates_entries_from_json(tmp_path: Path) -> None:
    fields = {
        "problems": ["zdt1", {"problem": "dtlz2", "n_obj": 5, "label": "dtlz2-5"}],
        "algorithms": ["nsgaii"],
        "seeds": [0],
        "max_evaluations": 24,
        "pop_size": 8,
        "engine": "numpy",
    }
    config = tmp_path / "study.json"
    config.write_text(json.dumps(fields), encoding="utf-8")

    def command(*args: str) -> dict[str, Any]:
        completed = subprocess.run(
            [sys.executable, "-m", "vamos.experiment.cli.main", "study", *args, "--json"],
            cwd=tmp_path,
            env=os.environ.copy(),
            timeout=120,
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        assert completed.returncode == 0, completed.stderr
        return dict(json.loads(completed.stdout))

    expected = vamos.plan_study(vamos.StudySpec(**fields))
    planned = command("plan", str(config))
    created = command("create", str(config), "--output", "s")

    assert planned["plan_id"] == created["plan_id"] == expected.plan_id
    assert planned["payload"]["task_ids"] == list(expected.task_ids)
    assert [row.problem_label for row in vamos.load_study(tmp_path / "s").summarize().rows] == ["zdt1", "dtlz2-5"]


def test_derived_analysis_measures_each_label_apart(tmp_path: Path) -> None:
    from vamos.experiment.study_analysis import SummarySource, derive_summary_rows

    entries: list[Any] = [
        {"problem": "zcat1", "problem_kwargs": {"level": 1}, "label": "zcat1-level1"},
        {"problem": "zcat1", "problem_kwargs": {"level": 2}, "label": "zcat1-level2"},
    ]
    completed = vamos.create_study(_spec(problems=entries, algorithms=["nsgaii"]), output=tmp_path / "s").run()
    rows = derive_summary_rows([SummarySource(completed.root, completed.summarize(), {})])

    assert [row["problem"] for row in rows] == ["zcat1-level1"] * 2 + ["zcat1-level2"] * 2
    # Each entry gets the hypervolume reference point of its own runs, not one shared by both settings.
    references = {row["problem"]: row["hv_reference"] for row in rows}
    assert references["zcat1-level1"] != references["zcat1-level2"]
    assert len({row["hv_reference"] for row in rows if row["problem"] == "zcat1-level1"}) == 1


def test_summary_csv_names_each_entry(tmp_path: Path) -> None:
    import csv

    from vamos.experiment.cli.study_summary_output import write_summary

    entries: list[Any] = [{"problem": "dtlz2", "n_obj": 3, "label": "dtlz2-3"}, {"problem": "dtlz2", "n_obj": 5, "label": "dtlz2-5"}]
    created = vamos.create_study(_spec(problems=entries, algorithms=["nsgaii"], seeds=[0]), output=tmp_path / "s")
    write_summary(created.summarize(), tmp_path / "summary.csv", output_format="csv")

    with (tmp_path / "summary.csv").open(encoding="utf-8", newline="") as handle:
        table = list(csv.DictReader(handle))
    assert [(row["problem_id"], row["problem_label"]) for row in table] == [
        ("vamos.problem:dtlz2@1", "dtlz2-3"),
        ("vamos.problem:dtlz2@1", "dtlz2-5"),
    ]


def test_one_label_on_problems_of_two_studies_is_two_groups(tmp_path: Path) -> None:
    from vamos.experiment.study_analysis import SummarySource, derive_summary_rows

    def source(problem: str) -> SummarySource:
        spec = _spec(problems=[{"problem": problem, "label": "test"}], algorithms=["nsgaii"])
        completed = vamos.create_study(spec, output=tmp_path / problem).run()
        return SummarySource(completed.root, completed.summarize(), {"study": problem})

    zdt1, zdt2 = source("zdt1"), source("zdt2")
    together = derive_summary_rows([zdt1, zdt2])

    # Labels are unique within a study only: each problem keeps the references of its own runs.
    for study in (zdt1, zdt2):
        alone = derive_summary_rows([study])
        rows = [row for row in together if row["study"] == study.annotations["study"]]
        assert [row["hv_reference"] for row in rows] == [row["hv_reference"] for row in alone]
        assert [row["hv"] for row in rows] == [row["hv"] for row in alone]
    assert {row["problem"] for row in together} == {"test"}
