"""Studio and analysis readers keep the problem entries of a study apart by their labels (development after 1.5.3)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from vamos.study_artifacts import Study, StudySpec, create_study
from vamos.ux.studio.comparison import IGD_PLUS, load_comparison_data
from vamos.ux.studio.comparison_export import saes_csv
from vamos.ux.studio.services import load_studio_data

pytest.importorskip("scipy")


def _completed(root: Path, problems: list[object]) -> Study:
    spec = StudySpec(problems=problems, algorithms=["nsgaii"], seeds=[0, 1], max_evaluations=24, pop_size=8, engine="numpy")
    return create_study(spec, output=root).run()


@pytest.fixture(scope="module")
def objectives_study(tmp_path_factory: pytest.TempPathFactory) -> Study:
    """DTLZ2 with three and with four objectives, which the component name alone does not tell apart."""
    entries: list[object] = [
        {"problem": "dtlz2", "n_obj": 3, "label": "dtlz2-3obj"},
        {"problem": "dtlz2", "n_obj": 4, "n_var": 13, "label": "dtlz2-4obj"},
    ]
    return _completed(tmp_path_factory.mktemp("labels") / "s", entries)


def test_studio_groups_runs_and_fronts_by_problem_label(objectives_study: Study) -> None:
    runs, fronts = load_studio_data(objectives_study.root)

    assert sorted({run.problem_name for run in runs}) == ["dtlz2-3obj", "dtlz2-4obj"]
    assert {(front.problem_name, front.points_F.shape[1]) for front in fronts} == {("dtlz2-3obj", 3), ("dtlz2-4obj", 4)}


def test_studio_keeps_entries_of_equal_dimensions_apart(tmp_path: Path) -> None:
    entries: list[object] = [
        {"problem": "zcat1", "problem_kwargs": {"level": 1}, "label": "zcat1-level1"},
        {"problem": "zcat1", "problem_kwargs": {"level": 2}, "label": "zcat1-level2"},
    ]
    runs, fronts = load_studio_data(_completed(tmp_path / "s", entries).root)

    assert [run.problem_name for run in runs] == ["zcat1-level1"] * 2 + ["zcat1-level2"] * 2
    assert sorted(front.problem_name for front in fronts) == ["zcat1-level1", "zcat1-level2"]


def test_comparison_measures_each_label_against_its_problem_reference_front(objectives_study: Study) -> None:
    data = load_comparison_data(objectives_study.root)

    assert data.problems == ("dtlz2-3obj", "dtlz2-4obj")
    # The label groups the runs; the problem's registry name still finds its packaged front.
    for problem in data.problems:
        values = data.values[IGD_PLUS][(problem, "NSGA-II")]
        assert len(values) == 2 and np.isfinite(values).all()
    # The SAES export follows the comparison's problems.
    exported = saes_csv(data)
    assert "dtlz2-3obj" in exported and "dtlz2-4obj" in exported


def test_summary_dataframe_groups_by_problem_label(objectives_study: Study) -> None:
    pytest.importorskip("pandas")
    from vamos.ux.analysis.tuning_viz import study_summary_to_dataframe

    frame = study_summary_to_dataframe(objectives_study.summarize())

    assert list(frame["problem"]) == ["dtlz2-3obj"] * 2 + ["dtlz2-4obj"] * 2
    assert set(frame["problem_id"]) == {"vamos.problem:dtlz2@1"}


def test_plain_studies_keep_their_problem_names(tmp_path: Path) -> None:
    runs, fronts = load_studio_data(_completed(tmp_path / "s", ["zdt1"]).root)

    assert {run.problem_name for run in runs} == {front.problem_name for front in fronts} == {"zdt1"}


@pytest.fixture(scope="module")
def contenders_study(tmp_path_factory: pytest.TempPathFactory) -> Study:
    """Two configurations of NSGA-II, which the algorithm's component name alone does not tell apart."""
    algorithms = {"nsgaii-sbx": {"algorithm": "nsgaii"}, "nsgaii-de": {"algorithm": "nsgaii", "config": {"crossover": ["de", {}]}}}
    spec = StudySpec(problems=["zdt1"], algorithms=algorithms, seeds=[0, 1], max_evaluations=24, pop_size=8, engine="numpy")
    return create_study(spec, output=tmp_path_factory.mktemp("contenders") / "s").run()


def test_studio_and_comparison_group_runs_by_contender(contenders_study: Study) -> None:
    runs, fronts = load_studio_data(contenders_study.root)

    assert [run.algorithm_name for run in runs] == ["nsgaii-de"] * 2 + ["nsgaii-sbx"] * 2
    assert sorted(front.algorithm_name for front in fronts) == ["nsgaii-de", "nsgaii-sbx"]
    data = load_comparison_data(contenders_study.root)
    assert len(data.algorithms) == 2
    assert all(len(data.values[IGD_PLUS][("zdt1", algorithm)]) == 2 for algorithm in data.algorithms)


def test_analysis_rows_name_the_contender(contenders_study: Study) -> None:
    pytest.importorskip("pandas")
    from vamos.experiment.study_analysis import SummarySource, derive_summary_rows
    from vamos.ux.analysis.tuning_viz import study_summary_to_dataframe

    expected = ["nsgaii-de"] * 2 + ["nsgaii-sbx"] * 2
    assert list(study_summary_to_dataframe(contenders_study.summarize())["algorithm"]) == expected
    rows = derive_summary_rows([SummarySource(contenders_study.root, contenders_study.summarize(), {})])
    assert [row["algorithm"] for row in rows] == expected


def test_auto_keeps_the_name_of_the_algorithm_it_resolves(tmp_path: Path) -> None:
    spec = StudySpec(problems=["zdt1"], algorithms=["auto"], seeds=[0], max_evaluations=24, pop_size=8, engine="numpy")
    runs, _ = load_studio_data(create_study(spec, output=tmp_path / "s").run().root)

    assert [run.algorithm_name for run in runs] == ["nsgaii"]


def test_case_distinct_contender_names_stay_apart_in_every_studio_view(tmp_path: Path) -> None:
    from vamos.ux.studio.data import build_fronts
    from vamos.ux.studio.ranking import front_summary_rows, rank_fronts
    from vamos.ux.studio.study_progress import study_hypervolume

    # Studio's display names would make "tuned" and "TUNED" both TUNED, and "nsgaii" and "NSGA-II" both NSGA-II.
    sbx = ["sbx", {"prob": 1.0, "eta": 5.0}]
    algorithms = {
        "nsgaii": {"algorithm": "nsgaii"},
        "NSGA-II": {"algorithm": "nsgaii", "config": {"crossover": ["de", {}]}},
        "tuned": {"algorithm": "nsgaii", "config": {"crossover": sbx}},
        "TUNED": {"algorithm": "nsgaii", "config": {"crossover": sbx, "mutation": ["pm", {"prob": 0.5, "eta": 5.0}]}},
    }
    names = sorted(algorithms)
    spec = StudySpec(problems=["zdt1"], algorithms=algorithms, seeds=[0, 1], max_evaluations=24, pop_size=8, engine="numpy")
    root = create_study(spec, output=tmp_path / "s").run().root

    data = load_comparison_data(root)
    assert sorted(data.algorithms) == names
    assert all(len(data.values[IGD_PLUS][("zdt1", name)]) == 2 for name in names)
    assert sorted({line.split(",")[0] for line in saes_csv(data).splitlines()[1:]}) == names
    summary, _ = study_hypervolume(root)
    assert sorted(str(row["Algorithm"]) for row in summary) == names
    _, fronts = load_studio_data(root)
    assert sorted(str(row["Algorithm"]) for row in front_summary_rows(fronts)) == names
    assert sorted({str(row["Algorithm"]) for row in rank_fronts(fronts, method="knee", top_k=1).rows}) == names
    assert len(build_fronts(load_studio_data(root)[0])) == 4


def test_study_progress_names_failures_as_the_runs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import vamos.experiment.study.execution as execution
    from vamos.ux.studio.study_progress import study_hypervolume, study_progress

    original = execution._execute_optimization

    def fail_seed_one(reconstructed: object, *, root: Path) -> object:
        if getattr(reconstructed, "seed", None) == 1:
            raise RuntimeError("transient objective failure")
        return original(reconstructed, root=root)

    monkeypatch.setattr(execution, "_execute_optimization", fail_seed_one)
    spec = StudySpec(
        problems=[{"problem": "zdt1", "label": "zdt1-30"}],
        algorithms={"NSGA-II-de": {"algorithm": "nsgaii", "config": {"crossover": ["de", {}]}}},
        seeds=[0, 1],
        max_evaluations=24,
        pop_size=8,
        engine="numpy",
        on_error="continue",
    )
    root = create_study(spec, output=tmp_path / "s").run().root

    progress = study_progress(root)
    assert [(row.problem, row.algorithm, row.seed) for row in progress.failures] == [("zdt1-30", "NSGA-II-de", 1)]
    summary, _ = study_hypervolume(root, progress.failures)
    assert [(row["Problem"], row["Algorithm"], row["Runs"], row["Failed"]) for row in summary] == [("zdt1-30", "NSGA-II-de", 1, 1)]
