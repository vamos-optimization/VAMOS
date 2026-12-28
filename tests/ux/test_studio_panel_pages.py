"""Tests for the Panel pages of VAMOS Studio."""

from __future__ import annotations

import contextlib
import io
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import vamos

pytest.importorskip("panel")

from vamos.ux.panel import app as studio_app  # noqa: E402
from vamos.ux.panel.components.algorithm_config import CUSTOM_MODE, AlgorithmConfigurator  # noqa: E402
from vamos.ux.panel.launcher import _build_panel_command  # noqa: E402
from vamos.ux.panel.pages import batch, experiment, results, welcome  # noqa: E402
from vamos.ux.panel.shell import PAGES  # noqa: E402

pytestmark = pytest.mark.studio


@pytest.mark.parametrize("phase", ["stopping", "stopped", "lost"])
def test_batch_stop_reports_the_worker_status(phase: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from vamos.ux.studio.study_jobs import JobStatus
    from vamos.ux.studio.study_progress import StudyProgress

    status = JobStatus(phase)  # type: ignore[arg-type]
    state = batch.BatchState()
    state.progress = StudyProgress(root=tmp_path / "study", study_id="id", state="running", counts={"tasks": 2})
    monkeypatch.setattr(batch, "stop_job", lambda _path: status)
    monkeypatch.setattr(state, "refresh", lambda **_kwargs: None)

    state.stop()

    assert state.job is status
    assert not state.actions.stop
    if phase == "stopped":
        assert state.status.startswith("Stopped ")
    elif phase == "stopping":
        assert state.status.startswith("Stop requested ")
        assert "waiting" in state.status
    else:
        assert "without reporting an outcome" in state.status
        assert state.status_kind == "warning"


def test_every_registered_page_has_a_renderer_and_opens() -> None:
    app = studio_app.StudioApp()

    assert set(PAGES) == set(studio_app.PAGE_RENDERERS)
    for slug in PAGES:
        view = app._load_page(slug)
        assert type(view).__name__ != "Alert", f"page {slug} failed to open: {getattr(view, 'object', '')}"


def test_studio_has_no_problem_builder() -> None:
    import importlib.util

    # The Problem Builder, which ran Python typed or drafted by an LLM, was removed with its modules.
    assert "problem_builder" not in PAGES
    assert "Problem Builder" not in welcome.welcome_markdown()
    for module in ("vamos.ux.panel.pages.problem_builder", "vamos.ux.studio.problem_builder_backend", "vamos.ux.studio._studio_llm"):
        assert importlib.util.find_spec(module) is None, module


def test_welcome_lists_every_page() -> None:
    text = welcome.welcome_markdown()

    for slug, (label, _summary) in PAGES.items():
        if slug != "welcome":
            assert label in text


def test_launcher_serves_the_app_module_with_its_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    served: dict[str, Any] = {}

    def fake_serve(panels: dict[str, Any], **kwargs: Any) -> None:
        served.update(kwargs, template=panels["app"]())

    command = _build_panel_command("studies/x", ["--allow-websocket-origin=host:5010"], port=5010, show=False)
    monkeypatch.setattr(studio_app.pn, "serve", fake_serve)

    assert command[1:3] == ["-m", "vamos.ux.panel.app"]
    assert studio_app.serve(command[3:]) == 0
    assert served["port"] == 5010
    assert served["show"] is False
    assert "host:5010" in served["websocket_origin"]
    assert type(served["template"]).__name__ == "FastListTemplate"


def test_ipv6_loopback_is_served_through_localhost(monkeypatch: pytest.MonkeyPatch) -> None:
    served: dict[str, Any] = {}
    monkeypatch.setattr(studio_app.pn, "serve", lambda panels, **kwargs: served.update(kwargs))

    studio_app.serve(["--address=::1", "--port=5010"])

    assert served["websocket_origin"] == ["localhost:5010"]


def _served_origins(monkeypatch: pytest.MonkeyPatch, *argv: str) -> list[str]:
    captured: dict[str, Any] = {}
    monkeypatch.setattr(studio_app.pn, "serve", lambda *args, **kwargs: captured.update(kwargs))
    studio_app.serve(list(argv))
    return list(captured["websocket_origin"])


def test_wildcard_binding_accepts_browsers_that_use_this_computers_name(monkeypatch: pytest.MonkeyPatch) -> None:
    import socket

    origins = _served_origins(monkeypatch, "--address=0.0.0.0", "--port=5010", "--allow-remote-binding")

    assert f"{socket.gethostname()}:5010".lower() in [origin.lower() for origin in origins]
    assert "localhost:5010" in origins
    assert "0.0.0.0:5010" not in origins  # No browser sends a wildcard address as its origin.


def test_specific_bindings_keep_a_narrow_websocket_allowlist(monkeypatch: pytest.MonkeyPatch) -> None:
    origins = _served_origins(
        monkeypatch, "--address=192.168.1.20", "--port=5010", "--allow-remote-binding", "--allow-websocket-origin=studio.example.org:443"
    )

    assert origins == ["localhost:5010", "studio.example.org:443", "192.168.1.20:5010"]


def test_launcher_documents_and_forwards_extra_websocket_origins() -> None:
    from vamos.ux.panel import launcher

    help_text = io.StringIO()
    with contextlib.redirect_stdout(help_text), pytest.raises(SystemExit):
        launcher.main(["--help"])
    command = _build_panel_command("results", ["--allow-websocket-origin=studio.example.org:443"])

    assert "--allow-websocket-origin" in help_text.getvalue()
    assert "--allow-websocket-origin=studio.example.org:443" in command


def test_app_module_rejects_unknown_server_options() -> None:
    with pytest.raises(SystemExit):
        studio_app.parse_serve_args(["--autoreload-everything"])


def test_configurator_offers_only_algorithms_for_the_encoding() -> None:
    configurator = AlgorithmConfigurator()

    configurator.set_problem(encoding="binary", n_var=30, n_obj=2)

    assert "smpso" not in configurator.algorithm.options.values()
    assert configurator.selected_algorithm == "nsgaii"


def test_a_new_population_gives_the_untouched_controls_their_new_defaults() -> None:
    # SPEA2's archive follows the population: an untouched control follows it, an edited one keeps the edit.
    configurator = AlgorithmConfigurator(algorithm="spea2", pop_size=40)
    configurator.mode.value = CUSTOM_MODE
    assert configurator.values()["archive_size"] == 40

    configurator.pop_size.value = 60

    assert configurator.values()["archive_size"] == 60
    assert configurator.resolve().changed == ()
    assert configurator.resolve().config.to_dict()["archive_size"] == 60

    configurator.set_values({"archive_size": 100})
    configurator.pop_size.value = 80

    assert configurator.values()["archive_size"] == 100
    assert configurator.resolve().config.to_dict()["archive_size"] == 100


@pytest.mark.parametrize("algorithm", ["spea2", "smpso"])
def test_an_edit_survives_a_population_whose_default_matches_it(algorithm: str) -> None:
    # An archive of 100 chosen at population 40 is the default at population 100; it must still be the user's
    # choice at 80, not follow the population.
    configurator = AlgorithmConfigurator(algorithm=algorithm, pop_size=40)
    configurator.mode.value = CUSTOM_MODE
    configurator.set_values({"archive_size": 100})

    configurator.pop_size.value = 100
    configurator.pop_size.value = 80

    assert configurator.values()["archive_size"] == 100
    assert configurator.resolve().config.to_dict()["archive_size"] == 100


def test_a_new_algorithm_forgets_the_edits_of_the_previous_one() -> None:
    configurator = AlgorithmConfigurator(algorithm="spea2", pop_size=40)
    configurator.mode.value = CUSTOM_MODE
    configurator.set_values({"archive_size": 100})

    configurator.algorithm.value = "smpso"
    configurator.pop_size.value = 60

    assert configurator.values()["archive_size"] == 60


def test_experiment_runs_with_the_customized_configuration(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, Any] = {}

    def fake_run(problem: Any, **kwargs: Any) -> dict[str, Any]:
        captured.update(kwargs)
        kwargs["live_viz"].on_generation(0, F=np.array([[0.0, 1.0]]))
        return {"F": np.array([[0.0, 1.0]])}

    monkeypatch.setattr(experiment, "_run_algorithm", fake_run)
    state = experiment.ExperimentState()
    state.configurator.mode.value = CUSTOM_MODE
    state.configurator.set_values({"crossover": "blx_alpha", "selection": "random"})

    state.run_experiment()

    config = captured["algorithm_config"].to_dict()
    assert config["crossover"][0] == "blx_alpha"
    assert config["selection"][0] == "random"
    assert "customized configuration" in state.status
    assert len(state.generation_history) == 1


def test_experiment_problem_change_updates_the_algorithm_form() -> None:
    state = experiment.ExperimentState()

    state.problem_name = "dtlz2"

    assert state.configurator.form is not None
    assert state.configurator.form.n_obj == 3
    assert "3 objectives" in state.problem_info


def _run_in_process(spec: Any, output: Path) -> Any:
    """Stand-in for the background runner: create the study and run it here."""
    vamos.create_study(spec, output=output).run()
    return studio_app.pn  # any value; the page only refreshes afterwards


def test_batch_plans_creates_and_monitors_a_study(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(batch, "create_and_start", _run_in_process)
    state = batch.BatchState(
        study_dir=str(tmp_path), algorithms=["nsgaii", "spea2"], problems=["zdt1"], n_runs=2, max_evaluations=400, batch_name="b1"
    )

    state.check()
    assert state.plan_valid and "4 runs" in state.plan_text
    state.launch()

    assert state.status_kind == "success"
    assert state.selected == str((tmp_path / "b1").resolve())
    assert state.progress.state == "completed"
    assert state.actions.open_results and not state.actions.stop
    assert {row["Algorithm"] for row in state.summary} == {"NSGA-II", "SPEA2"}
    assert state.summary_csv().getvalue().startswith("Problem,Algorithm,Runs")
    assert r"\begin{tabular}" in state.summary_tex().getvalue()
    assert "b1" in batch.progress_markdown(state.progress)


@pytest.mark.parametrize("name", ["../b1", "..", "a/../../b1"])
def test_batch_refuses_a_name_that_leads_out_of_its_folder(name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    started: list[Path] = []
    monkeypatch.setattr(batch, "create_and_start", lambda spec, output: started.append(output))
    base = tmp_path / "studies"
    state = batch.BatchState(study_dir=str(base), algorithms=["nsgaii"], problems=["zdt1"], max_evaluations=400, batch_name=name)

    state.check()
    assert not state.plan_valid
    assert f"Batch folder name {name!r} leads to " in state.plan_text and "outside the output folder" in state.plan_text
    state.launch()

    assert started == []
    assert state.status_kind == "warning"
    assert list(tmp_path.iterdir()) == []


def test_batch_refuses_an_impossible_plan(tmp_path: Path) -> None:
    # RVEA needs one individual per reference vector, and no set of three-objective vectors has 5001: no lattice
    # (4950 or 5050 do), and (VAMOS 1.6.0) the Riesz s-energy set places at most 5000.
    state = batch.BatchState(study_dir=str(tmp_path), algorithms=["rvea"], problems=["dtlz2"], default_population=False, pop_size=5001)

    state.launch()

    assert not state.plan_valid
    assert state.status_kind == "warning"
    assert not any(tmp_path.iterdir())


def test_batch_lists_existing_studies_and_their_failures(tmp_path: Path) -> None:
    # MOEA/D reads W3D_40.dat from a weight directory that lacks it, and no lattice has 40 vectors, so its task fails.
    weights = tmp_path / "weights"
    weights.mkdir()
    options = {"moead": {"weight_vectors": {"path": str(weights), "divisions": None}}}
    spec = vamos.StudySpec(
        problems=["dtlz2"],
        algorithms=["moead"],
        seeds=[0],
        pop_size=40,
        max_evaluations=200,
        engine="numpy",
        on_error="continue",
        algorithm_configs=options,
    )
    studies = tmp_path / "studies"
    vamos.create_study(spec, output=studies / "failing").run()

    state = batch.BatchState(study_dir=str(studies))
    state.refresh_studies()

    assert list(state.study_options().values()) == [str((studies / "failing").resolve())]
    assert state.progress.state == "completed_with_failures"
    assert state.actions.retry_failed  # The study classifies this execution failure as retryable.
    assert state.progress.failures[0].label() == "dtlz2 / MOEA/D, seed 0"


def test_app_hands_a_batch_to_explore_results_and_stops_page_work(tmp_path: Path) -> None:
    study = vamos.create_study(
        vamos.StudySpec(problems=["zdt1"], algorithms=["nsgaii"], seeds=[0], pop_size=8, max_evaluations=40, engine="numpy"),
        output=tmp_path / "done",
    ).run()
    app = studio_app.StudioApp(study_dir=str(tmp_path))
    stopped: list[str] = []
    app.on_page_exit(lambda: stopped.append("batch"))

    app.open_results(str(study.root))

    assert stopped == ["batch"]
    assert app.page == "results"
    assert app.focus_study == ""


def test_results_reports_a_missing_study_instead_of_showing_demo_data(tmp_path: Path) -> None:
    state = results.ResultsState(study_dir=str(tmp_path / "missing"))

    state.load_data()

    assert state.status_kind == "danger"
    assert state.fronts == []


def test_results_finds_loads_and_exports_a_study(tmp_path: Path) -> None:
    spec = vamos.StudySpec(problems=["zdt1"], algorithms=["nsgaii"], seeds=[0], pop_size=8, max_evaluations=40, engine="numpy")
    vamos.create_study(spec, output=tmp_path / "study").run()
    state = results.ResultsState(study_dir=str(tmp_path))

    state.find_studies()
    state.load_data()

    assert state.selected_study == str((tmp_path / "study").resolve())
    assert state.problem == "zdt1"
    exported = state.ranking_csv().getvalue().splitlines()
    assert exported[0].startswith("Problem,Algorithm,Rank,Score")
    assert len(exported) - 1 == len(state.ranking().rows)


def test_results_labels_demo_data() -> None:
    state = results.ResultsState()

    state.load_demo()

    assert state.source == "demo"
    assert state.status_kind == "warning"


def test_results_explains_a_study_without_completed_runs(tmp_path: Path) -> None:
    # MOEA/D reads W3D_40.dat from a weight directory that lacks it, and no lattice has 40 vectors, so this single task fails and the study pauses.
    weights = tmp_path / "weights"
    weights.mkdir()
    options = {"moead": {"weight_vectors": {"path": str(weights), "divisions": None}}}
    spec = vamos.StudySpec(
        problems=["dtlz2"], algorithms=["moead"], seeds=[0], pop_size=40, max_evaluations=200, engine="numpy", algorithm_configs=options
    )
    vamos.create_study(spec, output=tmp_path / "paused").run()
    state = results.ResultsState(study_dir=str(tmp_path / "paused"))

    state.load_data()

    assert state.status_kind == "warning"
    assert "1 failed" in state.status
    assert "vamos study inspect" in state.status
    assert "vamos study resume" not in state.status  # It would do nothing: no task is pending.


_RESUME, _RETRY = "continue it with `vamos study resume`", "retry its failed tasks with `vamos study retry --failed`"
_WAIT = f"wait for the process that runs it or, if that process has ended, {_RESUME}"


@pytest.mark.parametrize(
    ("outcome", "on_error", "steps"),
    [
        ("not run", "fail_fast", "Inspect it with `vamos study inspect` and start it with `vamos study run`."),
        ("cancelled", "fail_fast", "Inspect it with `vamos study inspect`."),
        ("killed", "continue", f"Inspect it with `vamos study inspect` and {_WAIT}."),
        ("interrupted", "continue", f"Inspect it with `vamos study inspect` and {_RESUME}."),
        ("transient", "continue", f"Inspect it with `vamos study inspect` and {_RETRY}."),
        ("transient", "fail_fast", f"Inspect it with `vamos study inspect`, {_RESUME} and {_RETRY}."),
        ("deterministic", "continue", "Inspect it with `vamos study inspect`."),
        ("deterministic", "fail_fast", f"Inspect it with `vamos study inspect` and {_RESUME}."),
    ],
)
def test_results_advises_the_commands_that_the_state_of_a_study_allows(
    outcome: str, on_error: Any, steps: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import vamos.experiment.study.execution as execution
    from vamos.exceptions import ConfigurationError

    errors = {"transient": RuntimeError("transient"), "deterministic": ConfigurationError("not valid")}

    def fail(*_args: Any, **_kwargs: Any) -> Any:
        raise errors.get(outcome, SystemExit(9))

    monkeypatch.setattr(execution, "_execute_optimization", fail)
    spec = vamos.StudySpec(problems=["zdt1"], algorithms=["nsgaii"], seeds=[0, 1], pop_size=4, max_evaluations=8, on_error=on_error)
    study = vamos.create_study(spec, output=tmp_path / "study")
    if outcome == "cancelled":
        study.cancel()
    elif outcome in errors:
        study.run()
    elif outcome != "not run":
        with pytest.raises(SystemExit):
            study.run()
        if outcome == "interrupted":
            vamos.load_study(study.root).retry()  # Without failed tasks, it only records the interruption.
    state = results.ResultsState(study_dir=str(tmp_path / "study"))

    state.load_data()

    assert state.status_kind == "warning"
    assert state.status.endswith(f"pending. {steps}")
    assert ("1 interrupted, 1 pending" in state.status) == ("interrupted" in state.status) == (outcome == "interrupted")


def test_compare_page_analyzes_a_study(tmp_path: Path) -> None:
    from vamos.ux.panel.pages import compare

    spec = vamos.StudySpec(
        problems=["zdt1"], algorithms=["nsgaii", "spea2"], seeds=[0, 1, 2], pop_size=8, max_evaluations=80, engine="numpy"
    )
    study = vamos.create_study(spec, output=tmp_path / "pair").run()
    state = compare.CompareState(study_dir=str(tmp_path))

    state.refresh_studies()

    assert state.selected == str(study.root.resolve())
    assert state.pivot == "NSGA-II" and state.status_kind == "success"
    assert "smallest possible p-value" in state.power_warning()
    for view in (compare.verdict_view, compare.comparisons_view, compare.ranking_view, compare.cost_view):
        assert type(view(state)).__name__ == "Column"
    for view in (compare.effect_view, compare.distribution_view, compare.fronts_view, compare.attainment_view):
        assert type(view(state)).__name__ == "Plotly"
    assert r"\begin{tabular}" in state.comparison_tex().getvalue()
    assert state.comparisons_csv().getvalue().startswith("Problem,Algorithm,Pivot")


def test_compare_page_annotates_runs_without_feasible_solutions() -> None:
    from vamos.ux.panel.pages import compare
    from vamos.ux.studio.batch import BatchRun
    from vamos.ux.studio.comparison import HV, IGD_PLUS, ComparisonData

    front = np.array([[0.0, 1.0], [1.0, 0.0]])
    runs = tuple(
        BatchRun("zdt1", name, seed, front, np.full((2, 1), -1.0 if name == "A" or seed == 0 else 1.0))
        for name in ("A", "B")
        for seed in range(3)
    )
    values = {
        HV: {("zdt1", "A"): np.array([0.8, 0.7, 0.9]), ("zdt1", "B"): np.array([0.95, 0.0, 0.0])},
        IGD_PLUS: {("zdt1", "A"): np.array([0.1, 0.2, 0.15]), ("zdt1", "B"): np.array([0.01, np.inf, np.inf])},
    }
    state = compare.CompareState()
    state.pivot, state.indicator, state.problem = "A", IGD_PLUS, "zdt1"
    state.data = ComparisonData(Path("study"), ("zdt1",), ("A", "B"), runs, values)

    verdict = compare.verdict_view(state)
    distribution = compare.distribution_view(state)
    fronts = compare.fronts_view(state)

    assert "2 of 6 runs found no feasible solution" in verdict[0].object
    assert "zdt1 · B: 2 of 3" in distribution[0].object and type(distribution[1]).__name__ == "Plotly"
    assert "median run of B has no feasible solution" in fronts[0].object
    assert "1/3" in compare.comparisons_view(state)[1].object


def test_app_hands_a_batch_to_the_comparison(tmp_path: Path) -> None:
    app = studio_app.StudioApp(study_dir=str(tmp_path))

    app.open_compare(str(tmp_path / "some-study"))

    assert app.page == "compare"
    assert app.focus_study == ""


def test_experiment_reports_a_stopped_run(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_run(problem: Any, **kwargs: Any) -> dict[str, Any]:
        live = kwargs["live_viz"]
        for generation in range(3):
            live.on_generation(generation, F=np.array([[0.0, 1.0]]), stats={"evals": 100 * (generation + 1)})
        state.stop()  # The user presses Stop while the run is going.
        return {"F": np.array([[0.0, 1.0]])}

    monkeypatch.setattr(experiment, "_run_algorithm", fake_run)
    state = experiment.ExperimentState(max_evaluations=1000)

    state.run_experiment()

    assert state.status.startswith("Stopped")
    assert "300 evaluations" in state.status
    assert state.generation_numbers == [0, 1, 2]
    assert state.progress == pytest.approx(0.3)
    assert not state.running


def test_sidebar_shows_the_environment() -> None:
    import panel as pn

    template = studio_app.StudioApp().view()

    cards = [item for item in template.sidebar if isinstance(item, pn.Card) and item.title == "Environment"]
    assert len(cards) == 1
    assert "**Kernels**" in cards[0].objects[0].object


def test_catalog_filters_problems_and_describes_algorithms() -> None:
    from vamos.ux.panel.pages import catalog

    state = catalog.CatalogState()

    state.encoding = "binary"
    assert state.visible_problems() and all(entry.encoding == "binary" for entry in state.visible_problems())
    state.algorithm = "smpso"
    assert "permutation" not in state.param.algorithm_encoding.objects
    state.problem, state.algorithm, state.algorithm_encoding = "dtlz2", "nsgaii", "real"
    detail = state.detail_problem()
    assert detail is not None and detail.key == "dtlz2"


def test_catalog_opens_a_problem_and_an_algorithm_in_run_experiment() -> None:
    from vamos.ux.panel.pages import catalog

    opened: list[Any] = []
    state = catalog.CatalogState(open_experiment=opened.append)

    state.open_problem()  # Nothing selected yet.
    state.problem = "dtlz2"
    state.open_problem()
    state.algorithm = "nsgaiii"
    state.open_algorithm()

    assert [(setup.problem, setup.algorithm) for setup in opened] == [("dtlz2", None), ("dtlz2", "nsgaiii")]


def test_app_hands_a_setup_to_run_experiment() -> None:
    from vamos.ux.studio.experiment_setup import ExperimentSetup

    app = studio_app.StudioApp()

    app.open_experiment(ExperimentSetup(problem="dtlz2", n_obj=4))

    assert app.page == "experiment"
    assert app.pending_setup is None  # The page consumed it.


def test_experiment_dimensions_follow_the_number_of_objectives(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: list[Any] = []
    monkeypatch.setattr(experiment, "_run_algorithm", lambda problem, **kwargs: captured.append(problem) or {"F": np.zeros((1, 5))})
    state = experiment.ExperimentState()

    state.problem_name = "dtlz2"
    assert (state.n_var, state.n_obj, state.n_obj_adjustable) == (12, 3, True)
    state.n_obj = 5
    state.run_experiment()

    assert (state.n_var, state.n_obj) == (14, 5)
    assert state.configurator.form is not None and state.configurator.form.n_obj == 5
    assert (captured[0].n_var, captured[0].n_obj) == (14, 5)
    state.problem_name = "zdt1"
    assert (state.n_var, state.n_obj, state.n_obj_adjustable) == (30, 2, False)


def test_experiment_loads_the_settings_of_a_run() -> None:
    from vamos.ux.studio.experiment_setup import ExperimentSetup

    state = experiment.ExperimentState()

    state.apply_setup(
        ExperimentSetup(
            problem="dtlz2",
            n_var=8,
            n_obj=4,
            algorithm="spea2",
            pop_size=12,
            max_evaluations=40,
            seed=7,
            source="run 1234",
            notes=("A note.",),
        )
    )

    assert (state.problem_name, state.n_var, state.n_obj, state.seed) == ("dtlz2", 8, 4, 7)
    assert state.max_evaluations == 100  # Raised to the page's minimum, and said so.
    assert state.configurator.selected_algorithm == "spea2"
    assert state.configurator.pop_size.value == 12
    assert state.setup_note.startswith("Loaded from run 1234. A note.")
    assert "below this page's minimum" in state.setup_note
    assert "8 variables, 4 objectives" in state.problem_info


def test_running_a_default_configuration_run_again_reproduces_it(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from vamos.ux.studio.data import load_runs_from_study
    from vamos.ux.studio.experiment_setup import setup_from_run

    spec = vamos.StudySpec(problems=["zdt1"], algorithms=["nsgaii"], seeds=[3], pop_size=8, max_evaluations=200, engine="numpy")
    (run,) = load_runs_from_study(vamos.create_study(spec, output=tmp_path / "study").run().root)
    results_seen: list[Any] = []
    original = experiment._run_algorithm
    monkeypatch.setattr(
        experiment, "_run_algorithm", lambda problem, **kwargs: results_seen.append(original(problem, **kwargs)) or results_seen[-1]
    )
    state = experiment.ExperimentState()

    state.apply_setup(setup_from_run(run))
    state.run_experiment()

    rerun_F = np.asarray(results_seen[0]["F"])
    assert np.allclose(np.sort(rerun_F, axis=0), np.sort(run.fun, axis=0))


@pytest.mark.parametrize(
    ("problem", "algorithm"), [("zdt5", "ccmo"), ("int_alloc", "ctaea"), ("mixed_design", "cmoeams"), ("tsp6", "ccmo")]
)
def test_a_run_of_an_algorithm_without_a_tuning_space_runs_again(
    problem: str, algorithm: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from vamos.ux.studio.data import load_run_from_directory
    from vamos.ux.studio.experiment_setup import setup_from_run

    stored = vamos.optimize(problem, algorithm=algorithm, max_evaluations=100, pop_size=10, seed=7, engine="numpy")
    vamos.save_result(stored, tmp_path / "run")
    seen: list[dict[str, Any]] = []
    original = experiment._run_algorithm

    def run_algorithm(problem: Any, **kwargs: Any) -> Any:
        seen.append({**kwargs, "result": original(problem, **kwargs)})
        return seen[-1]["result"]

    monkeypatch.setattr(experiment, "_run_algorithm", run_algorithm)
    state = experiment.ExperimentState()

    state.apply_setup(setup_from_run(load_run_from_directory(tmp_path / "run")))
    configurator = state.configurator
    state.run_experiment()

    assert configurator.selected_algorithm == seen[0]["algorithm"] == algorithm
    assert "runs with its VAMOS default configuration, as that run did." in state.setup_note
    assert "no operators" not in state.setup_note and "does not offer" not in state.setup_note
    assert "nothing to customize" in configurator._summary.object and '"pop_size": 10' in configurator._details.object
    rerun = {tuple(row) for row in np.asarray(seen[0]["result"]["F"]).round(9).tolist()}
    assert {tuple(row) for row in np.asarray(stored.F).round(9).tolist()} <= rerun


def test_running_again_says_that_nsgaiii_sets_its_own_population(tmp_path: Path) -> None:
    from vamos.ux.studio.data import load_run_from_directory
    from vamos.ux.studio.experiment_setup import setup_from_run

    notes = {}
    for algorithm in ("nsgaii", "nsgaiii"):
        result = vamos.optimize("zdt1", algorithm=algorithm, max_evaluations=100, pop_size=20, seed=7, engine="numpy")
        vamos.save_result(result, tmp_path / algorithm)
        state = experiment.ExperimentState()
        state.apply_setup(setup_from_run(load_run_from_directory(tmp_path / algorithm)))
        notes[algorithm] = state.setup_note
        assert state.configurator.effective_pop_size() == {"nsgaii": 20, "nsgaiii": 100}[algorithm]

    assert "population" not in notes["nsgaii"]
    assert "That run had a population of 20; NSGA-III takes 100 here, one per reference direction." in notes["nsgaiii"]


def test_the_form_recovers_after_a_configuration_that_cannot_be_built(monkeypatch: pytest.MonkeyPatch) -> None:
    from vamos.ux.panel.components import algorithm_config

    def refuse(*_args: Any, **_kwargs: Any) -> Any:
        raise ValueError("not this population")

    configurator = algorithm_config.AlgorithmConfigurator()
    with monkeypatch.context() as patch:
        patch.setattr(algorithm_config, "build_algorithm_form", refuse)
        configurator.pop_size.value = 50
    assert configurator._message.visible and "not this population" in configurator._message.object
    assert (configurator._summary.object, configurator._details.object) == ("", "")

    configurator.pop_size.value = 60

    assert not configurator._message.visible
    assert '"pop_size": 60' in configurator._details.object


def test_a_setup_whose_algorithm_is_not_offered_says_which_one_runs() -> None:
    from vamos.ux.studio.experiment_setup import ExperimentSetup

    state = experiment.ExperimentState()

    state.apply_setup(
        ExperimentSetup(problem="zdt5", algorithm="smpso", pop_size=20, algorithm_notes=("SMPSO runs with its default configuration.",))
    )

    assert state.configurator.selected_algorithm == "nsgaii"
    assert state.setup_note == "Studio does not offer SMPSO for binary problems, so this page keeps NSGA-II."


def test_results_filter_fronts_and_run_a_run_again(tmp_path: Path) -> None:
    spec = vamos.StudySpec(problems=["zdt1"], algorithms=["nsgaii"], seeds=[0, 1], pop_size=8, max_evaluations=40, engine="numpy")
    vamos.create_study(spec, output=tmp_path / "study").run()
    opened: list[Any] = []
    state = results.ResultsState(open_experiment=opened.append, study_dir=str(tmp_path / "study"))
    state.load_data()
    total = state.filtered_fronts()[0].points_F.shape[0]
    middle = float(np.median(state.fronts[0].points_F[:, 0]))

    state.objective_ranges = [(None, middle), (None, None)]
    state.feasible_only = True

    kept = state.filtered_fronts()[0].points_F
    assert 0 < kept.shape[0] < total and float(kept[:, 0].max()) <= middle
    assert all(float(row["f1"]) <= middle for row in state.ranking().rows)
    assert "every solution counts as feasible" in state.filter_summary().object
    assert len(state.param.rerun.objects) == 2
    state.run_again()
    assert (opened[0].problem, opened[0].algorithm, opened[0].max_evaluations) == ("zdt1", "nsgaii", 40)
    state.problem = None
    assert state.objective_ranges == [] and state.rerun is None


def test_run_again_accepts_64_bit_seeds(monkeypatch: pytest.MonkeyPatch) -> None:
    from vamos.ux.studio.experiment_setup import ExperimentSetup

    seeds: list[int] = []
    original = experiment._run_algorithm
    monkeypatch.setattr(experiment, "_run_algorithm", lambda problem, **kwargs: seeds.append(kwargs["seed"]) or original(problem, **kwargs))
    state = experiment.ExperimentState()
    field = experiment.seed_input(state)

    # The CLI and optimize(seed=None) draw 64-bit seeds.
    state.apply_setup(ExperimentSetup(problem="zdt1", algorithm="nsgaii", max_evaluations=100, seed=2**64 - 1, source="run 1234"))
    state.run_experiment()

    assert state.seed == 2**64 - 1
    assert seeds == [2**64 - 1]
    assert "Error" not in state.status
    # The field shows every digit; a browser number field would round the seed to a float.
    assert field.value == "18446744073709551615"
    field.value = "12345678901234567891"
    assert state.seed == 12345678901234567891
    for invalid in (str(2**64), "-1", "1.5"):
        field.value = invalid
        assert (state.seed, field.value) == (12345678901234567891, "12345678901234567891")
        assert "whole number" in state.status


def test_run_again_says_when_a_budget_is_above_the_page_maximum() -> None:
    from vamos.ux.studio.experiment_setup import ExperimentSetup

    state = experiment.ExperimentState()
    high = state.param.max_evaluations.bounds[1]

    state.apply_setup(ExperimentSetup(problem="zdt1", max_evaluations=high + 1, source="run 1234"))

    assert state.max_evaluations == high
    assert f"above this page's maximum of {high}" in state.setup_note


def _three_algorithms_on_five_problems() -> Any:
    from vamos.ux.studio.batch import BatchRun
    from vamos.ux.studio.comparison import HV, ComparisonData

    problems = tuple(f"p{index}" for index in range(5))
    algorithms = ("A", "B", "C")
    front = np.array([[0.0, 1.0], [1.0, 0.0]])
    runs = tuple(BatchRun(problem, name, seed, front) for problem in problems for name in algorithms for seed in range(3))
    values = {
        HV: {
            (problem, name): np.array([0.9, 0.8, 0.7]) - 0.1 * position - 0.01 * index
            for index, problem in enumerate(problems)
            for position, name in enumerate(algorithms)
        }
    }
    return ComparisonData(Path("study"), problems, algorithms, runs, values)


def test_ranking_uses_selected_alpha() -> None:
    from vamos.foundation.statistics import nemenyi_critical_difference
    from vamos.ux.panel.pages import compare
    from vamos.ux.studio.comparison import HV

    state = compare.CompareState()
    state.data, state.indicator, state.pivot, state.alpha = _three_algorithms_on_five_problems(), HV, "A", 0.01
    cd = nemenyi_critical_difference(3, 5, 0.01)

    (figure,) = [item.object for item in compare.ranking_view(state) if type(item).__name__ == "Plotly"]
    latex = state.ranking_tex().getvalue()

    assert "α = 0.01" in figure.layout.title.text
    assert any(annotation.text == f"CD = {cd:.2f}" for annotation in figure.layout.annotations)
    assert r"$\alpha=0.01$" in latex and f"$CD={cd:.3g}$" in latex


def test_ranking_tab_follows_the_significance_level(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Changing the level redraws the Ranking tab, so the diagram agrees with the LaTeX table."""
    import panel as pn

    from vamos.ux.panel.pages import compare
    from vamos.ux.studio.comparison import HV

    states: list[Any] = []

    class RecordedState(compare.CompareState):
        def __init__(self, **params: Any) -> None:
            super().__init__(**params)
            states.append(self)

    monkeypatch.setattr(compare, "CompareState", RecordedState)
    page = compare.render_compare(tmp_path)
    (state,) = states
    (tabs,) = page.select(pn.Tabs)
    ranking = tabs.objects[tabs._names.index("Ranking")]
    (level,) = [widget for widget in page.select(pn.widgets.Select) if widget.name == "Significance level"]
    state.data, state.indicator, state.pivot = _three_algorithms_on_five_problems(), HV, "A"

    level.value = 0.01

    (figure,) = [item.object for item in ranking._pane if type(item).__name__ == "Plotly"]
    assert "α = 0.01" in figure.layout.title.text


@pytest.mark.parametrize(("n1", "n2"), [(2, 3), (5, 5), (8, 9), (9, 9), (12, 10), (30, 30)])
def test_smallest_p_value_is_the_smallest_the_rank_sum_test_gives(n1: int, n2: int) -> None:
    from vamos.foundation.statistics import rank_sum_test
    from vamos.ux.panel.pages import compare

    smallest = compare.smallest_p_value(n1, n2)
    # SciPy's exact test applies up to eight runs in a sample, the normal approximation beyond, whose
    # smallest p-value is about ten times the exact bound 2 / C(n1 + n2, n1) with nine runs per sample.
    separated = rank_sum_test(np.arange(n1), np.arange(n1, n1 + n2))[1]
    rng = np.random.default_rng(0)
    sampled = [rank_sum_test(rng.random(n1), rng.random(n2) + shift)[1] for shift in (0.0, 0.5, 2.0) for _ in range(5)]

    assert smallest == pytest.approx(separated)
    assert all(p >= smallest * (1 - 1e-9) for p in sampled)


def _separated_algorithms(sizes: list[int]) -> Any:
    """Two algorithms whose runs are fully separated on every problem, with ``sizes`` runs each."""
    from vamos.ux.studio.comparison import HV, ComparisonData

    problems = tuple(f"p{index}" for index in range(len(sizes)))
    values = {(problem, name): np.arange(size) + 100.0 * (name == "B") for problem, size in zip(problems, sizes) for name in ("A", "B")}
    return ComparisonData(Path("study"), problems, ("A", "B"), (), {HV: values})


@pytest.mark.parametrize(
    ("sizes", "correction", "alpha", "significant"),
    [
        # Five runs against five give 2 / C(10, 5) = 0.0079 at best.
        ([5] * 10, "none", 0.05, 10),
        ([5] * 10, "holm", 0.05, 0),
        ([5] * 6, "holm", 0.05, 6),
        ([5] * 10, "bh", 0.05, 10),
        ([5] * 10, "bh", 0.01, 10),
        # A single problem with enough runs is not enough for nine others: 10 x 0.0079 = 0.079.
        ([5, *[3] * 9], "bh", 0.05, 0),
        ([5, *[3] * 9], "bh", 0.1, 1),
        # Three runs against three give 0.1 at best, and a p-value equal to the level is not significant.
        ([3], "none", 0.1, 0),
        ([3] * 4, "bh", 0.1, 0),
        ([4] * 4, "bh", 0.05, 4),
        ([4] * 4, "bh", 0.01, 0),
    ],
)
def test_the_page_says_that_nothing_can_be_significant_only_when_that_is_so(
    sizes: list[int], correction: str, alpha: float, significant: int
) -> None:
    from vamos.ux.panel.pages import compare
    from vamos.ux.studio.comparison import HV

    state = compare.CompareState()
    state.data, state.indicator, state.pivot = _separated_algorithms(sizes), HV, "A"
    state.correction, state.alpha = correction, alpha

    assert sum(item.verdict == "+" for item in state.comparisons()) == significant
    assert ("no per-problem difference can be significant" in state.power_warning()) == (significant == 0)


def test_the_warning_gives_the_smallest_p_value_before_and_after_the_correction() -> None:
    from vamos.ux.panel.pages import compare
    from vamos.ux.studio.comparison import HV

    state = compare.CompareState()
    state.data, state.indicator, state.pivot = _separated_algorithms([5] * 10), HV, "A"

    assert "smallest possible p-value is 0.0079 (0.079 after the correction) for runs without ties, not below 0.05" in state.power_warning()
    state.correction, state.alpha, state.data = "none", 0.01, _separated_algorithms([4] * 2)
    assert "smallest possible p-value is 0.029 for runs without ties, not below 0.01" in state.power_warning()


def test_study_search_runs_off_the_event_loop(tmp_path: Path) -> None:
    from types import SimpleNamespace

    from vamos.ux.panel.pages import compare

    spec = vamos.StudySpec(problems=["zdt1"], algorithms=["nsgaii", "spea2"], seeds=[0], pop_size=8, max_evaluations=40, engine="numpy")
    root = str(vamos.create_study(spec, output=tmp_path / "study").run().root.resolve())
    pages: list[tuple[Any, str, str]] = [
        (compare.CompareState(study_dir=str(tmp_path)), "refresh_studies", "selected"),
        (batch.BatchState(study_dir=str(tmp_path)), "refresh_studies", "selected"),
        (results.ResultsState(study_dir=str(tmp_path)), "find_studies", "selected_study"),
    ]
    for state, search, selection in pages:
        submitted: list[Any] = []
        state._search = SimpleNamespace(submit=lambda work, apply, submitted=submitted: submitted.append((work, apply)) or True)

        getattr(state, search)()

        assert len(submitted) == 1, type(state).__name__  # The folder is searched in the background...
        assert getattr(state, selection) is None
        work, apply = submitted[0]
        apply(work())
        assert getattr(state, selection) == root  # ...and the page shows what it found.

    # A study that Explore Results opens while it searches stays selected when the search ends.
    state = results.ResultsState(study_dir=str(tmp_path))
    submitted.clear()
    state._search = SimpleNamespace(submit=lambda work, apply: submitted.append((work, apply)) or True)
    state.find_studies()
    opened = str(tmp_path / "opened-batch")
    state.focus(opened)
    work, apply = submitted[0]
    apply(work())
    assert state.selected_study == opened
    assert state.param.selected_study.objects == [opened, root]
