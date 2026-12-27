import numpy as np
import pytest

pytest.importorskip("matplotlib")

import vamos
from vamos.engine.algorithm.agemoea import AGEMOEA
from vamos.engine.algorithm.config import AGEMOEAConfig, NSGAIIConfig, RVEAConfig
from vamos.engine.algorithm.nsgaii import NSGAII
from vamos.engine.algorithm.rvea import RVEA
from vamos.foundation.kernel.numpy_backend import NumPyKernel
from vamos.foundation.problem.dtlz import DTLZ2Problem
from vamos.foundation.problem.zdt1 import ZDT1Problem
from vamos.ux.visualization.live_viz import LiveParetoPlot, LiveVisualization


class DummyProblem:
    def __init__(self):
        self.n_var = 2
        self.n_obj = 2
        self.xl = 0.0
        self.xu = 1.0
        self.encoding = "real"

    def evaluate(self, X, out):
        f1 = X[:, 0]
        f2 = 1.0 - X[:, 1]
        out["F"] = np.stack([f1, f2], axis=1)


class RecorderViz(LiveVisualization):
    def __init__(self):
        self.starts = 0
        self.gens = 0
        self.ends = 0

    def on_start(self, problem=None, algorithm=None, config=None):
        self.starts += 1

    def on_generation(self, generation: int, F=None, X=None, stats=None):
        self.gens += 1

    def on_end(self, final_F=None, final_stats=None):
        self.ends += 1


def test_live_viz_callbacks_invoked(monkeypatch, tmp_path):
    monkeypatch.setenv("MPLBACKEND", "Agg")
    cfg = (
        NSGAIIConfig.builder()
        .pop_size(6)
        .offspring_size(6)
        .crossover("sbx", prob=0.9, eta=10.0)
        .mutation("polynomial", prob="1/n", eta=10.0)
        .selection("tournament", size=2)
        .result_mode("population")
        .build()
    )
    algo = NSGAII(cfg.to_dict(), kernel=NumPyKernel())
    problem = DummyProblem()
    recorder = RecorderViz()

    result = algo.run(problem, termination=("max_evaluations", 12), seed=1, live_viz=recorder)

    assert result["F"].shape[0] == cfg.pop_size
    assert recorder.starts == 1
    assert recorder.ends == 1
    assert recorder.gens >= 1


def test_agemoea_live_viz_callbacks_invoked(monkeypatch):
    monkeypatch.setenv("MPLBACKEND", "Agg")
    cfg = AGEMOEAConfig.builder().pop_size(8).crossover("sbx", prob=0.9, eta=10.0).mutation("polynomial", prob=0.25, eta=10.0).build()
    algo = AGEMOEA(cfg.to_dict(), kernel=NumPyKernel())
    recorder = RecorderViz()

    result = algo.run(ZDT1Problem(n_var=4), termination=("max_evaluations", 16), seed=2, live_viz=recorder)

    assert result["F"].shape[0] > 0
    assert recorder.starts == 1
    assert recorder.ends == 1
    assert recorder.gens >= 1


def test_rvea_live_viz_callbacks_invoked(monkeypatch):
    monkeypatch.setenv("MPLBACKEND", "Agg")
    cfg = (
        RVEAConfig.builder()
        .pop_size(10)
        .n_partitions(3)
        .alpha(2.0)
        .adapt_freq(0.1)
        .crossover("sbx", prob=1.0, eta=30.0)
        .mutation("polynomial", prob=1.0 / 6.0, eta=20.0)
        .build()
    )
    algo = RVEA(cfg.to_dict(), kernel=NumPyKernel())
    recorder = RecorderViz()

    result = algo.run(DTLZ2Problem(n_var=6, n_obj=3), termination=("max_evaluations", 20), seed=3, live_viz=recorder)

    assert result["F"].shape[0] > 0
    assert recorder.starts == 1
    assert recorder.ends == 1
    assert recorder.gens >= 1


def _contains(limits, low, high):
    return limits[0] <= low and limits[1] >= high


def test_live_plot_rescales_axes_when_population_moves(monkeypatch):
    monkeypatch.setenv("MPLBACKEND", "Agg")
    viz = LiveParetoPlot(update_interval=1, interactive_backend="Agg")
    viz.on_start()
    rng = np.random.default_rng(0)
    first = np.column_stack([rng.random(20), 2.0 + 3.0 * rng.random(20)])
    f1 = np.linspace(0.0, 1.0, 20)
    converged = np.column_stack([f1, 1.0 - np.sqrt(f1)])  # ZDT1 front

    viz.on_generation(0, F=first)
    viz.on_generation(5, F=converged)

    assert _contains(viz.axes.get_ylim(), 0.0, 1.0)
    assert _contains(viz.axes.get_xlim(), 0.0, 1.0)


def test_live_plot_rescales_3d_axes(monkeypatch):
    monkeypatch.setenv("MPLBACKEND", "Agg")
    viz = LiveParetoPlot(update_interval=1, interactive_backend="Agg", objectives_to_plot=(0, 1, 2))
    viz.on_start()
    viz.on_generation(0, F=np.full((5, 3), 4.0) + np.arange(5)[:, None])
    viz.on_generation(1, F=np.eye(3))

    assert _contains(viz.axes.get_zlim(), 0.0, 1.0) and viz.axes.get_zlim()[1] < 4.0


def test_live_plot_labels_the_plotted_objectives(monkeypatch):
    monkeypatch.setenv("MPLBACKEND", "Agg")
    viz = LiveParetoPlot(interactive_backend="Agg", objectives_to_plot=(2, 0))
    viz.on_start()
    viz.on_generation(0, F=np.array([[0.1, 0.5, 0.9], [0.4, 0.2, 0.3]]))

    assert (viz.axes.get_xlabel(), viz.axes.get_ylabel()) == ("Objective 3", "Objective 1")
    assert "population" in viz.axes.get_title().lower()
    np.testing.assert_allclose(viz.scatter.get_xdata(), [0.9, 0.3])


def test_live_plot_subsample_uses_its_own_generator(monkeypatch):
    import random

    monkeypatch.setenv("MPLBACKEND", "Agg")
    F = np.arange(200, dtype=float).reshape(100, 2)
    state = random.getstate()

    picks = [LiveParetoPlot(max_points=10, rng_seed=3)._maybe_subsample(F) for _ in range(2)]

    assert random.getstate() == state
    np.testing.assert_array_equal(picks[0], picks[1])
    assert picks[0].shape == (10, 2)


def test_live_pareto_plot_saves_file(monkeypatch, tmp_path):
    monkeypatch.setenv("MPLBACKEND", "Agg")
    viz = LiveParetoPlot(save_final_path=tmp_path / "live.png", update_interval=1, max_points=10)
    viz.on_start()
    F = np.array([[0.1, 0.9], [0.2, 0.8], [0.5, 0.5]])
    viz.on_generation(0, F=F)
    viz.on_end(final_F=F)
    assert (tmp_path / "live.png").exists()


def _drawn(viz: LiveParetoPlot) -> np.ndarray:
    return np.column_stack(viz.scatter.get_data())


@pytest.mark.parametrize("interval", [1, 5, 7, 100])
def test_the_last_frame_is_the_final_population(monkeypatch, tmp_path, interval):
    monkeypatch.setenv("MPLBACKEND", "Agg")
    saved = []
    monkeypatch.setattr("matplotlib.figure.Figure.savefig", lambda *_args, **_kwargs: saved.append(_drawn(viz)))
    viz = LiveParetoPlot(update_interval=interval, save_final_path=tmp_path / "live.png")
    result = vamos.optimize("zdt1", algorithm="nsgaii", max_evaluations=20 * 13, pop_size=20, seed=1, engine="numpy", live_viz=viz)
    np.testing.assert_array_equal(_drawn(viz), result.data["population"]["F"])
    np.testing.assert_array_equal(saved[0], result.data["population"]["F"])


def test_the_command_line_saves_the_last_frame_with_the_run(monkeypatch, tmp_path):
    from vamos.experiment import presentation
    from vamos.experiment.cli.main import _run_standard_cli

    monkeypatch.setenv("MPLBACKEND", "Agg")
    built = []
    build = presentation.build_live_viz
    monkeypatch.setattr(presentation, "build_live_viz", lambda *args: built.append(build(*args)) or built[-1])
    options = ["--problem=zdt1", "--algorithm=both", "--max-evaluations=260", "--population-size=20", "--engine=numpy", "--seed=1"]
    monkeypatch.setattr("vamos.experiment.execution.ENABLED_ALGORITHMS", ("nsgaii", "spea2"))
    _run_standard_cli([*options, "--live-viz", f"--output-root={tmp_path}"])

    runs = sorted(path.parent for path in tmp_path.rglob("manifest.json"))
    assert len(runs) == len(built) == 2
    for run, viz in zip(runs, built, strict=True):
        assert (run / "live_pareto.png").stat().st_size > 0
        # The picture is no part of the run's record, which still verifies.
        assert vamos.verify_run(run).effective_replayability == "exact"
        np.testing.assert_array_equal(_drawn(viz), vamos.load_result(run).data["population"]["F"])


def test_a_run_without_live_viz_saves_no_picture(tmp_path):
    from vamos.experiment.cli.main import _run_standard_cli

    _run_standard_cli(["--problem=zdt1", "--max-evaluations=40", "--population-size=20", "--engine=numpy", f"--output-root={tmp_path}"])
    assert list(tmp_path.rglob("manifest.json")) and not list(tmp_path.rglob("*.png"))
