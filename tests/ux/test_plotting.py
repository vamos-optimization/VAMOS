"""``plot_pareto_front``, the plot that ``vamos --plot`` and ``vamos quickstart`` save after the runs."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")

from vamos.ux.visualization.plotting import plot_pareto_front


def _front(n_obj: int, shift: float) -> np.ndarray:
    weights = np.random.default_rng(3).dirichlet(np.ones(n_obj), size=15)
    return weights + shift


@pytest.mark.parametrize("algorithms", [("nsgaii",), ("nsgaii", "moead", "spea2")])
@pytest.mark.parametrize("n_obj", [2, 3, 4])
def test_a_plot_is_saved_with_one_color_per_algorithm(
    n_obj: int, algorithms: tuple[str, ...], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import matplotlib.pyplot as plt

    figures = []
    close = plt.close
    monkeypatch.setattr(plt, "close", figures.append)
    results = [{"F": _front(n_obj, 0.1 * i), "algorithm": name, "engine": "numpy"} for i, name in enumerate(algorithms)]
    selection = SimpleNamespace(spec=SimpleNamespace(label="My problem"))

    path = plot_pareto_front(results, selection, output_root=str(tmp_path), title="unused")

    assert path is not None
    assert Path(path).parent == tmp_path / "MY_PROBLEM"
    assert Path(path).read_bytes().startswith(b"\x89PNG")
    (figure,) = figures
    close(figure)
    collections = figure.axes[0].collections[: len(algorithms)]
    assert [collection.get_label() for collection in collections] == [f"{name.upper()} (numpy)" for name in algorithms]
    assert len({tuple(collection.get_facecolor()[0]) for collection in collections}) == len(algorithms)


def test_the_command_line_saves_the_plot(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from vamos.experiment.cli.main import main

    arguments = "--algorithm nsgaii --problem zdt1 --engine numpy --max-evaluations 40 --population-size 10 --plot --output-root"
    monkeypatch.setattr(sys, "argv", ["vamos", *arguments.split(), str(tmp_path)])

    main()

    assert len(list((tmp_path / "ZDT1").glob("pareto_front_*.png"))) == 1


def test_quickstart_saves_the_plot(tmp_path: Path) -> None:
    from vamos.experiment.cli.quickstart import run_quickstart

    run_quickstart(["--yes", "--budget=40", "--pop-size=10", "--no-preflight", f"--output-root={tmp_path}"])

    assert len(list((tmp_path / "ZDT1").glob("pareto_front_*.png"))) == 1
