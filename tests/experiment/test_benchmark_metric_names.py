"""``vamos bench`` checks what its report needs, the metric names and pandas, before any run."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

from vamos.experiment.benchmark import runner
from vamos.experiment.benchmark.cli import main as bench_main

HAS_MOOCORE = importlib.util.find_spec("moocore") is not None
needs_moocore = pytest.mark.skipif(not HAS_MOOCORE, reason="needs MooCore")


def _bench(output: Path, *arguments: str) -> int:
    try:
        return bench_main(["ZDT_small", "--algorithms", "nsgaii", "--smoke", "--output", str(output), *arguments])
    except SystemExit as exc:
        assert isinstance(exc.code, int)
        return exc.code


def _tidy_metrics(output: Path) -> list[str]:
    pd = pytest.importorskip("pandas")
    return list(pd.read_csv(output / "summary" / "metrics_tidy.csv")["metric"].unique())


@pytest.mark.parametrize("arguments", [("--metrics", "nada"), ("--metrics", "hv", "nada"), ("--only-report", "--metrics", "nada")])
def test_an_unknown_metric_stops_the_command_before_any_run(tmp_path: Path, capsys: pytest.CaptureFixture[str], arguments):
    output = tmp_path / "report"

    assert _bench(output, *arguments) == 2

    error = capsys.readouterr().err
    assert "'nada'" in error and "'hv'" not in error
    assert "igd_plus" in error and "time_ms" in error
    assert not output.exists()


@pytest.mark.parametrize("name", ["whv_rect", "hv_contributions", "problem", "seed"])
def test_a_metric_that_is_not_one_number_per_run_is_rejected(tmp_path: Path, capsys: pytest.CaptureFixture[str], name: str):
    """whv_rect needs rectangles, hv_contributions gives one value per solution, and the others are labels of the run."""
    output = tmp_path / "report"

    assert _bench(output, "--metrics", "hv", name) == 2

    assert f"'{name}'" in capsys.readouterr().err
    assert not output.exists()


@pytest.mark.parametrize("names", [("HV",), ("hypervolume",), ("Hypervolume", "hv")])
def test_every_name_of_the_hypervolume_works(tmp_path: Path, names: tuple[str, ...]):
    pytest.importorskip("pandas")
    output = tmp_path / "report"

    assert _bench(output, "--metrics", *names) == 0

    assert _tidy_metrics(output) == ["hv"]


@needs_moocore
def test_accepted_names_keep_their_spelling_in_the_report(tmp_path: Path, caplog: pytest.LogCaptureFixture):
    pytest.importorskip("pandas")
    output = tmp_path / "report"

    assert _bench(output, "--metrics", "igd+", "EPS", "hv_approx", "time_ms", "n_feasible") == 0

    assert _tidy_metrics(output) == ["igd+", "EPS", "hv_approx", "time_ms", "n_feasible"]
    # The measures of the runs are not indicators, so nobody tries to compute them.
    assert "failed" not in caplog.text
    header = (output / "summary" / "metrics.csv").read_text(encoding="utf-8").splitlines()[0].split(",")
    assert "indicator_igd+" in header and "time_ms" in header and "indicator_time_ms" not in header


def test_without_moocore_only_its_metrics_stop_the_command(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    pytest.importorskip("pandas")
    monkeypatch.setattr("vamos.experiment.benchmark.metric_names.has_moocore", lambda: False)
    monkeypatch.setattr("vamos.experiment.study_analysis.has_moocore", lambda: False)
    output = tmp_path / "report"

    assert _bench(output, "--metrics", "igd", "igd_plus") == 2
    assert 'pip install "vamos-optimization[compute]"' in capsys.readouterr().err
    assert not output.exists()

    # One metric that needs nothing is enough, as with the default metrics: the others are skipped with a warning.
    assert _bench(output, "--metrics", "hv", "igd") == 0
    assert _tidy_metrics(output) == ["hv"]


@pytest.mark.parametrize("arguments", [(), ("--only-report",)])
def test_without_pandas_the_command_stops_before_any_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], arguments: tuple[str, ...]
):
    monkeypatch.setitem(sys.modules, "pandas", None)
    output = tmp_path / "report"

    assert _bench(output, "--metrics", "hv", *arguments) == 2

    error = capsys.readouterr().err
    assert "requires pandas" in error and 'pip install "vamos-optimization[analysis]"' in error
    assert not output.exists()


def test_the_functions_check_the_metrics_before_any_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from vamos.experiment.benchmark.suites import get_benchmark_suite

    monkeypatch.setattr(runner, "create_study", lambda *args, **kwargs: pytest.fail("a study was created"))
    suite = get_benchmark_suite("ZDT_small")

    with pytest.raises(ValueError, match="'nada'"):
        runner.run_benchmark_suite(suite, ["nsgaii"], ["hv", "nada"], tmp_path / "report")
    with pytest.raises(ValueError, match="'nada'"):
        runner.load_benchmark_result(suite, algorithms=["nsgaii"], metrics=["nada"], base_output_dir=tmp_path)
