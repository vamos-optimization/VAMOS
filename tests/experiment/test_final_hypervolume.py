"""The hypervolume that a command prints after its runs must not keep the command from ending."""

from __future__ import annotations

import importlib.util
import re

import numpy as np
import pytest

from vamos import load_result
from vamos.experiment.cli import main as cli_main
from vamos.experiment.final_hypervolume import attach_hypervolume, exact_is_quick
from vamos.foundation.quality_indicators import hypervolume as hv_module

HAS_MOOCORE = importlib.util.find_spec("moocore") is not None
needs_moocore = pytest.mark.skipif(not HAS_MOOCORE, reason="needs MooCore")


@pytest.fixture
def exact_calls(monkeypatch):
    """Shapes of the fronts whose exact hypervolume was asked for; a costly one fails instead of taking hours."""
    calls: list[tuple[int, int]] = []
    exact = hv_module.hypervolume

    def recorded(points, reference_point, **kwargs):
        shape = np.shape(points)
        calls.append(shape)
        assert shape[1] < 9 or shape[0] <= 20, f"exact hypervolume of {shape[0]} points with {shape[1]} objectives"
        return exact(points, reference_point, **kwargs)

    monkeypatch.setattr(hv_module, "hypervolume", recorded)
    return calls


@pytest.fixture
def without_moocore(monkeypatch):
    monkeypatch.setattr(hv_module, "_OPTIONAL_LOADED", True)
    monkeypatch.setattr(hv_module, "_MOOCORE", None)
    monkeypatch.setattr(hv_module, "_LIBHV_MODULE", None)


def _run(monkeypatch, caplog, tmp_path, *, n_obj: int, pop_size: int, algorithm: str = "nsgaii") -> str:
    argv = ["vamos", "--problem", "dtlz2", "--n-obj", str(n_obj), "--algorithm", algorithm, "--engine", "numpy", "--seed", "1"]
    argv += ["--population-size", str(pop_size), "--max-evaluations", str(2 * pop_size), "--output-root", str(tmp_path / "results")]
    monkeypatch.setattr("sys.argv", argv)
    caplog.set_level("INFO")
    cli_main.main()
    return caplog.text


def _stored_fronts(tmp_path) -> dict[str, np.ndarray]:
    """The front of each saved run, by algorithm."""
    return {path.parent.parent.name: load_result(path).F for path in (tmp_path / "results").glob("*/*/*/seed_1")}


def _approximation(front: np.ndarray, fronts: list[np.ndarray]) -> float:
    from vamos.foundation.quality_indicators.reference_points import compute_hv_reference
    from vamos.indicators import HVApproxIndicator

    return HVApproxIndicator(reference_point=compute_hv_reference(fronts)).compute(front, samples=100_000).value


@needs_moocore
def test_a_run_with_many_objectives_prints_an_approximation(monkeypatch, caplog, tmp_path, exact_calls):
    text = _run(monkeypatch, caplog, tmp_path, n_obj=12, pop_size=60)

    printed = re.search(r"Hypervolume, approximate \(reference \[[^\]]*\]\): ([0-9.]+)", text)
    assert printed, text
    (front,) = _stored_fronts(tmp_path).values()
    assert float(printed.group(1)) == pytest.approx(_approximation(front, [front]), abs=1e-5)
    assert "HVApproxIndicator" in text and "samples=100000" in text
    assert exact_calls == []


@needs_moocore
def test_a_table_never_mixes_exact_and_approximate_values(monkeypatch, caplog, tmp_path, exact_calls):
    from vamos.experiment import execution

    monkeypatch.setattr(execution, "ENABLED_ALGORITHMS", ("nsgaii", "spea2"))
    text = _run(monkeypatch, caplog, tmp_path, n_obj=12, pop_size=60, algorithm="both")

    assert "HV approx" in text and "samples=100000" in text
    fronts = _stored_fronts(tmp_path)
    assert set(fronts) == {"nsgaii", "spea2"}
    for name, front in fronts.items():
        row = next(line for line in text.splitlines() if re.search(rf"\b{name} +numpy ", line))
        assert float(row.split()[-2]) == pytest.approx(_approximation(front, list(fronts.values())), abs=1e-5)
    assert exact_calls == []


@needs_moocore
@pytest.mark.parametrize("algorithm", ["nsgaii", "spea2", "moead"])
def test_the_hypervolume_counts_the_feasible_front_of_a_population(monkeypatch, caplog, tmp_path, algorithm):
    """The runs return their population, whose infeasible rows would inflate the value and its reference point."""
    from vamos.foundation.quality_indicators.hypervolume import hypervolume
    from vamos.foundation.quality_indicators.reference_points import compute_hv_reference

    argv = ["vamos", "--problem", "srinivas", "--algorithm", algorithm, "--engine", "numpy", "--seed", "1", "--population-size", "20"]
    monkeypatch.setattr("sys.argv", [*argv, "--max-evaluations", "40", "--output-root", str(tmp_path / "results")])
    caplog.set_level("INFO")
    cli_main.main()

    (path,) = (tmp_path / "results").glob("*/*/*/seed_1")
    result = load_result(path)
    assert result.feasibility()["n_feasible"] < len(result.F) == 20
    front = result.front()
    printed = re.search(r"Hypervolume \(reference \[[^\]]*\]\): ([0-9.]+)", caplog.text)
    assert printed and float(printed.group(1)) == pytest.approx(hypervolume(front, compute_hv_reference([front])), rel=1e-6)


def test_one_costly_front_makes_every_value_approximate(exact_calls):
    rng = np.random.default_rng(3)
    results = [{"front": rng.random((n_points, 12))} for n_points in (5, 60, 5)]

    assert attach_hypervolume(results, np.full(12, 1.1)) == "approximate"
    assert [res["hv_source"] for res in results] == ["hv_approx"] * 3
    assert exact_calls == []


@pytest.mark.parametrize("n_obj, pop_size", [(3, 40), pytest.param(8, 100, marks=needs_moocore)])
def test_a_quick_hypervolume_stays_exact(monkeypatch, caplog, tmp_path, exact_calls, n_obj, pop_size):
    text = _run(monkeypatch, caplog, tmp_path, n_obj=n_obj, pop_size=pop_size)

    assert re.search(r"Hypervolume \(reference \[[^\]]*\]\): [0-9.]+", text), text
    assert "approx" not in text
    assert [shape[1] for shape in exact_calls] == [n_obj]


def test_without_moocore_a_costly_hypervolume_is_skipped(monkeypatch, caplog, tmp_path, without_moocore):
    monkeypatch.setattr(hv_module, "_hypervolume_impl", lambda *args: pytest.fail("the exact value would take minutes"))
    text = _run(monkeypatch, caplog, tmp_path, n_obj=6, pop_size=100)

    assert "Hypervolume not computed" in text
    assert 'pip install "vamos-optimization[compute]"' in text
    assert _stored_fronts(tmp_path)["nsgaii"].shape[1] == 6


def test_without_moocore_a_table_leaves_the_column_empty(monkeypatch, caplog, tmp_path, without_moocore):
    from vamos.experiment import execution

    monkeypatch.setattr(execution, "ENABLED_ALGORITHMS", ("nsgaii", "spea2"))
    monkeypatch.setattr(hv_module, "_hypervolume_impl", lambda *args: pytest.fail("the exact value would take minutes"))
    text = _run(monkeypatch, caplog, tmp_path, n_obj=6, pop_size=100, algorithm="both")

    rows = [line for line in text.splitlines() if re.search(r"\b(nsgaii|spea2) +numpy ", line)]
    assert len(rows) == 2 and all(row.split()[-2] == "-" for row in rows)
    assert text.count("Hypervolume not computed") == 1


def test_without_moocore_a_quick_hypervolume_stays_exact(monkeypatch, caplog, tmp_path, without_moocore):
    text = _run(monkeypatch, caplog, tmp_path, n_obj=3, pop_size=40)

    assert re.search(r"Hypervolume \(reference \[[^\]]*\]\): [0-9.]+", text), text


@needs_moocore
@pytest.mark.parametrize("pop_size", [8, 60])
def test_more_objectives_than_moocore_takes_do_not_fail_a_finished_run(monkeypatch, caplog, tmp_path, pop_size):
    text = _run(monkeypatch, caplog, tmp_path, n_obj=40, pop_size=pop_size)

    assert "Hypervolume not computed" in text and "31 objectives" in text
    assert _stored_fronts(tmp_path)["nsgaii"].shape[1] == 40


@pytest.mark.parametrize(
    "n_obj, compiled, limit",
    [(6, True, 1000), (7, True, 200), (8, True, 100), (9, True, 75), (10, True, 50), (12, True, 20), (15, True, 20), (20, True, 10)]
    + [(4, False, 100), (5, False, 50), (7, False, 20), (8, False, 5), (15, False, 5)],
)
def test_the_exact_value_has_a_limit_of_points(n_obj, compiled, limit):
    assert exact_is_quick(limit, n_obj, compiled=compiled)
    assert not exact_is_quick(limit + 1, n_obj, compiled=compiled)


def test_few_objectives_have_no_limit():
    assert exact_is_quick(100_000, 5, compiled=True)
    assert exact_is_quick(100_000, 3, compiled=False)
