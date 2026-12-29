"""The numbers of objectives that each built-in algorithm runs with."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

import vamos
from vamos.algorithms import ObjectiveRange, objective_range
from vamos.engine.algorithm import catalog
from vamos.exceptions import ConfigurationError, InvalidAlgorithmError
from vamos.experiment.cli.main import main
from vamos.experiment.study.errors import UnresolvedStudyTaskError


def test_the_range_of_every_built_in_algorithm() -> None:
    ranges = {name: objective_range(name) for name in catalog.ENABLED_ALGORITHMS}

    assert ranges["nsgaii"] == ObjectiveRange(1, None) and ranges["nsgaiii"] == ObjectiveRange(2, None)
    assert {name for name, limits in ranges.items() if limits.minimum == 1} == {
        *("ccmo", "cmaes", "cmoeams", "cro", "crosl", "de", "ga", "gde3", "ibea", "ils", "lshade", "moead", "nsgaii"),
        *("paes", "pesa2", "pps", "pso", "sa", "shade", "smpso", "spea2", "tabu", "top", "vns"),
    }
    assert {name for name, limits in ranges.items() if limits.maximum is not None} == {
        "cmaes",
        "cro",
        "crosl",
        "de",
        "ils",
        "ga",
        "lshade",
        "pso",
        "sa",
        "shade",
        "tabu",
        "vns",
    }
    assert ranges["de"] == ranges["ils"] == ObjectiveRange(1, 1)
    assert objective_range(" NSGAII ") == ranges["nsgaii"]


def test_an_unknown_algorithm_has_no_range() -> None:
    with pytest.raises(InvalidAlgorithmError):
        objective_range("my_plugin")


def test_a_maximum_is_checked_before_the_run() -> None:
    with pytest.raises(ConfigurationError, match="DE takes at most 1 objective; the problem has 2") as error:
        vamos.optimize("zdt1", algorithm="de", max_evaluations=100, pop_size=10)
    assert error.value.details["maximum"] == 1

    spec = vamos.StudySpec(problems=["zdt1"], algorithms=["de"], seeds=[1], max_evaluations=100, pop_size=10)
    with pytest.raises(UnresolvedStudyTaskError, match="UNSUPPORTED_OBJECTIVE_COUNT") as planned:
        vamos.plan_study(spec)
    assert "n_obj <= 1" in str(planned.value)


def _command(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, spec: dict[str, object], *options: str) -> object:
    """Exit code of ``vamos --config`` with this configuration; ``None`` when the command returns."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "config.json").write_text(json.dumps({"version": "1", **spec}), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["vamos", "--config", "config.json", "--output-root", "r", *options])
    try:
        main()
    except SystemExit as stopped:
        return stopped.code
    return None


@pytest.mark.parametrize("options", [[], ["--validate-config"]], ids=["run", "validate-config"])
@pytest.mark.parametrize(
    "spec",
    [
        {"defaults": {"problem": "zdt1", "algorithm": "de", "max_evaluations": 200}},
        {"defaults": {"problem": "dtlz2", "algorithm": "de"}, "problems": {"dtlz2": {"n_obj": 3}}},
    ],
    ids=["zdt1", "problem-block"],
)
def test_the_command_line_checks_a_maximum_before_the_run(
    spec: dict[str, object], options: list[str], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    assert _command(monkeypatch, tmp_path, spec, *options) == 2
    captured = capsys.readouterr()
    assert "DE takes at most 1 objective; the problem has" in captured.err and "nsgaii, moead or spea2" in captured.err
    assert "Max evaluations" not in captured.out and [path.name for path in tmp_path.iterdir()] == ["config.json"]


@pytest.mark.parametrize("options", [[], ["--validate-config"]], ids=["run", "validate-config"])
@pytest.mark.parametrize("algorithm", ["agemoea", "ctaea", "nsgaiii", "rvea", "smsemoa"])
def test_the_command_line_checks_a_minimum_as_optimize_does(
    algorithm: str, options: list[str], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    """VAMOS 1.6.0 ran them below their minimum on the command line, where ``optimize`` refused them."""
    with pytest.raises(ConfigurationError, match="needs at least 2 objectives; the problem has 1") as error:
        vamos.optimize("sphere", algorithm=algorithm, max_evaluations=100, pop_size=10)

    spec = {"defaults": {"problem": "sphere", "algorithm": algorithm, "population_size": 10, "max_evaluations": 100}}
    assert _command(monkeypatch, tmp_path, spec, *options) == 2
    captured = capsys.readouterr()
    assert str(error.value).splitlines()[0] in captured.err and "such as de, cmaes or ga" in captured.err
    assert "Max evaluations" not in captured.out and [path.name for path in tmp_path.iterdir()] == ["config.json"]


def test_the_command_line_counts_the_objectives_of_the_problem_block(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    defaults = {"problem": "dtlz2", "algorithm": "de", "population_size": 6, "max_evaluations": 12, "engine": "numpy"}
    assert _command(monkeypatch, tmp_path, {"defaults": defaults, "problems": {"dtlz2": {"n_obj": 1, "n_var": 5}}}) is None
    assert len(list(tmp_path.rglob("manifest.json"))) == 1


def test_a_set_of_problems_leaves_out_those_above_the_maximum(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from vamos.foundation.problem import resolver

    monkeypatch.setitem(resolver.PROBLEM_SET_PRESETS, "some", ("zdt1", "sphere"))
    defaults = {"problem_set": "some", "algorithm": "de", "population_size": 6, "max_evaluations": 12, "engine": "numpy"}
    assert _command(monkeypatch, tmp_path, {"defaults": defaults}) not in (None, 0)
    assert [path.parents[3].name for path in tmp_path.rglob("manifest.json")] == ["SPHERE"]


def test_what_the_catalogue_knows_about_a_problem() -> None:
    assert catalog.runs_on("nsgaii", n_obj=2, encoding="permutation") and not catalog.runs_on("nsgaiii", n_obj=1, encoding="real")
    assert catalog.runs_on("de", n_obj=1, encoding="real") and not catalog.runs_on("de", n_obj=2, encoding="real")
    assert not catalog.runs_on("de", n_obj=1, encoding="binary") and catalog.runs_on("ils", n_obj=1, encoding="binary")
    assert catalog.runs_on("smpso", n_obj=2, encoding="mixed") and not catalog.runs_on("smpso", n_obj=2, encoding="permutation")
    assert catalog.runs_on("my_plugin", n_obj=1, encoding="mixed")


@pytest.mark.parametrize("problem", ["zdt1", "bin_knapsack", "int_alloc", "mixed_design", "tsp6", "sphere", "tsp_kroa100"])
def test_every_built_in_algorithm_runs_on_the_problems_it_is_meant_for_and_on_no_other(problem: str) -> None:
    instance = vamos.make_problem_selection(problem).instantiate()
    for name in catalog.ENABLED_ALGORITHMS:
        sizes = {} if name in catalog.POPULATION_FREE_ALGORITHMS else {"pop_size": 10}
        if catalog.runs_on(name, n_obj=instance.n_obj, encoding=instance.encoding):
            assert vamos.optimize(problem, algorithm=name, max_evaluations=40, seed=1, engine="numpy", **sizes).data["evaluations"] == 40
        else:
            with pytest.raises(ValueError):
                vamos.optimize(problem, algorithm=name, max_evaluations=40, seed=1, engine="numpy", **sizes)
