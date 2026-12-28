from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import vamos
from vamos.experiment.cli.main import _run_standard_cli


def _run(tmp_path: Path, name: str, spec: dict[str, Any], *options: str) -> tuple[tuple[int, int], np.ndarray]:
    """Population and offspring of a run of ZDT1, from what it records (no offspring size is the population), and its front."""
    config = tmp_path / f"{name}.json"
    defaults = {"algorithm": "nsgaii", "max_evaluations": 200, "engine": "numpy", "seed": 1, **spec.get("defaults", {})}
    config.write_text(json.dumps({"version": "1", "defaults": defaults, "problems": spec.get("problems", {})}), encoding="utf-8")
    _run_standard_cli([f"--config={config}", "--problem=zdt1", f"--output-root={tmp_path / name}", *options])
    run = next((tmp_path / name).rglob("manifest.json"))
    recorded = json.loads(run.read_text(encoding="utf-8"))["resolved_spec"]["algorithm"]["config"]
    return (recorded["pop_size"], recorded["offspring_size"] or recorded["pop_size"]), vamos.load_result(run.parent).F


@pytest.mark.parametrize("population", [10, 30])
def test_the_offspring_follow_the_population_of_the_problem(tmp_path, population):
    """The offspring size that nobody sets was the population of ``defaults``: another NSGA-II ran."""
    defaults = {"population_size": 20}
    sizes, front = _run(tmp_path, "block", {"defaults": defaults, "problems": {"zdt1": {"population_size": population}}})
    expected_sizes, expected = _run(tmp_path, "defaults", {"defaults": {"population_size": population}})
    assert sizes == expected_sizes == (population, population)
    np.testing.assert_array_equal(front, expected)


@pytest.mark.parametrize(
    ("defaults", "block", "options", "sizes"),
    [
        ({"offspring_population_size": 20}, {"population_size": 30}, (), (30, 20)),
        ({}, {"population_size": 30, "offspring_population_size": 10}, (), (30, 10)),
        ({}, {"population_size": 30}, ("--offspring-population-size=12",), (30, 12)),
        ({"population_size": 20}, {"offspring_population_size": 10}, (), (20, 10)),
        ({"population_size": 20}, {}, (), (20, 20)),
    ],
)
def test_an_offspring_size_that_is_set_stays(tmp_path, defaults, block, options, sizes):
    assert _run(tmp_path, "run", {"defaults": defaults, "problems": {"zdt1": block}}, *options)[0] == sizes


def test_an_offspring_size_must_be_positive(tmp_path, capsys):
    with pytest.raises(SystemExit):
        _run(tmp_path, "run", {}, "--offspring-population-size=0")
    assert "--offspring-population-size must be positive." in capsys.readouterr().err
