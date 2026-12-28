"""The first configuration file of the command-line guide runs every problem that it describes."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest
import yaml

from vamos.experiment.cli import orchestration
from vamos.experiment.cli.main import _run_standard_cli

GUIDE = Path(__file__).resolve().parents[2] / "docs" / "guide" / "cli.md"
EXAMPLE = re.search(
    r"^Config files \(YAML/JSON\)$.*?^```yaml\n(.*?)^```", GUIDE.read_text(encoding="utf-8"), flags=re.DOTALL | re.MULTILINE
)


def _run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *options: str) -> Any:
    """The arguments and the problem that the example gives to the run with these options. Nothing runs."""
    assert EXAMPLE is not None
    path = tmp_path / "spec.yaml"
    path.write_text(EXAMPLE[1], encoding="utf-8")
    runs: list[Any] = []
    monkeypatch.setattr(
        orchestration, "execute_problem_suite", lambda args, problem, config, **_kwargs: runs.append((args, problem, config))
    )
    _run_standard_cli([f"--config={path}", f"--output-root={tmp_path / 'results'}", *options])
    (run,) = runs
    return run


def test_every_problem_of_the_example_runs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert EXAMPLE is not None
    problems = list(yaml.safe_load(EXAMPLE[1])["problems"])
    assert "bin_knapsack" in problems

    for problem in ("zdt1", "dtlz2", *problems):
        assert _run(tmp_path, monkeypatch, f"--problem={problem}")[1].spec.key == problem


def test_the_example_runs_as_the_guide_says(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """ "--problem bin_knapsack --population-size 40 --seed 3 runs 40 solutions with seed 3", and 150 without options."""
    args, _, config = _run(tmp_path, monkeypatch, "--problem=bin_knapsack", "--population-size=40", "--seed=3")
    assert (config.population_size, config.seed, args.n_var) == (40, 3, 30)
    _, _, config = _run(tmp_path, monkeypatch, "--problem=bin_knapsack")
    assert (config.population_size, config.offspring_population_size or config.population_size) == (150, 150)
