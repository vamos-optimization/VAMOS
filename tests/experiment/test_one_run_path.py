"""VAMOS 2.0: the command line and ``optimize`` run an algorithm along one path, ``prepare_run``, whatever the algorithm."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import vamos
from vamos.engine.algorithm.registry import get_algorithms_registry
from vamos.exceptions import ConfigurationError
from vamos.experiment.experiment_config import ExperimentConfig
from vamos.experiment.runner import run_single
from vamos.foundation.problem.registry import make_problem_selection

PLUGIN = "_one_path_plugin"


@pytest.fixture
def received() -> Iterator[list[dict[str, Any]]]:
    """The configurations that a plugin's builder receives, in run order."""
    configurations: list[dict[str, Any]] = []

    class _Plugin:
        def __init__(self, config: dict[str, Any]) -> None:
            self.config = config

        def run(self, problem: Any, termination: Any, seed: int, eval_strategy: Any = None, live_viz: Any = None) -> dict[str, Any]:
            size = self.config["pop_size"]
            X = np.tile(np.arange(problem.n_var, dtype=float), (size, 1))
            return {"X": X, "F": np.ones((size, problem.n_obj)), "evaluations": size}

    def build(config: dict[str, Any], kernel: object) -> _Plugin:
        configurations.append(dict(config))
        return _Plugin(dict(config))

    registry = get_algorithms_registry()
    registry.register(PLUGIN, build)
    yield configurations
    registry._items.pop(PLUGIN)


def _command_line(problem: str, algorithm: str, root: Path, **sizes: Any) -> dict[str, Any]:
    config = ExperimentConfig(output_root=str(root), population_size=8, max_evaluations=80, seed=3, **sizes)
    return run_single("numpy", algorithm, make_problem_selection(problem), config)


@pytest.mark.parametrize("problem", ["zdt1", "tsp6"])
def test_a_plugin_receives_one_configuration_from_both(problem: str, received: list[dict[str, Any]], tmp_path: Path) -> None:
    # In VAMOS 1.6.0 optimize gave neither offspring_size nor encoding, and the command line rejected the permutations.
    instance = make_problem_selection(problem).instantiate()

    vamos.optimize(problem, algorithm=PLUGIN, pop_size=8, max_evaluations=80, seed=3, engine="numpy")
    _command_line(problem, PLUGIN, tmp_path)

    expected = {"pop_size": 8, "offspring_size": 8, "n_var": instance.n_var, "n_obj": 2, "encoding": instance.encoding}
    assert received == [expected, expected]


def test_a_plugin_receives_the_offspring_population_of_the_command_line(received: list[dict[str, Any]], tmp_path: Path) -> None:
    _command_line("zdt1", PLUGIN, tmp_path, offspring_population_size=4)

    assert [config["offspring_size"] for config in received] == [4]


@pytest.mark.parametrize(("problem", "algorithm"), [("sphere", "de"), ("sphere", "nsgaii"), ("tsp_kroa100", "sa")])
def test_a_command_line_run_with_one_objective_saves_its_best_solution(problem: str, algorithm: str, tmp_path: Path) -> None:
    size = {} if algorithm == "sa" else {"pop_size": 8}
    ours = vamos.optimize(problem, algorithm=algorithm, max_evaluations=80, seed=3, engine="numpy", **size)

    metrics = _command_line(problem, algorithm, tmp_path)

    saved = vamos.load_result(metrics["output_dir"])
    np.testing.assert_array_equal(saved.F, ours.F)
    for key in ("X", "F"):
        np.testing.assert_array_equal(saved.data["incumbent"][key], ours.data["incumbent"][key])


def test_the_command_line_checks_the_problem_and_the_budget_as_optimize_does(tmp_path: Path) -> None:
    config = ExperimentConfig(output_root=str(tmp_path), population_size=20, max_evaluations=10)
    with pytest.raises(ConfigurationError, match="max_evaluations must be >= pop_size"):
        run_single("numpy", "nsgaii", make_problem_selection("zdt1"), config)

    assert list(tmp_path.iterdir()) == []
