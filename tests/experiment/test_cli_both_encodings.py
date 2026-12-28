"""``--algorithm both`` runs every algorithm that it chooses for a problem, whatever its encoding."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from vamos.engine.algorithm.catalog import ENABLED_ALGORITHMS, runs_on
from vamos.engine.algorithm.variants import PERMUTATION_COMPATIBLE_ALGORITHMS
from vamos.experiment.cli.main import _run_standard_cli


@pytest.mark.parametrize(("problem", "n_obj"), [("qap_tai12a", 1), ("kroa100", 2)])
def test_both_runs_every_algorithm_for_permutations(problem: str, n_obj: int, tmp_path: Path) -> None:
    _run_standard_cli(
        [
            f"--problem={problem}",
            "--algorithm=both",
            "--population-size=12",
            "--max-evaluations=60",
            "--seed=1",
            "--engine=numpy",
            f"--output-root={tmp_path}",
        ]
    )

    ran = [json.loads(path.read_text(encoding="utf-8"))["resolved_spec"]["algorithm"] for path in tmp_path.rglob("manifest.json")]
    expected = [name for name in ENABLED_ALGORITHMS if runs_on(name, n_obj=n_obj, encoding="permutation")]
    assert len(ran) == len(expected) > 3


def test_the_algorithms_for_permutations_are_those_of_the_catalogue() -> None:
    expected = {name for name in ENABLED_ALGORITHMS if any(runs_on(name, n_obj=n_obj, encoding="permutation") for n_obj in (1, 2, 3))}
    assert expected == PERMUTATION_COMPATIBLE_ALGORITHMS and "ga" in expected
