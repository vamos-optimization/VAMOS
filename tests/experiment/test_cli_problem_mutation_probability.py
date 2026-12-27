from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import vamos
from vamos.experiment.cli.main import _run_standard_cli

FACTOR = {"mutation_prob_factor": 2.0}
# The algorithms whose configuration has the factor.
WITH_FACTOR = ("agemoea", "ibea", "moead", "nsgaii", "nsgaiii", "rvea", "smsemoa", "spea2")


def _mutation(**params: object) -> dict[str, object]:
    return {"mutation": {"method": "pm", **params}}


def _front(tmp_path: Path, name: str, algorithm: str, defaults: dict[str, Any], block: dict[str, Any]) -> np.ndarray:
    """The objectives of a run of ZDT1 with these blocks of the algorithm in ``defaults`` and in ``problems.zdt1``."""
    shared = {"algorithm": algorithm, "population_size": 20, "max_evaluations": 200, "engine": "numpy", "seed": 1}
    spec = {"version": "1", "defaults": {**shared, algorithm: defaults}, "problems": {"zdt1": {algorithm: block}}}
    config = tmp_path / f"{name}.json"
    config.write_text(json.dumps(spec), encoding="utf-8")
    _run_standard_cli([f"--config={config}", "--problem=zdt1", f"--output-root={tmp_path / name}"])
    return vamos.load_result(next((tmp_path / name).rglob("manifest.json")).parent).F


@pytest.mark.parametrize("algorithm", WITH_FACTOR)
def test_a_problem_probability_wins_over_a_factor_of_the_defaults(tmp_path: Path, algorithm: str) -> None:
    alone = _front(tmp_path, "alone", algorithm, {}, _mutation(prob=0.5))
    with_factor = _front(tmp_path, "factor", algorithm, {**_mutation(), **FACTOR}, _mutation(prob=0.5))
    np.testing.assert_array_equal(with_factor, alone)


@pytest.mark.parametrize(
    ("defaults", "block"),
    [
        ({**_mutation(), **FACTOR}, {}),
        ({**_mutation(), **FACTOR}, _mutation(eta=20.0)),
        (_mutation(prob=0.5), {**_mutation(), **FACTOR}),
        (_mutation(prob=0.5), FACTOR),
        (FACTOR, {**_mutation(prob=0.5), **FACTOR}),
    ],
)
def test_a_factor_that_no_later_probability_replaces_stays(tmp_path: Path, defaults: dict[str, Any], block: dict[str, Any]) -> None:
    expected = _front(tmp_path, "expected", "nsgaii", {}, {**_mutation(), **FACTOR})
    np.testing.assert_array_equal(_front(tmp_path, "run", "nsgaii", defaults, block), expected)
    assert not np.array_equal(expected, _front(tmp_path, "probability", "nsgaii", {}, _mutation(prob=0.5)))


def test_the_factor_stays_for_the_other_problems(tmp_path: Path) -> None:
    from argparse import Namespace

    from vamos.experiment.cli.orchestration import _effective_variation

    args = Namespace(nsgaii_variation=FACTOR, moead_variation=FACTOR)
    override = {"nsgaii": _mutation(prob=0.5)}
    assert _effective_variation(args, override, "nsgaii") == _mutation(prob=0.5)
    assert _effective_variation(args, override, "moead") == FACTOR
    assert _effective_variation(args, {}, "nsgaii") == FACTOR
