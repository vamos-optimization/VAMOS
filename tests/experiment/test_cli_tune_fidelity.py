"""The budgets of ``vamos tune --fidelity-levels``, as docs/topics/tuning.md describes them."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from vamos.engine.tuning.backends import ModelBasedTuner
from vamos.experiment.cli import tune as tune_cli


@pytest.mark.parametrize(
    ("options", "levels"),
    [
        (["--budget", "80", "--fidelity-levels", "20,40"], [20, 40]),
        (["--budget", "40", "--fidelity-levels", "20,80"], [20, 80]),
        (["--budget", "80", "--fidelity-levels", "20,40", "--no-multi-fidelity"], [20, 40, 80]),
        (["--budget", "40", "--fidelity-levels", "20,80", "--no-multi-fidelity"], [20, 40]),
    ],
)
def test_the_largest_level_is_the_full_budget_of_the_search(
    options: list[str], levels: list[int], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    seen: list[list[int]] = []

    def fake_run_backend(args: Any, task: Any, eval_fn: Any, resolved_jobs: int) -> tuple[dict[str, Any], list[Any]]:
        tuner = ModelBasedTuner(task=task, backend="optuna", max_trials=1, seed=1, budget_levels=args.fidelity_levels)
        seen.append(tuner._resolve_budget_levels())
        return task.param_space.sample(np.random.default_rng(0)), []

    # The levels do not depend on the backend of the command, and `random` needs no optional package.
    monkeypatch.setattr(tune_cli, "_run_backend", fake_run_backend)
    argv = ["--problem", "zdt1", "--n-var", "6", "--algorithm", "nsgaii", "--backend", "random", "--pop-size", "20"]
    assert tune_cli.main([*argv, "--n-seeds", "1", *options, "--output-dir", str(tmp_path)]) == 0

    assert seen == [levels]
    (path,) = tmp_path.rglob("tuning_summary.json")
    summary = json.loads(path.read_text(encoding="utf-8"))
    assert summary["budget_per_run"] == levels[-1]
    assert summary["validation_budget"] == int(options[1])
