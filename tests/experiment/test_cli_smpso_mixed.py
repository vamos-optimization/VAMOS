from __future__ import annotations

import numpy as np

import vamos
from vamos.experiment.cli.main import _run_standard_cli


def test_the_command_line_runs_smpso_on_a_mixed_problem_as_optimize_does(tmp_path):
    """The command line gave SMPSO the polynomial mutation, which does not take mixed variables."""
    _run_standard_cli(
        [
            *("--problem=mixed_design", "--algorithm=smpso", "--population-size=20", "--max-evaluations=200"),
            *("--seed=3", "--engine=numpy", f"--output-root={tmp_path}"),
        ]
    )
    run = next(tmp_path.rglob("manifest.json")).parent
    found = vamos.load_result(run)
    expected = vamos.optimize("mixed_design", algorithm="smpso", pop_size=20, max_evaluations=200, seed=3, engine="numpy")
    np.testing.assert_array_equal(found.F, expected.F)
    np.testing.assert_array_equal(found.X, expected.X)
    assert vamos.verify_run(run).effective_replayability == "exact"
