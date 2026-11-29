"""GDE3's tuning space ``gde3`` (development after 1.5.2), whose defaults are ``GDE3Config.default()``.

GDE3's variation is DE/rand/1/bin alone, so the space tunes the crossover rate CR and the scale
factor F, the initializer, the repair of the bounds and the external archive; it has no crossover,
mutation or selection operator. ``vamos tune`` and Studio offer it.
"""

from __future__ import annotations

import dataclasses
import logging
from pathlib import Path

import numpy as np
import pytest

from vamos.algorithms import GDE3Config
from vamos.engine.tuning import config_from_assignment
from vamos.engine.tuning.grammar import builtin_parameter_space
from vamos.engine.tuning.grammar.default_check import default_assignment
from vamos.engine.tuning.racing import bridge_spaces
from vamos.experiment.unified import optimize
from vamos.foundation.problem.registry import make_problem_selection


def test_the_space_tunes_cr_f_the_initializer_the_repair_and_the_archive() -> None:
    space = builtin_parameter_space("gde3")
    names = set(space.names())

    assert (space.algorithm, space.encoding, space.variant) == ("gde3", "real", "gde3")
    assert bridge_spaces.build_gde3_config_space().grammar == space
    cr, f = space.parameter("de_crossover_rate"), space.parameter("de_scale_factor")
    assert (cr.type, cr.range, cr.default) == ("real", (0.0, 1.0), 0.5)
    assert (f.type, f.range, f.default) == ("real", (0.1, 1.0), 0.5)
    assert {"initial_solutions", "repair", "external_archive"} <= names
    assert not {"pop_size", "crossover", "mutation", "selection", "mutation_probability_factor", "constraint_handling"} & names


def test_the_default_assignment_builds_the_default_configuration_and_runs_as_it() -> None:
    space = builtin_parameter_space("gde3")
    problem = make_problem_selection("zdt1", n_var=10).instantiate()
    tuned = config_from_assignment("gde3", default_assignment(space, pop_size=10, n_obj=2))
    reference = GDE3Config.default(pop_size=10)

    assert tuned == reference
    runs = [
        optimize(problem, algorithm="gde3", algorithm_config=config, max_evaluations=80, seed=3, engine="numpy")
        for config in (tuned, reference)
    ]
    np.testing.assert_array_equal(np.asarray(runs[0].X), np.asarray(runs[1].X))
    np.testing.assert_array_equal(runs[0].F, runs[1].F)


def test_the_tuned_values_reach_the_configuration() -> None:
    config = config_from_assignment(
        "gde3",
        {
            "pop_size": 20,
            "n_obj": 2,
            "de_crossover_rate": 0.1,
            "de_scale_factor": 0.9,
            "initial_solutions": "lhs",
            "repair": "reflect",
            "external_archive": "bounded",
            "archive_prune_policy": "hv",
        },
    )
    assert isinstance(config, GDE3Config)
    assert (config.pop_size, config.cr, config.f, config.initializer, config.repair) == (20, 0.1, 0.9, {"type": "lhs"}, ("reflect", {}))
    assert config.external_archive is not None and (config.external_archive.capacity, config.external_archive.pruning) == (20, "hv")
    # The names the bridges read, as stored assignments use them.
    legacy = config_from_assignment("gde3", {"pop_size": 20, "de_cr": 0.3, "de_f": 0.4, "external_archive": "unbounded"})
    assert (legacy.cr, legacy.f) == (0.3, 0.4)
    assert legacy.external_archive is not None and legacy.external_archive.capacity is None


def test_vamos_tune_offers_the_gde3_space_and_a_smoke_run_tunes_gde3(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    from vamos.experiment.cli import tune as tune_cli
    from vamos.experiment.cli._tune_spaces import BUILDERS

    assert "gde3" in BUILDERS
    argv = ["--problem", "zdt1", "--algorithm", "gde3", "--backend", "random", "--smoke", "--output-dir", str(tmp_path)]
    with caplog.at_level(logging.WARNING):
        assert tune_cli.main(argv) == 0

    assert not [record for record in caplog.records if record.getMessage().startswith("[tune] evaluation failed")]
    assert list(tmp_path.rglob("best_config_active.json"))


def test_studio_offers_gde3_for_real_variables_only_with_its_space() -> None:
    from vamos.ux.studio.algorithm_form import algorithms_for_encoding, build_algorithm_form

    form = build_algorithm_form("gde3", encoding="real", n_var=12, n_obj=2, pop_size=40)

    assert "gde3" in algorithms_for_encoding("real")
    assert "gde3" not in algorithms_for_encoding("binary")
    assert form is not None and form.grammar == builtin_parameter_space("gde3")
    # Studio runs the default configuration and reports its whole population.
    assert form.baseline == dataclasses.replace(GDE3Config.default(pop_size=40), result_mode="population")
    assert form.resolve(form.start_values()).config is form.baseline
    changed = form.resolve({**form.start_values(), "de_crossover_rate": 0.2})
    assert changed.changed == ("de_crossover_rate",) and changed.config.to_dict()["cr"] == 0.2
