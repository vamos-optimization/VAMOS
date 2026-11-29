"""PESA-II's tuning spaces (development after 1.5.2): one per encoding, whose defaults are ``PESA2Config.default()``.

The spaces tune the grid's ``bisections``, the internal population, the encoding's crossovers and
mutations with their rates and parameters, the external archive, and for real variables the
initializer and the repair; region-based selection is PESA-II's own, so they have no selection.
``vamos tune`` and Studio offer them.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from vamos.algorithms import PESA2Config
from vamos.engine.algorithm.config.pesa2 import PESA2_DEFAULT_BISECTIONS, PESA2_DEFAULT_INTERNAL_POPULATION_SIZE
from vamos.engine.tuning import config_from_assignment
from vamos.engine.tuning.grammar import builtin_parameter_space
from vamos.engine.tuning.grammar.default_check import default_assignment
from vamos.engine.tuning.racing import bridge_spaces
from vamos.engine.variation.helpers import resolve_prob_expression
from vamos.experiment.unified import optimize
from vamos.foundation.problem.registry import make_problem_selection

# Each space, its encoding and a problem of that encoding.
SPACES = {
    "pesa2": ("real", "zdt1", {"n_var": 10}),
    "pesa2_binary": ("binary", "bin_knapsack", {}),
    "pesa2_integer": ("integer", "int_alloc", {}),
    "pesa2_permutation": ("permutation", "tsp6", {}),
    "pesa2_mixed": ("mixed", "mixed_design", {}),
}


def _problem(name: str) -> Any:
    _, key, kwargs = SPACES[name]
    return make_problem_selection(key, **kwargs).instantiate()


def _resolved(config: PESA2Config, n_var: int) -> dict[str, Any]:
    """``config`` as a mapping, with the mutation's ``"k/n"`` probability resolved and ``pm`` named ``polynomial``."""
    fields = config.to_dict()
    name, params = fields["mutation"]
    params = {**params, "prob": resolve_prob_expression(params.get("prob"), n_var, default=float("nan"))}
    return {**fields, "mutation": ("polynomial" if name == "pm" else name, params)}


@pytest.mark.parametrize("name", sorted(SPACES))
def test_each_encoding_has_a_space_of_the_grid_the_internal_population_and_the_variation(name: str) -> None:
    space = builtin_parameter_space(name)
    names = set(space.names())

    assert (space.algorithm, space.encoding, space.variant) == ("pesa2", SPACES[name][0], name)
    assert getattr(bridge_spaces, f"build_{name}_config_space")().grammar == space
    bisections = space.parameter("bisections")
    assert (bisections.type, bisections.range, bisections.default) == ("int", (2, 8), PESA2_DEFAULT_BISECTIONS)
    internal = space.parameter("internal_population_size")
    assert (internal.type, internal.range, internal.default) == ("int", (2, 50), PESA2_DEFAULT_INTERNAL_POPULATION_SIZE)
    assert {"crossover", "mutation", "external_archive"} <= names
    assert not {"pop_size", "selection", "tournament_size", "constraint_handling"} & names
    # The initializer and the repair are those of the real-coded spaces; the discrete spaces have neither, as SMS-EMOA's.
    assert ({"initial_solutions", "repair"} <= names) is (space.encoding == "real")


@pytest.mark.parametrize("name", sorted(SPACES))
def test_the_default_assignment_builds_the_default_configuration_and_runs_as_it(name: str) -> None:
    space, problem = builtin_parameter_space(name), _problem(name)
    n_var = int(problem.n_var)
    tuned = config_from_assignment(name, default_assignment(space, pop_size=10, n_obj=int(problem.n_obj)))
    reference = PESA2Config.default(pop_size=10, n_var=n_var, encoding=space.encoding)

    assert isinstance(tuned, PESA2Config)
    # The mutation probability is the factor's "1.0/n", which the run resolves to the default's 1/n.
    assert _resolved(tuned, n_var) == _resolved(reference, n_var)
    runs = [
        optimize(problem, algorithm="pesa2", algorithm_config=config, max_evaluations=80, seed=3, engine="numpy")
        for config in (tuned, reference)
    ]
    assert 1 <= runs[0].F.shape[0] <= 10
    np.testing.assert_array_equal(np.asarray(runs[0].X), np.asarray(runs[1].X))
    np.testing.assert_array_equal(runs[0].F, runs[1].F)


def test_the_tuned_values_reach_the_configuration() -> None:
    base = {"pop_size": 20, "n_obj": 2}
    real = config_from_assignment(
        "pesa2",
        {
            **base,
            "bisections": 3,
            "internal_population_size": 8,
            "initial_solutions": "scatter",
            "scatter_base_size_factor": 0.5,
            "crossover": "blx_alpha",
            "crossover_probability": 0.8,
            "crossover_alpha": 0.3,
            "mutation": "gaussian",
            "mutation_probability_factor": 2.0,
            "gaussian_sigma": 0.2,
            "repair": "reflect",
            "external_archive": "bounded",
            "archive_prune_policy": "hv",
        },
    )
    assert isinstance(real, PESA2Config)
    assert (real.pop_size, real.internal_population_size, real.bisections) == (20, 8, 3)
    # The scatter initializer's base is a fraction of the internal population it initializes.
    assert real.initializer == {"type": "scatter", "base_size": 4}
    assert real.crossover == ("blx_alpha", {"prob": 0.8, "alpha": 0.3})
    assert real.mutation == ("gaussian", {"prob": "2.0/n", "sigma": 0.2})
    assert real.repair == ("reflect", {})
    assert real.external_archive is not None and (real.external_archive.capacity, real.external_archive.pruning) == (20, "hv")

    permutation = config_from_assignment(
        "pesa2_permutation", {**base, "crossover": "pmx", "crossover_probability": 0.9, "mutation": "inversion", "mutation_prob": 0.25}
    )
    assert (permutation.crossover, permutation.mutation) == (("pmx", {"prob": 0.9}), ("inversion", {"prob": 0.25}))
    binary = config_from_assignment(
        "pesa2_binary", {**base, "crossover": "hux", "mutation": "segment_inversion", "mutation_probability_factor": 0.5}
    )
    assert binary.mutation == ("segment_inversion", {"prob": "0.5/n"})
    integer = config_from_assignment(
        "pesa2_integer", {**base, "crossover": "sbx", "sbx_distribution_index": 10.0, "mutation": "creep", "creep_step": 3}
    )
    assert integer.crossover == ("sbx", {"eta": 10.0}) and integer.mutation == ("creep", {"step": 3})
    mixed = config_from_assignment(
        "pesa2_mixed",
        {**base, "crossover": "mixed", "mutation": "per_segment", "real_mutation": "polynomial", "real_mutation_prob": 0.2},
    )
    assert mixed.mutation == ("mixed", {"real_mutation": "polynomial", "real_mutation_prob": 0.2})
    defaults = config_from_assignment("pesa2_binary", {**base, "crossover": "uniform", "mutation": "bitflip"})
    assert (defaults.bisections, defaults.internal_population_size) == (PESA2_DEFAULT_BISECTIONS, PESA2_DEFAULT_INTERNAL_POPULATION_SIZE)
    # A tuned internal population is at most the population, which the tuning budgets cover twice.
    capped = config_from_assignment("pesa2_binary", {**base, "crossover": "uniform", "mutation": "bitflip", "internal_population_size": 30})
    assert capped.internal_population_size == 20


def test_vamos_tune_offers_the_pesa2_spaces_and_a_smoke_run_tunes_pesa2(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    from vamos.experiment.cli import tune as tune_cli
    from vamos.experiment.cli._tune_spaces import BUILDERS

    # As for SMS-EMOA and PAES, the command offers every space but the mixed one.
    assert {name for name in BUILDERS if name.startswith("pesa2")} == set(SPACES) - {"pesa2_mixed"}
    argv = ["--problem", "zdt1", "--algorithm", "pesa2", "--backend", "random", "--smoke", "--output-dir", str(tmp_path)]
    with caplog.at_level(logging.WARNING):
        assert tune_cli.main(argv) == 0

    assert not [record for record in caplog.records if record.getMessage().startswith("[tune] evaluation failed")]
    assert list(tmp_path.rglob("best_config_active.json"))


@pytest.mark.parametrize("name", sorted(SPACES))
def test_studio_offers_pesa2_for_every_encoding_with_its_space(name: str) -> None:
    from vamos.ux.studio.algorithm_form import algorithms_for_encoding, build_algorithm_form

    encoding = SPACES[name][0]
    form = build_algorithm_form("pesa2", encoding=encoding, n_var=12, n_obj=2, pop_size=40)

    assert "pesa2" in algorithms_for_encoding(encoding)
    assert form is not None and form.grammar == builtin_parameter_space(name)
    assert isinstance(form.baseline, PESA2Config)
    default = PESA2Config.default(pop_size=40, n_var=12, encoding=encoding)
    assert (form.baseline.crossover, form.baseline.mutation) == (default.crossover, default.mutation)
    assert form.resolve(form.start_values()).config is form.baseline
    changed = form.resolve({**form.start_values(), "internal_population_size": 20})
    assert changed.changed == ("internal_population_size",) and changed.config.to_dict()["internal_population_size"] == 20
