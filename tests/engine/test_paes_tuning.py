"""PAES's tuning spaces (development after 1.5.2): one per encoding, whose defaults are ``PAESConfig.default()``.

PAES varies by mutation alone, so its spaces tune the grid's ``bisections``, the encoding's mutations
with their rates and parameters, the external archive, and for real variables the initializer and the
repair; they have no crossover and no selection. ``vamos tune`` and Studio offer them.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from vamos.algorithms import PAESConfig
from vamos.engine.algorithm.config.paes import PAES_DEFAULT_BISECTIONS
from vamos.engine.tuning import config_from_assignment
from vamos.engine.tuning.grammar import builtin_parameter_space
from vamos.engine.tuning.grammar.default_check import default_assignment
from vamos.engine.tuning.racing import bridge_spaces
from vamos.engine.variation.helpers import resolve_prob_expression
from vamos.experiment.unified import optimize
from vamos.foundation.problem.registry import make_problem_selection

# Each space, its encoding and a problem of that encoding.
SPACES = {
    "paes": ("real", "zdt1", {"n_var": 10}),
    "paes_binary": ("binary", "bin_knapsack", {}),
    "paes_integer": ("integer", "int_alloc", {}),
    "paes_permutation": ("permutation", "tsp6", {}),
    "paes_mixed": ("mixed", "mixed_design", {}),
}


def _problem(name: str) -> Any:
    _, key, kwargs = SPACES[name]
    return make_problem_selection(key, **kwargs).instantiate()


def _resolved(config: PAESConfig, n_var: int) -> dict[str, Any]:
    """``config`` as a mapping, with the mutation's ``"k/n"`` probability resolved and ``pm`` named ``polynomial``."""
    fields = config.to_dict()
    name, params = fields["mutation"]
    params = {**params, "prob": resolve_prob_expression(params.get("prob"), n_var, default=float("nan"))}
    return {**fields, "mutation": ("polynomial" if name == "pm" else name, params)}


@pytest.mark.parametrize("name", sorted(SPACES))
def test_each_encoding_has_a_space_of_bisections_and_mutation_without_crossover_or_selection(name: str) -> None:
    space = builtin_parameter_space(name)
    names = set(space.names())

    assert (space.algorithm, space.encoding, space.variant) == ("paes", SPACES[name][0], name)
    assert getattr(bridge_spaces, f"build_{name}_config_space")().grammar == space
    bisections = space.parameter("bisections")
    assert (bisections.type, bisections.range, bisections.default) == ("int", (2, 8), PAES_DEFAULT_BISECTIONS)
    assert {"mutation", "external_archive"} <= names
    assert not {"pop_size", "crossover", "crossover_probability", "selection", "tournament_size", "constraint_handling"} & names
    # The initializer and the repair are those of the real-coded spaces; the discrete spaces have neither, as SMS-EMOA's.
    assert ({"initial_solutions", "repair"} <= names) is (space.encoding == "real")


@pytest.mark.parametrize("name", sorted(SPACES))
def test_the_default_assignment_builds_the_default_configuration_and_runs_as_it(name: str) -> None:
    space, problem = builtin_parameter_space(name), _problem(name)
    n_var = int(problem.n_var)
    tuned = config_from_assignment(name, default_assignment(space, pop_size=10, n_obj=int(problem.n_obj)))
    reference = PAESConfig.default(pop_size=10, n_var=n_var, encoding=space.encoding)

    assert isinstance(tuned, PAESConfig)
    # The mutation probability is the factor's "1.0/n", which the run resolves to the default's 1/n.
    assert _resolved(tuned, n_var) == _resolved(reference, n_var)
    runs = [
        optimize(problem, algorithm="paes", algorithm_config=config, max_evaluations=80, seed=3, engine="numpy")
        for config in (tuned, reference)
    ]
    assert 1 <= runs[0].F.shape[0] <= 10
    np.testing.assert_array_equal(np.asarray(runs[0].X), np.asarray(runs[1].X))
    np.testing.assert_array_equal(runs[0].F, runs[1].F)


def test_the_tuned_values_reach_the_configuration() -> None:
    base = {"pop_size": 20, "n_obj": 2}
    real = config_from_assignment(
        "paes",
        {
            **base,
            "bisections": 3,
            "initial_solutions": "lhs",
            "mutation": "gaussian",
            "mutation_probability_factor": 2.0,
            "gaussian_sigma": 0.2,
            "repair": "reflect",
            "external_archive": "bounded",
            "archive_prune_policy": "hv",
        },
    )
    assert isinstance(real, PAESConfig)
    assert (real.pop_size, real.bisections, real.initializer) == (20, 3, {"type": "lhs"})
    assert real.mutation == ("gaussian", {"prob": "2.0/n", "sigma": 0.2})
    assert real.repair == ("reflect", {})
    assert real.external_archive is not None and (real.external_archive.capacity, real.external_archive.pruning) == (20, "hv")

    permutation = config_from_assignment("paes_permutation", {**base, "mutation": "inversion", "mutation_prob": 0.75})
    assert permutation.mutation == ("inversion", {"prob": 0.75})
    binary = config_from_assignment("paes_binary", {**base, "mutation": "segment_inversion", "mutation_probability_factor": 0.5})
    assert binary.mutation == ("segment_inversion", {"prob": "0.5/n"})
    integer = config_from_assignment("paes_integer", {**base, "mutation": "creep", "mutation_probability_factor": 1.0, "creep_step": 3})
    assert integer.mutation == ("creep", {"prob": "1.0/n", "step": 3})
    mixed = config_from_assignment(
        "paes_mixed",
        {**base, "mutation": "per_segment", "real_mutation": "polynomial", "real_mutation_prob": 0.2, "real_mutation_eta": 15.0},
    )
    assert mixed.mutation == ("mixed", {"real_mutation": "polynomial", "real_mutation_prob": 0.2, "real_mutation_eta": 15.0})
    unbounded = config_from_assignment("paes_binary", {**base, "mutation": "bitflip", "external_archive": "unbounded"})
    assert unbounded.external_archive is not None and unbounded.external_archive.capacity is None


def test_vamos_tune_offers_the_paes_spaces_and_a_smoke_run_tunes_paes(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    from vamos.experiment.cli import tune as tune_cli
    from vamos.experiment.cli._tune_spaces import BUILDERS

    # As for SMS-EMOA, the command offers every space but the mixed one.
    assert {name for name in BUILDERS if name.startswith("paes")} == set(SPACES) - {"paes_mixed"}
    argv = ["--problem", "zdt1", "--algorithm", "paes", "--backend", "random", "--smoke", "--output-dir", str(tmp_path)]
    with caplog.at_level(logging.WARNING):
        assert tune_cli.main(argv) == 0

    assert not [record for record in caplog.records if record.getMessage().startswith("[tune] evaluation failed")]
    assert list(tmp_path.rglob("best_config_active.json"))


@pytest.mark.parametrize("name", sorted(SPACES))
def test_studio_offers_paes_for_every_encoding_with_its_space(name: str) -> None:
    from vamos.ux.studio.algorithm_form import algorithms_for_encoding, build_algorithm_form

    encoding = SPACES[name][0]
    form = build_algorithm_form("paes", encoding=encoding, n_var=12, n_obj=2, pop_size=40)

    assert "paes" in algorithms_for_encoding(encoding)
    assert form is not None and form.grammar == builtin_parameter_space(name)
    assert isinstance(form.baseline, PAESConfig)
    assert form.baseline.mutation == PAESConfig.default(pop_size=40, n_var=12, encoding=encoding).mutation
    assert form.resolve(form.start_values()).config is form.baseline
    changed = form.resolve({**form.start_values(), "bisections": 7})
    assert changed.changed == ("bisections",) and changed.config.to_dict()["bisections"] == 7
