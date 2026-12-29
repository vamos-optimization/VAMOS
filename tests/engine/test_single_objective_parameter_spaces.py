"""The tuning spaces of the algorithms for one objective: what each choice of a space gives to the configuration.

The tests of every built-in space (its defaults run as the algorithm's, its draws run) cover these too.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

import vamos
from vamos.algorithms import config_from_values
from vamos.engine.algorithm.catalog import SUPPORTED_ENCODINGS
from vamos.engine.tuning import config_from_assignment
from vamos.engine.tuning.grammar import ParameterSpaceError, builtin_parameter_space, builtin_parameter_space_names
from vamos.experiment.cli._tune_spaces import BUILDERS

from ._one_objective import ONE_OBJECTIVE, one_objective_problem

ENCODINGS = ("real", "binary", "integer", "permutation", "mixed")
SUBSTRATES = (
    ("harmony_substrate", ("harmony", {"memory_rate": 0.95, "adjust_rate": 0.1, "width": 0.01})),
    ("differential_substrate", ("differential", {"f": 0.6})),
    ("two_point_substrate", ("two_point", {})),
    ("falling_gaussian_substrate", ("gaussian", {"start": 0.2, "end": 0.02, "prob": 1.0})),
    ("multi_point_substrate", ("multi_point", {"points": 4})),
    ("growing_gaussian_substrate", ("gaussian", {"start": 0.02, "end": 0.2, "prob": 1.0})),
)


def _values(space: str, **chosen: Any) -> dict[str, Any]:
    """The defaults of ``space`` with other choices, without the parameters that those choices leave out."""
    grammar = builtin_parameter_space(space)
    values = {**grammar.default_values(), **chosen}
    absent = {
        child.name
        for parent in grammar.walk()
        for value, production in zip(parent.values, parent.productions, strict=False)
        if values.get(parent.name) != value
        for child in production
    }
    return {name: value for name, value in values.items() if name not in absent}


def _config(space: str, *, pop_size: int = 20, **chosen: Any) -> Any:
    return config_from_values(space, _values(space, **chosen), pop_size=pop_size)


def _none_of(*kept: str) -> dict[str, str]:
    return {name: "true" if name in kept else "false" for name, _ in SUBSTRATES}


@pytest.mark.parametrize("algorithm", ONE_OBJECTIVE)
def test_there_is_a_space_for_every_encoding_that_the_algorithm_runs(algorithm: str) -> None:
    spaces = {
        space.encoding: name for name in builtin_parameter_space_names() if (space := builtin_parameter_space(name)).algorithm == algorithm
    }
    assert sorted(spaces) == sorted(SUPPORTED_ENCODINGS.get(algorithm, ENCODINGS))
    assert set(spaces.values()) <= set(BUILDERS)  # ``vamos tune --algorithm`` takes them all


@pytest.mark.parametrize(
    ("value", "strategy"),
    [("rand_1_bin", "rand/1/bin"), ("best_1_bin", "best/1/bin"), ("current_to_best_1_bin", "current-to-best/1/bin")],
)
def test_the_strategies_of_de(value: str, strategy: str) -> None:
    config = _config("de", de_strategy=value, de_crossover_rate=0.3, de_scale_factor=0.8)
    assert (config.strategy, config.cr, config.f) == (strategy, 0.3, 0.8)


def test_the_history_of_shade_and_lshade() -> None:
    settings = {"memory_size": 9, "archive_rate": 1.5, "archive_stores": "trial"}
    for config in (_config("shade", **settings), _config("lshade", p_best_rate=0.2, **settings)):
        assert {name: getattr(config, name) for name in settings} == settings
    assert config.p == 0.2 and config.pop_size == 20


def test_every_pair_of_weights_of_pso_has_a_constriction_factor() -> None:
    space = builtin_parameter_space("pso")
    assert space.parameter("c1").range[0] + space.parameter("c2").range[0] > 4.0  # type: ignore[index]
    config = _config("pso", topology="global", c1=2.01, c2=2.5, vmax_fraction=0.05)
    assert (config.topology, config.c1, config.c2, config.vmax_fraction) == ("global", 2.01, 2.5, 0.05)


def test_the_step_and_the_restarts_of_cmaes() -> None:
    config = _config("cmaes", sigma=0.5, restart_growth=1.0)
    assert (config.sigma, config.restart_growth, config.pop_size) == (0.5, 1.0, 20)


def test_the_replacement_and_the_selection_of_ga() -> None:
    config = _config("ga_binary", offspring_ratio=0, replacement="generational", elites=5, selection="random")
    assert (config.replacement, config.elites, config.selection, config.offspring_size) == ("generational", 5, ("random", {}), 1)
    assert _config("ga", replacement="generational", elites=5, pop_size=4).elites == 3  # a child must be able to enter
    default = _config("ga", offspring_ratio=0.5, tournament_size=4)
    assert (default.replacement, default.elites, default.selection, default.offspring_size) == (
        "plus",
        None,
        ("tournament", {"size": 4}),
        10,
    )


REEF = {
    "occupancy": 0.5,
    "spawning_fraction": 0.6,
    "budding_fraction": 0.2,
    "depredation_fraction": 0.2,
    "depredation_probability": 0.5,
    "depredation_schedule": "constant",
}


@pytest.mark.parametrize("space", ["cro", "crosl"])
def test_the_reef(space: str) -> None:
    config = _config(space, settlement_attempts=5, **REEF)
    assert config.attempts == 5 and {name: getattr(config, name) for name in REEF} == REEF


@pytest.mark.parametrize(
    "kept", [(), ("harmony_substrate",), ("two_point_substrate", "growing_gaussian_substrate"), tuple(n for n, _ in SUBSTRATES)]
)
def test_a_reef_has_the_substrates_that_the_space_turns_on(kept: tuple[str, ...]) -> None:
    config = _config("crosl", **_none_of(*kept))
    assert config.substrates == (tuple(entry for name, entry in SUBSTRATES if name in kept) or (("two_point", {}),))


def test_the_parameters_of_the_substrates_reach_the_reef() -> None:
    config = _config(
        "crosl",
        harmony_memory_rate=0.8,
        harmony_adjust_rate=0.3,
        harmony_width=0.05,
        de_scale_factor=0.9,
        multi_point_cuts=7,
        falling_gaussian_start=0.4,
        falling_gaussian_end=0.03,
        growing_gaussian_start=0.03,
        growing_gaussian_end=0.4,
        crossover_substrate="true",
        crossover="sbx",
        crossover_probability=0.8,
        sbx_distribution_index=7.0,
    )
    assert config.substrates == (
        ("harmony", {"memory_rate": 0.8, "adjust_rate": 0.3, "width": 0.05}),
        ("differential", {"f": 0.9}),
        ("two_point", {}),
        ("gaussian", {"start": 0.4, "end": 0.03, "prob": 1.0}),
        ("multi_point", {"points": 7}),
        ("gaussian", {"start": 0.03, "end": 0.4, "prob": 1.0}),
        ("sbx", {"prob": 0.8, "eta": 7.0}),
    )


def test_a_parameter_belongs_to_its_substrate() -> None:
    values = {**_values("crosl", **_none_of("two_point_substrate")), "harmony_width": 0.05}
    with pytest.raises(ParameterSpaceError, match="harmony_width"):
        config_from_values("crosl", values, pop_size=20)


def test_the_local_search_and_the_restart_of_a_reef_can_be_left_out() -> None:
    config = _config("crosl", local_search="false", reef_restart="false")
    assert (config.local_search_interval, config.restart_steps) == (None, None)
    config = _config("crosl", local_search_interval=9, local_search_step=0.5, restart_steps=7, restart_diversity=0.05)
    assert (config.local_search_interval, config.local_search_step, config.restart_steps, config.restart_diversity) == (9, 0.5, 7, 0.05)


def test_a_reef_with_the_crossover_alone_is_that_of_cro() -> None:
    chosen = {"crossover": "blx_alpha", "crossover_probability": 0.9, "crossover_alpha": 0.3, "settlement_attempts": 2, **REEF}
    several = _config("crosl", crossover_substrate="true", local_search="false", reef_restart="false", **_none_of(), **chosen)
    one = _config("cro", **chosen)
    problem = one_objective_problem("cro")
    runs = [
        vamos.optimize(problem, algorithm=name, algorithm_config=config, max_evaluations=600, seed=3)
        for name, config in (("crosl", several), ("cro", one))
    ]
    np.testing.assert_array_equal(runs[0].X, runs[1].X)


@pytest.mark.parametrize("algorithm", ["ils", "vns", "sa", "tabu"])
def test_the_moves_are_the_problems_unless_the_space_names_them(algorithm: str) -> None:
    assert _config(f"{algorithm}_permutation").neighborhood is None
    assert _config(f"{algorithm}_permutation", neighborhood="insertion").neighborhood == "insertion"
    assert "neighborhood" not in builtin_parameter_space(f"{algorithm}_binary").names()


def test_the_perturbation_of_ils() -> None:
    chosen = {"improvement": "best", "acceptance": "random_walk"}
    for space, settings, expected in (
        ("ils_permutation", {}, None),
        ("ils_permutation", {"perturbation": "double_bridge"}, ("double_bridge", {})),
        ("ils_permutation", {"perturbation": "swap", "perturbation_strength": 6}, ("swap", {"strength": 6})),
        ("ils_binary", {"perturbation_strength": 6}, ("bit_flip", {"strength": 6})),
    ):
        config = _config(space, **chosen, **settings)
        assert (config.perturbation, config.improvement, config.acceptance) == (expected, "best", "random_walk")


def test_the_shaking_of_vns() -> None:
    config = _config("vns_permutation", improvement="first", shaking="k_opt", largest_shaking="limited", k_max=12, k_step=3)
    assert (config.improvement, config.shaking, config.k_max, config.k_step) == ("first", "k_opt", 12, 3)
    default = _config("vns_binary")
    assert (default.shaking, default.k_max, default.k_step) == (None, None, 1)


def test_the_cooling_of_simulated_annealing() -> None:
    settings = {"initial_acceptance": 0.6, "cooling": 0.9, "size_factor": 2.0, "min_acceptance": 0.01}
    config = _config("sa_binary", **settings)
    assert {name: getattr(config, name) for name in settings} == settings


def test_the_tenure_and_the_aspiration_of_tabu_search() -> None:
    config = _config("tabu_permutation", tenure="given", tenure_min=8, tenure_spread=0, aspiration_age="given", aspiration_moves=50)
    assert (config.tenure_min, config.tenure_max, config.aspiration_age) == (8, 8, 50)
    default = _config("tabu_binary")
    assert (default.tenure_min, default.tenure_max, default.aspiration_age) == (None, None, None)


SPACES = [name for name in builtin_parameter_space_names() if builtin_parameter_space(name).algorithm in ONE_OBJECTIVE]


def test_the_spaces_of_real_variables_do_not_offer_to_round_them() -> None:
    offered = {name: builtin_parameter_space(name).parameter("repair").values for name in ("de", "shade", "lshade", "ga", "cro", "crosl")}
    assert not any("round" in values for values in offered.values()), offered


@pytest.mark.parametrize("name", SPACES)
def test_every_parameter_of_a_space_changes_the_configuration(name: str) -> None:
    space = builtin_parameter_space(name)
    # A choice with parameters of its own is in the tests above; the names of the operators are here too.
    unseen = {parameter.name for parameter in space.walk() if not any(parameter.productions) and len(parameter.values) != 1}
    run = {"pop_size": 30, "n_obj": 1}
    rng = np.random.default_rng(5)
    for _ in range(400):
        values = space.sample(rng)
        built = config_from_assignment(name, {**values, **run}).to_dict()
        for parameter in sorted(unseen & set(values)):
            node = space.parameter(parameter)
            others = [value for value in node.values or node.range or () if value != values[parameter]]
            if all(config_from_assignment(name, {**values, parameter: value, **run}).to_dict() != built for value in others):
                unseen.discard(parameter)
        if not unseen:
            break
    assert not unseen
