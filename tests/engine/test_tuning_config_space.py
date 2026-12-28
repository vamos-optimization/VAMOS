import numpy as np
import pytest

from vamos.engine.algorithm.config import SPEA2Config
from vamos.engine.reference_directions import lattice_size
from vamos.engine.tuning.racing import bridge_spaces
from vamos.engine.tuning.racing.bridge import (
    build_agemoea_binary_config_space,
    build_agemoea_config_space,
    build_agemoea_integer_config_space,
    build_agemoea_permutation_config_space,
    build_ibea_binary_config_space,
    build_ibea_integer_config_space,
    build_ibea_permutation_config_space,
    build_moead_binary_config_space,
    build_moead_config_space,
    build_moead_integer_config_space,
    build_moead_permutation_config_space,
    build_nsgaii_binary_config_space,
    build_nsgaii_config_space,
    build_nsgaii_integer_config_space,
    build_nsgaii_mixed_config_space,
    build_nsgaii_permutation_config_space,
    build_nsgaiii_binary_config_space,
    build_nsgaiii_integer_config_space,
    build_nsgaiii_permutation_config_space,
    build_rvea_binary_config_space,
    build_rvea_config_space,
    build_rvea_integer_config_space,
    build_rvea_permutation_config_space,
    build_smpso_mixed_config_space,
    build_smsemoa_binary_config_space,
    build_smsemoa_integer_config_space,
    build_smsemoa_permutation_config_space,
    build_spea2_binary_config_space,
    build_spea2_integer_config_space,
    build_spea2_permutation_config_space,
    config_from_assignment,
)
from vamos.engine.tuning.racing.config_space import AlgorithmConfigSpace
from vamos.engine.tuning.racing.io import filter_active_config
from vamos.engine.tuning.racing.param_space import (
    Boolean,
    Categorical,
    Condition,
    ConditionalBlock,
    Int,
    ParamSpace,
    Real,
    _active_assignment,
)
from vamos.engine.tuning.racing.sampler import ModelBasedSampler


def test_param_round_trip_sampling():
    rng = np.random.default_rng(0)
    cat = Categorical("color", ["red", "blue", "green"])
    intval = Int("k", 1, 9)
    floatval = Real("p", 0.1, 0.9)
    boolp = Boolean("flag")
    cati = Categorical("size", [16, 32, 64])

    assignment = {
        "color": cat.sample(rng),
        "k": intval.sample(rng),
        "p": floatval.sample(rng),
        "flag": boolp.sample(rng),
        "size": cati.sample(rng),
    }
    vec = [
        cat.to_unit(assignment["color"]),
        intval.to_unit(assignment["k"]),
        floatval.to_unit(assignment["p"]),
        boolp.to_unit(assignment["flag"]),
        cati.to_unit(assignment["size"]),
    ]
    assert cat.from_unit(vec[0]) in cat.choices
    assert isinstance(intval.from_unit(vec[1]), int)
    assert 0.1 <= floatval.from_unit(vec[2]) <= 0.9
    assert isinstance(boolp.from_unit(vec[3]), bool)
    assert cati.from_unit(vec[4]) in cati.choices


@pytest.mark.parametrize("builder", [build_nsgaii_config_space, build_moead_config_space, build_agemoea_config_space])
def test_mutation_eta_is_active_only_for_polynomial_mutations(builder):
    space = builder()
    param_space = space.to_param_space()
    rng = np.random.default_rng(11)
    seen = set()
    for _ in range(80):
        config = space.sample(rng)
        active = config["mutation"] in {"polynomial", "linked_polynomial"}
        # Each polynomial mutation has its own index: a parameter has one parent.
        assert ("polynomial_mutation_distribution_index" in config) == (config["mutation"] == "polynomial")
        assert ("linked_polynomial_mutation_distribution_index" in config) == (config["mutation"] == "linked_polynomial")
        assert {param.name for param in space.flatten(config)} == set(config)
        param_space.validate(config)
        seen.add(active)
    assert seen == {False, True}


def test_nsgaii_config_space_builds_and_constructs_config():
    rng = np.random.default_rng(2)
    space = build_nsgaii_config_space()
    assignment = space.sample(rng)
    cfg = config_from_assignment("nsgaii", assignment)
    assert cfg.pop_size > 0
    assert cfg.crossover[0] in (
        "sbx",
        "blx_alpha",
        "blx_alpha_beta",
        "arithmetic",
        "whole_arithmetic",
        "laplace",
        "fuzzy",
        "pcx",
        "undx",
        "simplex",
    )
    assert cfg.mutation[0] in (
        "polynomial",
        "linked_polynomial",
        "non_uniform",
        "gaussian",
        "uniform_reset",
        "cauchy",
        "uniform",
        "levy_flight",
        "power_law",
    )


@pytest.mark.parametrize("initializer", ["random", "lhs", "scatter", "sobol", "halton", "obl"])
def test_nsgaii_config_space_supports_full_real_initializer_catalog(initializer: str):
    assignment = {
        "pop_size": 32,
        "offspring_ratio": 1.0,
        "selection": "tournament",
        "selection_size": 2,
        "use_external_archive": False,
        "archive_unbounded": False,
        "initializer": initializer,
        "crossover": "sbx",
        "crossover_prob": 0.9,
        "crossover_eta": 15.0,
        "mutation": "pm",
        "mutation_prob_factor": 1.0,
        "mutation_eta": 20.0,
        "repair": "clip",
    }
    if initializer == "scatter":
        assignment["scatter_base_size_factor"] = 0.5

    cfg = config_from_assignment("nsgaii", assignment)

    assert cfg.initializer is not None
    assert cfg.initializer["type"] == initializer


@pytest.mark.parametrize("selection", ["tournament", "random", "boltzmann", "ranking", "sus"])
def test_nsgaii_config_space_supports_full_selection_catalog(selection: str):
    assignment = {
        "pop_size": 32,
        "offspring_ratio": 1.0,
        "selection": selection,
        "use_external_archive": False,
        "archive_unbounded": False,
        "initializer": "random",
        "crossover": "sbx",
        "crossover_prob": 0.9,
        "crossover_eta": 15.0,
        "mutation": "polynomial",
        "mutation_prob_factor": 1.0,
        "mutation_eta": 20.0,
        "repair": "clip",
    }
    if selection == "tournament":
        assignment["selection_size"] = 2

    cfg = config_from_assignment("nsgaii", assignment)

    assert cfg.selection[0] == selection
    if selection == "tournament":
        assert cfg.selection[1]["size"] == 2
    else:
        assert cfg.selection[1] == {}


def test_nsgaii_archive_unbounded_disables_archive_params():
    space = build_nsgaii_config_space()
    param_space = space.to_param_space()
    assert "tournament_size" in param_space.params
    assert not {"use_external_archive", "archive_unbounded"} & set(param_space.params)
    cfg_disabled = {"external_archive": "none"}
    assert not param_space.is_active("tournament_size", cfg_disabled)
    assert not param_space.is_active("archive_prune_policy", cfg_disabled)
    cfg_random = {"selection": "random", "external_archive": "none"}
    assert not param_space.is_active("tournament_size", cfg_random)
    cfg_tournament = {"selection": "tournament", "external_archive": "none"}
    assert param_space.is_active("tournament_size", cfg_tournament)
    assert not param_space.is_active("archive_prune_policy", {"external_archive": "unbounded"})
    assert param_space.is_active("archive_prune_policy", {"external_archive": "bounded"})


def test_real_tuning_spaces_do_not_expose_none_repair():
    nsgaii_repair = build_nsgaii_config_space().to_param_space().params["repair"]
    assert isinstance(nsgaii_repair, Categorical)
    assert "none" not in nsgaii_repair.choices


def test_nsgaii_permutation_config_space_builds_and_constructs_config():
    rng = np.random.default_rng(3)
    space = build_nsgaii_permutation_config_space()
    assignment = space.sample(rng)
    cfg = config_from_assignment("nsgaii_permutation", assignment)
    assert cfg.pop_size > 0
    assert cfg.crossover[0] in ("ox", "pmx", "edge", "cycle", "position", "aex")
    assert cfg.mutation[0] in ("swap", "insert", "scramble", "inversion", "displacement", "two_opt")


def test_nsgaii_mixed_config_space_builds_and_constructs_config():
    rng = np.random.default_rng(4)
    space = build_nsgaii_mixed_config_space()
    assignment = space.sample(rng)
    cfg = config_from_assignment("nsgaii_mixed", assignment)
    assert cfg.pop_size > 0
    assert cfg.crossover[0] == "mixed"
    assert cfg.mutation[0] == "mixed"
    assert "crossover_prob" not in assignment
    assert "mutation_prob_factor" not in assignment
    assert "perm_crossover" in assignment
    assert "perm_mutation" in assignment
    assert "int_crossover" in assignment
    assert "int_mutation" in assignment
    assert cfg.crossover[1]["perm_crossover"] == assignment["perm_crossover"]
    assert cfg.crossover[1]["int_crossover"] == assignment["int_crossover"]
    assert cfg.mutation[1]["perm_mutation"] == assignment["perm_mutation"]
    assert cfg.mutation[1]["int_mutation"] == assignment["int_mutation"]
    assert "prob" not in cfg.crossover[1]
    assert "prob" not in cfg.mutation[1]


def test_nsgaii_mixed_config_accepts_segment_operator_assignment():
    assignment = {
        "pop_size": 32,
        "offspring_ratio": 1.0,
        "selection": "tournament",
        "selection_size": 2,
        "use_external_archive": False,
        "archive_unbounded": False,
        "crossover": "mixed",
        "mutation": "mixed",
        "perm_crossover": "position",
        "perm_crossover_prob": 0.8,
        "perm_mutation": "swap",
        "perm_mutation_prob": 0.2,
        "real_crossover": "mean",
        "real_crossover_prob": 0.7,
        "real_mutation": "gaussian",
        "real_mutation_prob": 0.1,
        "real_mutation_sigma_factor": 0.15,
        "int_crossover": "sbx",
        "int_crossover_prob": 0.6,
        "int_crossover_eta": 20.0,
        "int_mutation": "polynomial",
        "int_mutation_prob": 0.05,
        "int_mutation_eta": 30.0,
        "cat_crossover": "uniform",
        "cat_crossover_prob": 0.5,
        "cat_mutation": "reset",
        "cat_mutation_prob": 0.25,
    }

    cfg = config_from_assignment("nsgaii_mixed", assignment)

    assert cfg.crossover[0] == "mixed"
    assert cfg.mutation[0] == "mixed"
    assert cfg.crossover[1]["perm_crossover"] == "position"
    assert cfg.crossover[1]["int_crossover"] == "sbx"
    assert cfg.crossover[1]["int_crossover_eta"] == 20.0
    assert cfg.mutation[1]["perm_mutation"] == "swap"
    assert cfg.mutation[1]["int_mutation"] == "polynomial"
    assert cfg.mutation[1]["int_mutation_eta"] == 30.0
    assert cfg.mutation[1]["real_mutation"] == "gaussian"
    assert cfg.mutation[1]["real_mutation_sigma_factor"] == 0.15
    assert "prob" not in cfg.crossover[1]
    assert "prob" not in cfg.mutation[1]


def test_moead_permutation_config_space_builds_and_constructs_config():
    rng = np.random.default_rng(5)
    space = build_moead_permutation_config_space()
    assignment = space.sample(rng)
    cfg = config_from_assignment("moead_permutation", assignment)
    assert cfg.pop_size > 0
    assert cfg.crossover[0] in ("ox", "pmx", "edge", "cycle", "position", "aex")
    assert cfg.mutation[0] in ("swap", "insert", "scramble", "inversion", "displacement", "two_opt")


def test_agemoea_config_space_builds_and_constructs_config():
    rng = np.random.default_rng(6)
    space = build_agemoea_config_space()
    assignment = space.sample(rng)
    cfg = config_from_assignment("agemoea", assignment)
    assert cfg.pop_size > 0
    assert cfg.crossover[0] in ("sbx", "blx_alpha", "arithmetic", "pcx", "undx", "simplex")
    assert cfg.mutation[0] in (
        "polynomial",
        "linked_polynomial",
        "non_uniform",
        "gaussian",
        "uniform_reset",
        "cauchy",
        "uniform",
    )


def test_rvea_config_space_builds_and_constructs_config():
    rng = np.random.default_rng(7)
    space = build_rvea_config_space()
    assignment = space.sample(rng)
    # The population is a run setting, which the caller adds with the number of objectives.
    assignment.update(n_obj=3, pop_size=120)
    cfg = config_from_assignment("rvea", assignment)
    # The largest complete lattice with at most that many directions.
    assert cfg.pop_size == lattice_size(3, cfg.n_partitions) <= 120 < lattice_size(3, cfg.n_partitions + 1)
    assert cfg.crossover[0] in ("sbx", "blx_alpha", "arithmetic", "pcx", "undx", "simplex")
    assert cfg.mutation[0] in (
        "polynomial",
        "linked_polynomial",
        "non_uniform",
        "gaussian",
        "uniform_reset",
        "cauchy",
        "uniform",
    )


def test_moead_config_runs_the_largest_population_with_weights_for_its_objectives():
    from vamos import optimize
    from vamos.foundation.problem.dtlz import DTLZ2Problem

    assignment = build_moead_config_space().sample(np.random.default_rng(7))
    assignment.update(pop_size=60, neighbor_size=40)

    assert config_from_assignment("moead", assignment).pop_size == 60
    assert config_from_assignment("moead", {**assignment, "n_obj": 2}).pop_size == 60
    # VAMOS 1.6.0: 60 has weight vectors with three objectives, the Riesz s-energy set (55 before).
    cfg = config_from_assignment("moead", {**assignment, "n_obj": 3})
    assert (cfg.pop_size, cfg.neighbor_size) == (60, 40)
    permutation = build_moead_permutation_config_space().sample(np.random.default_rng(7))
    assert config_from_assignment("moead_permutation", {**permutation, "pop_size": 60, "n_obj": 3}).pop_size == 60
    # Above 5000, the largest population with weights: 5000, the end of the Riesz range.
    assert config_from_assignment("moead", {**assignment, "pop_size": 5001, "n_obj": 3}).pop_size == 5000

    problem = DTLZ2Problem(n_var=12, n_obj=3)
    result = optimize(problem, algorithm="moead", algorithm_config=cfg, max_evaluations=120, seed=1, engine="numpy")
    assert result.data["evaluations"] == 120


def test_agemoea_external_archive_config():
    rng = np.random.default_rng(8)
    space = build_agemoea_config_space()
    assignment = space.sample(rng)
    assignment.update(
        {
            "use_external_archive": True,
            "archive_unbounded": False,
            "archive_prune_policy": "crowding",
        }
    )
    cfg = config_from_assignment("agemoea", assignment)
    assert cfg.external_archive is not None
    assert cfg.external_archive.capacity == cfg.pop_size
    assert cfg.result_mode == "non_dominated"


def test_rvea_external_archive_config():
    rng = np.random.default_rng(9)
    space = build_rvea_config_space()
    assignment = space.sample(rng)
    assignment.update(
        {
            "n_obj": 3,
            "external_archive": "bounded",
            "archive_prune_policy": "crowding",
        }
    )
    cfg = config_from_assignment("rvea", assignment)
    assert cfg.external_archive is not None
    assert cfg.external_archive.capacity == cfg.pop_size
    assert cfg.result_mode == "non_dominated"


def test_external_archive_config_uses_hv_policy_names():
    assignment = {
        "pop_size": 32,
        "offspring_size": 32,
        "selection": "tournament",
        "selection_size": 2,
        "crossover": "sbx",
        "crossover_prob": 0.9,
        "crossover_eta": 15.0,
        "mutation": "pm",
        "mutation_prob": "1/n",
        "mutation_eta": 20.0,
        "use_external_archive": True,
        "archive_unbounded": False,
        "archive_prune_policy": "hv",
    }
    cfg = config_from_assignment("nsgaii", assignment)
    assert cfg.external_archive is not None
    assert cfg.external_archive.capacity == cfg.pop_size
    assert cfg.external_archive.pruning == "hv"


def test_unbounded_external_archive_omits_pruning_from_serialized_config():
    assignment = {
        "pop_size": 32,
        "offspring_size": 32,
        "selection": "tournament",
        "selection_size": 2,
        "crossover": "sbx",
        "crossover_prob": 0.9,
        "crossover_eta": 15.0,
        "mutation": "pm",
        "mutation_prob": "1/n",
        "mutation_eta": 20.0,
        "use_external_archive": True,
        "archive_unbounded": True,
        "archive_prune_policy": "mc_hv",
    }
    cfg = config_from_assignment("nsgaii", assignment)
    assert cfg.external_archive is not None
    assert cfg.external_archive.capacity is None
    serialized = cfg.to_dict()
    assert serialized["external_archive"]["capacity"] is None
    assert "pruning" not in serialized["external_archive"]


def test_external_archive_config_uses_knn_policy_name():
    assignment = {
        "pop_size": 32,
        "offspring_size": 32,
        "selection": "tournament",
        "selection_size": 2,
        "crossover": "sbx",
        "crossover_prob": 0.9,
        "crossover_eta": 15.0,
        "mutation": "pm",
        "mutation_prob": "1/n",
        "mutation_eta": 20.0,
        "use_external_archive": True,
        "archive_unbounded": False,
        "archive_prune_policy": "knn",
    }
    cfg = config_from_assignment("nsgaii", assignment)
    assert cfg.external_archive is not None
    assert cfg.external_archive.capacity == cfg.pop_size
    assert cfg.external_archive.pruning == "knn"


def test_external_archive_config_uses_maxmin_policy_name():
    assignment = {
        "pop_size": 32,
        "offspring_size": 32,
        "selection": "tournament",
        "selection_size": 2,
        "crossover": "sbx",
        "crossover_prob": 0.9,
        "crossover_eta": 15.0,
        "mutation": "pm",
        "mutation_prob": "1/n",
        "mutation_eta": 20.0,
        "use_external_archive": True,
        "archive_unbounded": False,
        "archive_prune_policy": "maxmin",
    }
    cfg = config_from_assignment("nsgaii", assignment)
    assert cfg.external_archive is not None
    assert cfg.external_archive.capacity == cfg.pop_size
    assert cfg.external_archive.pruning == "maxmin"


def test_external_archive_config_uses_ref_dirs_policy_name():
    assignment = {
        "pop_size": 32,
        "offspring_size": 32,
        "selection": "tournament",
        "selection_size": 2,
        "crossover": "sbx",
        "crossover_prob": 0.9,
        "crossover_eta": 15.0,
        "mutation": "pm",
        "mutation_prob": "1/n",
        "mutation_eta": 20.0,
        "use_external_archive": True,
        "archive_unbounded": False,
        "archive_prune_policy": "ref_dirs",
    }
    cfg = config_from_assignment("nsgaii", assignment)
    assert cfg.external_archive is not None
    assert cfg.external_archive.capacity == cfg.pop_size
    assert cfg.external_archive.pruning == "ref_dirs"


def test_external_archive_config_rejects_unknown_pruning_policy():
    assignment = {
        "pop_size": 32,
        "offspring_size": 32,
        "selection": "tournament",
        "selection_size": 2,
        "crossover": "sbx",
        "crossover_prob": 0.9,
        "crossover_eta": 15.0,
        "mutation": "pm",
        "mutation_prob": "1/n",
        "mutation_eta": 20.0,
        "use_external_archive": True,
        "archive_unbounded": False,
        "archive_prune_policy": "invalid-policy",
    }
    with pytest.raises(ValueError, match="Unsupported pruning 'invalid-policy'"):
        config_from_assignment("nsgaii", assignment)


def test_binary_integer_config_spaces_build_and_construct_config():
    cases = [
        (
            build_nsgaii_binary_config_space,
            "nsgaii_binary",
            {"hux", "uniform", "one_point", "two_point"},
            {"bitflip", "segment_inversion"},
        ),
        (
            build_nsgaii_integer_config_space,
            "nsgaii_integer",
            {"uniform", "arithmetic", "sbx"},
            {"reset", "creep", "polynomial", "gaussian", "boundary"},
        ),
        (
            build_moead_binary_config_space,
            "moead_binary",
            {"hux", "uniform", "one_point", "two_point"},
            {"bitflip", "segment_inversion"},
        ),
        (
            build_moead_integer_config_space,
            "moead_integer",
            {"uniform", "arithmetic", "sbx"},
            {"reset", "creep", "polynomial", "gaussian", "boundary"},
        ),
        (
            build_nsgaiii_binary_config_space,
            "nsgaiii_binary",
            {"hux", "uniform", "one_point", "two_point"},
            {"bitflip", "segment_inversion"},
        ),
        (
            build_nsgaiii_integer_config_space,
            "nsgaiii_integer",
            {"uniform", "arithmetic", "sbx"},
            {"reset", "creep", "polynomial", "gaussian", "boundary"},
        ),
        (
            build_smsemoa_binary_config_space,
            "smsemoa_binary",
            {"hux", "uniform", "one_point", "two_point"},
            {"bitflip", "segment_inversion"},
        ),
        (
            build_smsemoa_integer_config_space,
            "smsemoa_integer",
            {"uniform", "arithmetic", "sbx"},
            {"reset", "creep", "polynomial", "gaussian", "boundary"},
        ),
        (
            build_ibea_binary_config_space,
            "ibea_binary",
            {"hux", "uniform", "one_point", "two_point"},
            {"bitflip", "segment_inversion"},
        ),
        (
            build_ibea_integer_config_space,
            "ibea_integer",
            {"uniform", "arithmetic", "sbx"},
            {"reset", "creep", "polynomial", "gaussian", "boundary"},
        ),
    ]

    for idx, (builder, algo, cross_set, mut_set) in enumerate(cases):
        rng = np.random.default_rng(100 + idx)
        space = builder()
        assignment = space.sample(rng)
        cfg = config_from_assignment(algo, assignment)
        assert cfg.crossover[0] in cross_set
        assert cfg.mutation[0] in mut_set


def test_new_permutation_binary_integer_builders_construct_configs():
    cases = [
        (
            build_agemoea_permutation_config_space,
            "agemoea_permutation",
            {"ox", "pmx", "edge", "cycle", "position", "aex"},
            {"swap", "insert", "scramble", "inversion", "displacement", "two_opt"},
            False,
        ),
        (
            build_agemoea_binary_config_space,
            "agemoea_binary",
            {"hux", "uniform", "one_point", "two_point"},
            {"bitflip", "segment_inversion"},
            False,
        ),
        (
            build_agemoea_integer_config_space,
            "agemoea_integer",
            {"uniform", "arithmetic", "sbx"},
            {"reset", "creep", "polynomial", "gaussian", "boundary"},
            False,
        ),
        (
            build_rvea_permutation_config_space,
            "rvea_permutation",
            {"ox", "pmx", "edge", "cycle", "position", "aex"},
            {"swap", "insert", "scramble", "inversion", "displacement", "two_opt"},
            True,
        ),
        (
            build_rvea_binary_config_space,
            "rvea_binary",
            {"hux", "uniform", "one_point", "two_point"},
            {"bitflip", "segment_inversion"},
            True,
        ),
        (
            build_rvea_integer_config_space,
            "rvea_integer",
            {"uniform", "arithmetic", "sbx"},
            {"reset", "creep", "polynomial", "gaussian", "boundary"},
            True,
        ),
        (
            build_spea2_permutation_config_space,
            "spea2_permutation",
            {"ox", "pmx", "edge", "cycle", "position", "aex"},
            {"swap", "insert", "scramble", "inversion", "displacement", "two_opt"},
            False,
        ),
        (
            build_spea2_binary_config_space,
            "spea2_binary",
            {"hux", "uniform", "one_point", "two_point"},
            {"bitflip", "segment_inversion"},
            False,
        ),
        (
            build_spea2_integer_config_space,
            "spea2_integer",
            {"uniform", "arithmetic", "sbx"},
            {"reset", "creep", "polynomial", "gaussian", "boundary"},
            False,
        ),
        (
            build_ibea_permutation_config_space,
            "ibea_permutation",
            {"ox", "pmx", "edge", "cycle", "position", "aex"},
            {"swap", "insert", "scramble", "inversion", "displacement", "two_opt"},
            False,
        ),
        (
            build_smsemoa_permutation_config_space,
            "smsemoa_permutation",
            {"ox", "pmx", "edge", "cycle", "position", "aex"},
            {"swap", "insert", "scramble", "inversion", "displacement", "two_opt"},
            False,
        ),
        (
            build_nsgaiii_permutation_config_space,
            "nsgaiii_permutation",
            {"ox", "pmx", "edge", "cycle", "position", "aex"},
            {"swap", "insert", "scramble", "inversion", "displacement", "two_opt"},
            False,
        ),
    ]
    for idx, (builder, algo, cross_set, mut_set, needs_n_obj) in enumerate(cases):
        rng = np.random.default_rng(200 + idx)
        space = builder()
        assignment = space.sample(rng)
        if needs_n_obj:
            assignment["n_obj"] = 3
        cfg = config_from_assignment(algo, assignment)
        assert cfg.crossover[0] in cross_set
        assert cfg.mutation[0] in mut_set


def test_smpso_mixed_builder_and_assignment():
    rng = np.random.default_rng(300)
    space = build_smpso_mixed_config_space()
    assignment = space.sample(rng)
    cfg = config_from_assignment("smpso_mixed", assignment)
    assert cfg.mutation[0] == "mixed"
    assert cfg.mutation[1]["int_mutation"] == assignment["int_mutation"]


def test_the_smpso_mixed_space_has_no_permutation_parameters():
    # SMPSO refuses a mixed problem with a permutation segment, so they could not change any run.
    names = build_smpso_mixed_config_space().to_param_space().params

    assert [name for name in names if name.startswith("perm_")] == []
    assert {"real_mutation", "int_mutation", "cat_mutation"} <= set(names)


def test_an_smpso_assignment_with_permutation_parameters_still_builds_its_configuration():
    # Saved from the smpso_mixed space of VAMOS 1.6.0 or earlier.
    assignment = build_smpso_mixed_config_space().sample(np.random.default_rng(300))
    saved = {**assignment, "mutation": "mixed", "perm_mutation": "insert", "perm_mutation_prob": 0.2}

    assert config_from_assignment("smpso_mixed", saved).mutation[1]["perm_mutation"] == "insert"


def test_new_integer_parameter_mapping_in_assignment():
    ag_space = build_agemoea_integer_config_space()
    ag_assignment = ag_space.sample(np.random.default_rng(400))
    ag_assignment["mutation"] = "gaussian"
    ag_assignment["gaussian_sigma"] = 2.5
    ag_cfg = config_from_assignment("agemoea_integer", ag_assignment)
    assert ag_cfg.mutation[0] == "gaussian"
    assert float(ag_cfg.mutation[1]["sigma"]) == 2.5

    sp_space = build_spea2_integer_config_space()
    sp_assignment = sp_space.sample(np.random.default_rng(401))
    sp_assignment["mutation"] = "creep"
    sp_assignment["creep_step"] = 3
    sp_cfg = config_from_assignment("spea2_integer", sp_assignment)
    assert sp_cfg.mutation[0] == "creep"
    assert int(sp_cfg.mutation[1]["step"]) == 3


def test_conditioned_parameters_declared_before_their_parents_are_sampled():
    # "eta" precedes its parent "op" and also depends on "kind", a conditional-block parameter.
    space = AlgorithmConfigSpace(
        "ordering",
        params=[Real("eta", 1.0, 2.0), Categorical("op", ["a", "b"])],
        conditionals=[ConditionalBlock("op", "a", [Categorical("kind", ["x", "y"])])],
        conditions=[Condition("eta", "cfg['op'] == 'a'"), Condition("eta", "cfg['kind'] == 'x'")],
    )
    param_space = space.to_param_space()
    samples = [space.sample(np.random.default_rng(seed)) for seed in range(40)]
    assert any("eta" in sample for sample in samples)
    for sample in samples:
        assert set(sample) == {name for name in param_space.params if param_space.is_active(name, sample)}
        param_space.validate(sample)


@pytest.mark.parametrize("parent", [Boolean("use_x"), Categorical("use_x", [True, False])], ids=["boolean", "categorical"])
def test_model_sampler_and_active_filter_drop_grandchildren(parent):
    # use_x -> x_kind -> x_eta, with conditions on the direct parent only, as the tuning guide documents.
    space = ParamSpace(
        params={"use_x": parent, "x_kind": Categorical("x_kind", ["a", "b"]), "x_eta": Real("x_eta", 1.0, 10.0), "q": Real("q", 0.0, 1.0)},
        conditions=[Condition("x_kind", "cfg['use_x'] == True"), Condition("x_eta", "cfg['x_kind'] == 'b'")],
    )
    good = [{"use_x": True, "x_kind": "b", "x_eta": 2.0 + i, "q": 0.1 * i} for i in range(5)]
    good += [{"use_x": False, "q": 0.5 + 0.05 * i} for i in range(5)]
    sampler = ModelBasedSampler(space)
    sampler.update(good)
    rng = np.random.default_rng(0)

    draws = [sampler.sample(rng) for _ in range(4000)]

    leaks = [draw for draw in draws if "x_eta" in draw and draw.get("use_x") is not True]
    assert not leaks, f"{len(leaks)} of 4000 draws keep x_eta under use_x=False, e.g. {leaks[0]}"
    assert all(draw == _active_assignment(space, draw) for draw in draws)

    raw = {"use_x": False, "x_kind": "b", "x_eta": 3.0, "q": 0.5, "population_size": 40}
    assert filter_active_config(raw, space) == {"use_x": False, "q": 0.5, "population_size": 40}


def test_real_spaces_offer_only_runnable_crossovers():
    from vamos.engine.tuning.racing.bridge import (
        build_ibea_config_space,
        build_nsgaiii_config_space,
        build_smsemoa_config_space,
        build_spea2_config_space,
    )

    three_parent = {"pcx", "undc", "simplex", "de"}
    for builder in (build_nsgaiii_config_space, build_smsemoa_config_space, build_spea2_config_space):
        param_space = builder().to_param_space()
        crossovers = set(param_space.params["crossover"].choices)
        assert crossovers.isdisjoint(three_parent), (builder.__name__, sorted(crossovers & three_parent))
        assert not {"pcx_sigma_eta", "undx_zeta", "simplex_epsilon"} & set(param_space.params), builder.__name__
    moead_crossovers = set(build_moead_config_space().to_param_space().params["crossover"].choices)
    assert moead_crossovers.isdisjoint({"pcx", "undc", "simplex"})
    # Algorithms that group parents through VariationPipeline keep the multi-parent crossovers.
    for builder in (build_ibea_config_space, build_agemoea_config_space, build_rvea_config_space):
        assert {"pcx", "undc", "simplex"} <= set(builder().to_param_space().params["crossover"].choices)


BUILT_IN_SPACES = [getattr(bridge_spaces, name) for name in bridge_spaces.__all__]
_DISCRETE_SUFFIXES = ("_permutation_config_space", "_binary_config_space", "_integer_config_space", "_mixed_config_space")
REAL_CODED_SPACES = [builder for builder in BUILT_IN_SPACES if not builder.__name__.endswith(_DISCRETE_SUFFIXES)]


def _another_value(spec, value):
    if isinstance(spec, Boolean):
        return not value
    if isinstance(spec, Categorical):
        return next(choice for choice in spec.choices if choice != value)
    return spec.high if value != spec.high else spec.low


def _with_another_value(param_space, assignment, name, rng):
    """``assignment`` with ``name`` changed; the parameters that the change activates are drawn from their ranges."""
    changed = {**assignment, name: _another_value(param_space.params[name], assignment[name])}
    while missing := [p for p in param_space.params if p not in changed and param_space.is_active(p, changed)]:
        changed.update({p: param_space.params[p].sample(rng) for p in missing})
    return _active_assignment(param_space, changed)


@pytest.mark.parametrize("builder", BUILT_IN_SPACES, ids=lambda builder: builder.__name__)
def test_every_tuned_parameter_changes_the_built_config(builder):
    space = builder()
    param_space = space.to_param_space()
    rng = np.random.default_rng(3)

    def built(assignment):
        return config_from_assignment(space.algorithm_name, {**assignment, "n_obj": 3}).to_dict()

    changed, unchanged = set(), set()
    for _ in range(15):
        assignment = space.sample(rng)
        config = built(assignment)
        for name, spec in param_space.params.items():
            if name not in assignment or (isinstance(spec, Categorical) and len(spec.choices) < 2):
                continue
            other = built(_with_another_value(param_space, assignment, name, rng))
            (changed if other != config else unchanged).add(name)

    assert unchanged <= changed, (
        f"{space.algorithm_name} tunes parameters that never reach its configuration: {sorted(unchanged - changed)}"
    )


@pytest.mark.parametrize("builder", REAL_CODED_SPACES, ids=lambda builder: builder.__name__)
def test_real_spaces_do_not_offer_round_repair(builder):
    # Rounding continuous variables sends the whole population to the vertices of the box.
    params = builder().to_param_space().params
    offered = {name: params[name].choices for name in ("repair", "blx_repair") if name in params}
    assert not any("round" in choices for choices in offered.values()), offered


@pytest.mark.parametrize(
    "builder",
    [
        bridge_spaces.build_spea2_config_space,
        bridge_spaces.build_spea2_mixed_config_space,
        bridge_spaces.build_spea2_permutation_config_space,
        bridge_spaces.build_spea2_binary_config_space,
        bridge_spaces.build_spea2_integer_config_space,
    ],
)
def test_spea2_spaces_do_not_tune_the_mating_selection_spea2_ignores(builder):
    space = builder()
    assert "selection_pressure" not in space.to_param_space().params
    # An assignment saved from an earlier space builds SPEA2's own selection, which runs the same.
    assignment = {**space.sample(np.random.default_rng(5)), "selection_pressure": 9}
    assert config_from_assignment(space.algorithm_name, assignment).selection == SPEA2Config.default().selection


def test_rvea_partition_range_scales_with_objectives():
    space = build_rvea_config_space()
    rng = np.random.default_rng(13)
    draws = [space.sample(rng) for _ in range(20)]
    # The run's population, which the spaces no longer sample, over the range they sampled.
    populations = (20, 50, 100, 200)
    for n_obj in (2, 3, 5, 10):
        sizes = [
            config_from_assignment("rvea", {**draw, "n_obj": n_obj, "pop_size": size}).pop_size for draw in draws for size in populations
        ]
        assert n_obj <= min(sizes) and max(sizes) <= 200, (n_obj, min(sizes), max(sizes))
    # With two objectives the population is the run's.
    assert {config_from_assignment("rvea", {**draws[0], "n_obj": 2, "pop_size": size}).pop_size for size in populations} == set(populations)


def test_rvea_assignment_with_partitions_keeps_its_lattice():
    assignment = {**build_rvea_config_space().sample(np.random.default_rng(2)), "n_obj": 3, "n_partitions": 12}
    cfg = config_from_assignment("rvea", assignment)
    assert (cfg.pop_size, cfg.n_partitions) == (91, 12)
