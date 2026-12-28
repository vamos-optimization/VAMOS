"""The configuration of a command-line run: that of ``optimize`` with what the algorithm block sets."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from vamos.engine.algorithm.catalog import ENABLED_ALGORITHMS, runs_on
from vamos.engine.algorithm.config.defaults import build_algorithm_config
from vamos.engine.algorithm.factory import build_algorithm
from vamos.engine.archive import ExternalArchiveConfig
from vamos.engine.config.variation import encoding_operators
from vamos.exceptions import ConfigurationError
from vamos.foundation.core.experiment_config import ExperimentConfig
from vamos.foundation.problem.registry import make_problem_selection

_PROBLEMS = {"real": "zdt1", "binary": "bin_knapsack", "integer": "int_alloc", "permutation": "tsp6", "mixed": "mixed_design"}


def _config(algorithm: str, problem: str = "zdt1", block: dict[str, Any] | None = None, *, pop_size: int = 40, **options: Any) -> Any:
    instance = make_problem_selection(problem).instantiate()
    run = ExperimentConfig(population_size=pop_size, offspring_population_size=options.pop("offspring_size", None))
    variations = None if block is None else {algorithm: block}
    return build_algorithm(algorithm, "numpy", instance, run, variations=variations, **options)[1]


@pytest.mark.parametrize("problem", sorted({*_PROBLEMS.values(), "sphere", "tsp_kroa100"}))
def test_a_run_without_a_block_has_the_configuration_of_optimize(problem: str) -> None:
    instance = make_problem_selection(problem).instantiate()
    facts = {"n_var": instance.n_var, "n_obj": instance.n_obj, "encoding": instance.encoding}
    algorithms = [name for name in ENABLED_ALGORITHMS if runs_on(name, n_obj=instance.n_obj, encoding=instance.encoding)]
    assert algorithms
    for name in algorithms:
        sized = "pop_size" in type(_config(name, problem)).__dataclass_fields__
        assert _config(name, problem) == build_algorithm_config(name, pop_size=40 if sized else None, **facts), name


@pytest.mark.parametrize("encoding", sorted(_PROBLEMS))
def test_every_table_of_default_operators_is_the_same(encoding: str) -> None:
    from vamos.algorithms import NSGAIIConfig
    from vamos.engine.config.variation import resolve_default_variation_config

    crossover, mutation = encoding_operators(encoding)
    resolved = resolve_default_variation_config(encoding, None)
    assert (resolved["crossover"], resolved["mutation"]) == (crossover, mutation)
    built = NSGAIIConfig.default(n_var=10, encoding=encoding)
    assert built.crossover == crossover
    # The names "pm" and "polynomial" are one operator; the configuration writes the probability as a number.
    assert {**built.mutation[1], "prob": None} == {**mutation[1], "prob": None}
    assert NSGAIIConfig.default_operators(encoding) == dict(zip(("crossover", "mutation"), encoding_operators(encoding, 0.1), strict=True))


def test_naming_a_default_operator_keeps_the_parameters_left_out() -> None:
    integers = _config("nsgaii", "int_alloc", {"crossover": "sbx", "mutation": {"method": "pm", "eta": 5}})
    assert integers.crossover == ("sbx", {"prob": 0.9, "eta": 20.0})
    assert integers.mutation == ("pm", {"prob": 1.0 / 20, "eta": 5, "min_step": 1})
    swap = _config("spea2", "tsp6", {"mutation": "swap"})
    assert swap.mutation == ("swap", {"prob": 0.1}) and swap.crossover == ("ox", {"prob": 0.9})


def test_another_operator_takes_exactly_its_parameters() -> None:
    binary = _config("nsgaii", "bin_knapsack", {"crossover": "hux", "mutation": ["bitflip", {"prob": 0.2}]})
    assert binary.crossover == ("hux", {}) and binary.mutation == ("bitflip", {"prob": 0.2})


def test_a_field_set_to_none_and_an_automatic_repair_keep_the_default() -> None:
    block = {"crossover": None, "repair": "auto", "constraint_mode": None, "result_mode": None}
    assert _config("ibea", block=block) == _config("ibea")


def test_the_block_sets_the_other_fields() -> None:
    config = _config("moead", block={"neighbor_size": 8, "aggregation": "tchebycheff", "result_mode": "non_dominated"})
    assert (config.neighbor_size, config.aggregation, config.result_mode) == (8, ("tchebycheff", {}), "non_dominated")
    with pytest.raises(ConfigurationError, match=r"neighbor_size must not exceed pop_size \(40\); got 50"):
        _config("moead", block={"neighbor_size": 50})
    with pytest.raises(ConfigurationError, match="Invalid algorithm field.* constraint_mode"):
        _config("nsgaii", block={"constraint_mode": "sometimes"})


def test_a_steady_state_block_needs_no_offspring_size() -> None:
    """VAMOS 1.6.0 wrote the population as the offspring size, which the steady state then contradicted."""
    assert _config("nsgaii", block={"steady_state": True}).offspring_size == 1
    assert _config("nsgaii").offspring_size is None and _config("nsgaii", offspring_size=10).offspring_size == 10


@pytest.mark.parametrize(("algorithm", "sized"), [("nsgaii", True), ("ibea", True), ("nsgaiii", False), ("spea2", False)])
def test_the_selection_pressure_sizes_a_tournament_that_the_block_does_not_set(algorithm: str, sized: bool) -> None:
    default = _config(algorithm)
    config = _config(algorithm, selection_pressure=5)
    assert (config.selection == ("tournament", {"size": 5})) if sized else (config == default)
    if sized:
        assert _config(algorithm, block={"selection": "random"}, selection_pressure=5).selection == ("random", {})


@pytest.mark.parametrize(("algorithm", "archive_size"), [("nsgaii", None), ("spea2", 15), ("smpso", 15), ("ibea", None)])
def test_the_external_archive_reaches_the_algorithms_that_have_one_on_the_command_line(algorithm: str, archive_size: int | None) -> None:
    archive = ExternalArchiveConfig(capacity=15, pruning="hv")
    config = _config(algorithm, external_archive=archive)
    assert config.external_archive == (None if algorithm == "ibea" else archive)
    if archive_size is not None:
        assert config.archive_size == archive_size
        assert _config(algorithm, block={"archive_size": 12}, external_archive=archive).archive_size == 12


def test_the_vectors_of_a_block_take_the_place_of_the_default_ones() -> None:
    # No lattice has 5001 vectors and the Riesz s-energy set stops at 5000, so RVEA has no default vectors for them.
    with pytest.raises(ConfigurationError, match="RVEA needs one individual per reference vector"):
        _config("rvea", "dtlz2", pop_size=5001)
    assert _config("rvea", "dtlz2", {"n_partitions": 7}, pop_size=5001).n_partitions == 7

    lattice = _config("rvea", "dtlz2", {"reference_vectors": {"divisions": 7}}, pop_size=36)
    assert lattice.n_partitions == 7 and lattice.reference_vectors["divisions"] == 7
    energy = _config("rvea", "dtlz2", {"reference_vectors": {"method": "riesz_energy"}}, pop_size=36)
    assert energy.n_partitions == 12 and energy.reference_vectors["method"] == "riesz_energy"
    directions = _config("nsgaiii", "dtlz2", {"reference_directions": {"divisions": 4}}, pop_size=36)
    assert directions.reference_directions["divisions"] == 4 and directions.pop_size == 36


@pytest.mark.parametrize("algorithm", ["moead", "top", "pps"])
def test_the_parameters_of_de_take_either_case(algorithm: str) -> None:
    config = _config(algorithm, block={"crossover": ["de", {"CR": 0.4}]})
    assert config.crossover == ("de", {"cr": 0.4, "f": 0.5})
    with pytest.raises(ValueError, match="crossover takes cr or CR, not both"):
        _config(algorithm, block={"crossover": ["de", {"CR": 0.4, "cr": 0.7}]})


def test_genealogy_is_refused_by_an_algorithm_that_records_none() -> None:
    assert _config("nsgaii", track_genealogy=True).track_genealogy is True
    with pytest.raises(ConfigurationError, match="track_genealogy is not supported by rvea"):
        _config("rvea", track_genealogy=True)


def test_a_default_run_of_the_command_line_is_the_run_of_optimize() -> None:
    import vamos

    for problem in ("bin_knapsack", "int_alloc", "tsp6"):
        instance = make_problem_selection(problem).instantiate()
        algorithm, _ = build_algorithm("nsgaii", "numpy", instance, ExperimentConfig(population_size=20))
        ours: Any = algorithm
        run = ours.run(instance, ("max_evaluations", 100), seed=4)
        result = vamos.optimize(problem, algorithm="nsgaii", pop_size=20, max_evaluations=100, seed=4, engine="numpy")
        assert np.array_equal(run["X"], result.X) and np.array_equal(run["F"], result.F), problem
