"""The Riesz s-energy set is the vectors of a population that no Das-Dennis lattice has.

MOEA/D and PPS without weight options, and RVEA's default configuration, run the lattice of exactly ``pop_size``
vectors when there is one and otherwise the Riesz s-energy set of seed 0; the packaged jMetal files run only when a
configuration names them with ``path``. NSGA-III, C-TAEA and explicit vectors are unchanged.
"""

from __future__ import annotations

import dataclasses
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import vamos
from vamos.algorithms import MOEADConfig, PPSConfig, RVEAConfig, moead_populations
from vamos.engine.algorithm.catalog import quick_population
from vamos.engine.algorithm.components.weight_vectors import largest_weighted_population, vector_digest
from vamos.engine.reference_directions import RIESZ_ENERGY_MAX_POINTS, das_dennis, riesz_energy
from vamos.exceptions import ConfigurationError
from vamos.experiment.artifacts.errors import ResolvedSpecMismatchError
from vamos.experiment.artifacts.resolved_reconstruction import reconstruct_resolved_run
from vamos.experiment.study.errors import ResumeEnvironmentIncompatibilityError, UnresolvedStudyTaskError
from vamos.resources import weight_path

RIESZ = {"path": None, "divisions": None, "method": "riesz_energy", "seed": 0}
FIELDS = {"moead": "weight_vectors", "pps": "weight_vectors", "rvea": "reference_vectors"}


def _record(n_obj: int, pop_size: int) -> dict[str, Any]:
    return {"source": "riesz_energy", "seed": 0, "vectors": pop_size, "sha256": vector_digest(riesz_energy(n_obj, pop_size, seed=0))}


def _run(algorithm: str, n_obj: int, pop_size: int | None, *, config: Any = None, budget: int | None = None) -> Any:
    size = config.pop_size if config is not None else pop_size
    return vamos.optimize(
        "dtlz2",
        algorithm=algorithm,
        algorithm_config=config,
        pop_size=None if config is not None else pop_size,
        n_obj=n_obj,
        max_evaluations=budget or 2 * int(size or 100),
        seed=1,
        engine="numpy",
    )


def _algorithm_spec(result: Any) -> dict[str, Any]:
    spec: dict[str, Any] = result.meta["run_artifact_resolved_spec"]["algorithm"]
    return spec


@pytest.mark.parametrize("algorithm", sorted(FIELDS))
@pytest.mark.parametrize(("n_obj", "pop_size"), [(3, 100), (4, 100), (8, 156), (3, 150), (5, 100)])
def test_a_population_without_a_lattice_runs_the_riesz_set_of_seed_0(algorithm: str, n_obj: int, pop_size: int) -> None:
    # 100 and 156 are the sizes of jMetal's W3D_100.dat, W4D_100.dat and W8D_156.dat, which ran without options;
    # 150 with three objectives and 100 with five had no vectors.
    result = _run(algorithm, n_obj, pop_size)
    spec = _algorithm_spec(result)

    assert spec["config"][FIELDS[algorithm]] == RIESZ
    assert spec["resolution"][FIELDS[algorithm]] == _record(n_obj, pop_size)
    if algorithm == "moead":
        np.testing.assert_array_equal(result.data["weights"], riesz_energy(n_obj, pop_size, seed=0))


@pytest.mark.parametrize("algorithm", sorted(FIELDS))
@pytest.mark.parametrize(("n_obj", "pop_size", "divisions"), [(3, 91, 12), (8, 120, 3)])
def test_a_lattice_size_keeps_the_lattice(algorithm: str, n_obj: int, pop_size: int, divisions: int) -> None:
    spec = _algorithm_spec(_run(algorithm, n_obj, pop_size))

    if algorithm == "rvea":
        assert "reference_vectors" not in spec["config"] and spec["config"]["n_partitions"] == divisions
    else:
        # PPS's default configuration leaves its weight vectors unset; MOEA/D's names the lattice.
        assert spec["config"]["weight_vectors"] == (None if algorithm == "pps" else {"path": None, "divisions": divisions})
        assert spec["resolution"]["weight_vectors"] == {"source": "das_dennis", "divisions": divisions, "vectors": pop_size}


def test_two_objectives_keep_uniform_weights() -> None:
    spec = _algorithm_spec(_run("moead", 2, 37))

    assert spec["config"]["weight_vectors"] == {"path": None, "divisions": 36}
    assert spec["resolution"]["weight_vectors"] == {"source": "uniform", "vectors": 37}


@pytest.mark.parametrize("algorithm", ["moead", "pps"])
def test_a_packaged_file_runs_only_when_a_path_names_it(algorithm: str) -> None:
    file = weight_path("W3D_100.dat")
    build = MOEADConfig.builder().neighbor_size(20).delta(0.9).replace_limit(2).aggregation("tchebycheff")
    builder: Any = (
        build.crossover("sbx", prob=0.9, eta=20.0) if algorithm == "moead" else PPSConfig.builder().crossover("de", cr=1.0, f=0.5)
    )
    config = builder.pop_size(100).mutation("pm", prob="1/n", eta=20.0).weight_vectors(path=str(file)).build()

    spec = _algorithm_spec(_run(algorithm, 3, None, config=config))

    assert spec["resolution"]["weight_vectors"] == {"source": "file", "file": "W3D_100.dat", "vectors": 100}


def test_a_configuration_without_weight_options_is_bound_when_the_run_starts() -> None:
    config = (
        MOEADConfig.builder()
        .pop_size(100)
        .neighbor_size(20)
        .delta(0.9)
        .replace_limit(2)
        .crossover("sbx", prob=0.9, eta=20.0)
        .mutation("pm", prob="1/n", eta=20.0)
        .aggregation("tchebycheff")
        .build()
    )

    spec = _algorithm_spec(_run("moead", 3, None, config=config))

    assert config.weight_vectors is None
    assert spec["config"]["weight_vectors"] == RIESZ
    assert spec["resolution"]["weight_vectors"] == _record(3, 100)


@pytest.mark.parametrize(("n_obj", "pop_size"), [(3, 100), (8, 156)])
def test_rvea_default_takes_the_riesz_set_where_it_raised(n_obj: int, pop_size: int) -> None:
    config = RVEAConfig.default(pop_size=pop_size, n_obj=n_obj)

    assert config.to_dict()["reference_vectors"] == RIESZ
    assert config.to_dict()["n_partitions"] == 12


def test_rvea_explicit_partitions_stay_strict() -> None:
    config = (
        RVEAConfig.builder()
        .pop_size(100)
        .n_partitions(12)
        .alpha(2.0)
        .adapt_freq(0.1)
        .crossover("sbx", prob=0.9, eta=30.0)
        .mutation("pm", prob="1/n", eta=20.0)
        .build()
    )

    with pytest.raises(ValueError, match="pop_size == #ref_dirs"):
        _run("rvea", 3, None, config=config)


@pytest.mark.parametrize(("n_obj", "expected"), [(2, 100), (3, 91), (4, 100), (6, 100), (8, 100), (10, 100), (120, 120)])
def test_moead_default_population(n_obj: int, expected: int) -> None:
    assert MOEADConfig.default(n_obj=n_obj).pop_size == expected


def test_moead_without_pop_size_runs_100_individuals_with_ten_objectives() -> None:
    # VAMOS 1.5.3 took the lattice of 6 divisions, 5005 vectors, so this budget raised ConfigurationError.
    result = vamos.optimize("dtlz2", algorithm="moead", n_obj=10, max_evaluations=1000, seed=1, engine="numpy")
    spec = result.meta["run_artifact_resolved_spec"]

    assert spec["population"]["initial_size"] == 100
    assert spec["algorithm"]["resolution"]["weight_vectors"] == _record(10, 100)


def test_pps_keeps_the_papers_300_subproblems() -> None:
    for n_obj in (2, 3, 4, 8):
        assert PPSConfig.default(n_obj=n_obj).pop_size == 300
    assert quick_population("pps", 200, 3) == 200


@pytest.mark.parametrize("algorithm", ["moead", "pps"])
@pytest.mark.parametrize("pop_size", [2, RIESZ_ENERGY_MAX_POINTS + 1])
def test_a_population_outside_the_riesz_range_without_a_lattice_fails_clearly(algorithm: str, pop_size: int) -> None:
    with pytest.raises(ConfigurationError, match=f"No weight vectors for pop_size={pop_size} and n_obj=3"):
        _run(algorithm, 3, pop_size, budget=2 * pop_size)


def test_rvea_default_rejects_a_population_above_the_riesz_range_without_a_lattice() -> None:
    with pytest.raises(ConfigurationError, match="at most 5000"):
        RVEAConfig.default(pop_size=RIESZ_ENERGY_MAX_POINTS + 1, n_obj=3)


@pytest.mark.parametrize("algorithm", sorted(FIELDS))
def test_study_planning_rejects_a_population_outside_the_riesz_range(algorithm: str) -> None:
    pop_size = RIESZ_ENERGY_MAX_POINTS + 1
    spec = vamos.StudySpec(
        problems=["dtlz2"], algorithms=[algorithm], seeds=[0], pop_size=pop_size, n_obj=3, max_evaluations=2 * pop_size, engine="numpy"
    )

    with pytest.raises(UnresolvedStudyTaskError, match="REFERENCE_DIRECTION_POPULATION_MISMATCH") as caught:
        vamos.plan_study(spec)
    assert caught.value.field == "$.matrix[0].pop_size"


@pytest.mark.parametrize("algorithm", sorted(FIELDS))
def test_study_tasks_name_the_riesz_set(algorithm: str) -> None:
    spec = vamos.StudySpec(problems=["dtlz2"], algorithms=[algorithm], seeds=[0, 1], pop_size=100, n_obj=3, max_evaluations=200)

    tasks = vamos.plan_study(spec).plan.tasks

    for task in tasks:
        resolved = task.resolved_run_spec["algorithm"]
        assert resolved["config"][FIELDS[algorithm]] == RIESZ
        assert resolved["resolution"][FIELDS[algorithm]] == _record(3, 100)


@pytest.mark.parametrize("algorithm", sorted(FIELDS))
def test_runs_with_the_default_riesz_set_verify_and_replay_exactly(algorithm: str, tmp_path: Path) -> None:
    source = vamos.save_result(_run(algorithm, 3, 100), tmp_path / "source")

    assert vamos.verify_run(source.root).effective_replayability == "exact"
    assert vamos.reproduce(source.root, output=tmp_path / "replay").exact is True


def _spec_of_vamos_1_5_3(tmp_path: Path) -> dict[str, Any]:
    """The resolved spec that VAMOS 1.5.3 stored for MOEA/D with 100 individuals and three objectives."""
    spec = dict(_run("moead", 3, 100).meta["run_artifact_resolved_spec"])
    algorithm = dict(spec["algorithm"])
    algorithm["config"] = {**algorithm["config"], "weight_vectors": {"path": None, "divisions": None}}
    algorithm["resolution"] = {
        **algorithm["resolution"],
        "weight_vectors": {"source": "packaged_file", "file": "W3D_100.dat", "vectors": 100},
    }
    spec["algorithm"] = algorithm
    return spec


def test_a_run_of_vamos_1_5_3_that_took_a_packaged_file_is_refused_clearly(tmp_path: Path) -> None:
    with pytest.raises(ResolvedSpecMismatchError, match="W3D_100.dat") as caught:
        reconstruct_resolved_run(_spec_of_vamos_1_5_3(tmp_path), root=tmp_path)

    assert caught.value.field == "$.resolved_spec.algorithm.resolution.weight_vectors"
    assert caught.value.optimization_executed is False
    assert "Riesz s-energy" in str(caught.value)


def test_a_stored_run_of_vamos_1_5_3_that_took_a_packaged_file_is_neither_verified_nor_replayed(tmp_path: Path) -> None:
    import json

    from vamos.experiment.artifacts.errors import ReplayUnavailableError
    from vamos.experiment.artifacts.jsonio import canonical_json_bytes, manifest_self_hash, sha256_bytes, stored_json_bytes

    source = vamos.save_result(_run("moead", 3, 100), tmp_path / "source")
    manifest = json.loads((source.root / "manifest.json").read_text(encoding="utf-8"))
    manifest["resolved_spec"] = _spec_of_vamos_1_5_3(tmp_path)
    manifest["task_id"] = "sha256:" + sha256_bytes(canonical_json_bytes(manifest["resolved_spec"]))
    manifest["integrity"]["manifest_sha256"] = manifest_self_hash(manifest)
    (source.root / "manifest.json").write_bytes(stored_json_bytes(manifest))

    report = vamos.verify_run(source.root)

    assert report.effective_replayability == "unavailable"
    assert any(reason.field == "$.resolved_spec.algorithm.resolution.weight_vectors" for reason in report.reasons)
    with pytest.raises(ReplayUnavailableError, match="W3D_100.dat") as caught:
        vamos.reproduce(source.root, output=tmp_path / "replay")
    assert caught.value.optimization_executed is False
    assert not (tmp_path / "replay").exists()


def test_a_study_planned_by_vamos_1_5_3_with_a_packaged_file_is_refused_before_any_evaluation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import vamos.engine.algorithm.components.vector_files as vector_files
    import vamos.experiment.artifacts.specs as specs
    import vamos.experiment.study.execution as execution
    import vamos.experiment.study.planning as planning

    # Plan as VAMOS 1.5.3 did: no weight options in the configuration, and the packaged file in the resolution.
    with monkeypatch.context() as patch:
        patch.setattr(vector_files, "bind_default_weights", lambda source, n_obj, pop_size: source)
        patch.setattr(planning, "bind_default_weights", lambda source, n_obj, pop_size: source)
        patch.setattr(
            specs,
            "describe_weight_vectors",
            lambda pop_size, n_obj, **_: {"source": "packaged_file", "file": f"W{n_obj}D_{pop_size}.dat", "vectors": pop_size},
        )
        study_spec = vamos.StudySpec(problems=["dtlz2"], algorithms=["moead"], seeds=[0], pop_size=100, n_obj=3, max_evaluations=200)
        created = vamos.create_study(study_spec, output=tmp_path / "study")
    planned = created.plan.tasks[0].resolved_run_spec["algorithm"]
    assert planned["resolution"]["weight_vectors"]["source"] == "packaged_file"

    def evaluate(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("the task must not run")

    monkeypatch.setattr(execution, "_execute_optimization", evaluate)
    with pytest.raises(ResumeEnvironmentIncompatibilityError, match="RUN_ENVIRONMENT_INCOMPATIBLE") as caught:
        created.run()

    assert isinstance(caught.value.__cause__, ResolvedSpecMismatchError) and "W3D_100.dat" in str(caught.value.__cause__)
    loaded = vamos.load_study(tmp_path / "study")
    assert (loaded.status, loaded.attempts) == ("created", ())


def test_moead_populations_lists_every_population_in_the_riesz_range() -> None:
    assert moead_populations(4, max_pop_size=10) == (4, 5, 6, 7, 8, 9, 10)
    assert moead_populations(10, max_pop_size=6000)[-3:] == (4999, 5000, 5005)
    assert moead_populations(2, max_pop_size=5) == (2, 3, 4, 5)
    for n_obj in (3, 4, 8):
        for pop_size in moead_populations(n_obj, max_pop_size=200)[::37]:
            assert _algorithm_spec(_run("moead", n_obj, pop_size))["config"]["pop_size"] == pop_size


def test_the_tuning_bridge_runs_the_sampled_population() -> None:
    from vamos.engine.tuning.racing.bridge_assignments import assignment_adjustments

    assert largest_weighted_population(150, 3) == 150
    assert largest_weighted_population(RIESZ_ENERGY_MAX_POINTS + 1000, 3) == len(das_dennis(3, 108))
    assert assignment_adjustments("moead", {"pop_size": 150, "n_obj": 3}) == {}


def _rvea_tuned(**assignment: object) -> Any:
    from vamos.engine.tuning import config_from_assignment
    from vamos.engine.tuning.grammar import builtin_parameter_space

    return config_from_assignment("rvea", {**builtin_parameter_space("rvea").default_values(), **assignment})


@pytest.mark.parametrize("name", ["rvea", "rvea_binary", "rvea_mixed"])
def test_the_tuning_bridge_runs_rveas_sampled_population(name: str) -> None:
    from vamos.engine.tuning import config_from_assignment
    from vamos.engine.tuning.grammar import builtin_parameter_space

    # VAMOS 1.5.3 ran the largest lattice up to the sampled population: 136 for 150 with three objectives.
    config = config_from_assignment(name, {**builtin_parameter_space(name).default_values(), "pop_size": 150, "n_obj": 3})

    assert config.pop_size == 150
    assert config.to_dict().get("reference_vectors") == RIESZ


def test_the_tuning_bridge_gives_rvea_the_vectors_of_its_default_configuration() -> None:
    # A lattice size keeps its lattice, other sizes up to 5000 take the Riesz s-energy set of seed 0.
    lattice = _rvea_tuned(pop_size=91, n_obj=3)
    assert (lattice.pop_size, lattice.n_partitions, lattice.to_dict().get("reference_vectors")) == (91, 12, None)
    for n_obj, pop_size in ((3, 100), (5, 100), (8, 156), (3, RIESZ_ENERGY_MAX_POINTS)):
        config = _rvea_tuned(pop_size=pop_size, n_obj=n_obj)
        assert config.pop_size == pop_size
        assert config.to_dict().get("reference_vectors") == RIESZ
        assert config.to_dict().get("reference_vectors") == RVEAConfig.default(pop_size=pop_size, n_obj=n_obj).to_dict().get(
            "reference_vectors"
        )
    # Above 5000, what MOEA/D runs: the larger of 5000 (Riesz) and the largest lattice that fits.
    above = _rvea_tuned(pop_size=RIESZ_ENERGY_MAX_POINTS + 1, n_obj=3)
    assert (above.pop_size, above.to_dict().get("reference_vectors")) == (RIESZ_ENERGY_MAX_POINTS, RIESZ)
    lattice_above = _rvea_tuned(pop_size=RIESZ_ENERGY_MAX_POINTS + 1000, n_obj=3)
    assert (lattice_above.pop_size, lattice_above.n_partitions, lattice_above.to_dict().get("reference_vectors")) == (5995, 108, None)
    # Two objectives: every population is a lattice, as before.
    two = _rvea_tuned(pop_size=150, n_obj=2)
    assert (two.pop_size, two.n_partitions, two.to_dict().get("reference_vectors")) == (150, 149, None)


def test_an_rvea_assignment_with_partitions_keeps_its_lattice() -> None:
    # An assignment saved from a space of VAMOS 1.2.1 names its lattice.
    config = _rvea_tuned(pop_size=150, n_obj=3, n_partitions=12)

    assert (config.pop_size, config.n_partitions, config.to_dict().get("reference_vectors")) == (91, 12, None)


def test_the_tuning_record_names_the_population_rvea_ran() -> None:
    from vamos.engine.tuning.racing.bridge_assignments import assignment_adjustments

    assert assignment_adjustments("rvea", {"pop_size": 150, "n_obj": 3}) == {}
    assert assignment_adjustments("rvea", {"pop_size": RIESZ_ENERGY_MAX_POINTS + 1, "n_obj": 3}) == {"pop_size": RIESZ_ENERGY_MAX_POINTS}
    assert assignment_adjustments("rvea_binary", {"pop_size": RIESZ_ENERGY_MAX_POINTS + 1000, "n_obj": 3}) == {"pop_size": 5995}
    assert assignment_adjustments("rvea", {"pop_size": 150, "n_obj": 3, "n_partitions": 12}) == {"pop_size": 91}
    assert assignment_adjustments("rvea", {"pop_size": 150, "n_obj": 2}) == {}
    assert assignment_adjustments("rvea", {"pop_size": 2, "n_obj": 3}) == {}  # config_from_assignment rejects it


def test_a_tuned_rvea_configuration_runs_the_riesz_set_and_replays_exactly(tmp_path: Path) -> None:
    config = _rvea_tuned(pop_size=100, n_obj=3)

    result = vamos.optimize("dtlz2", algorithm="rvea", algorithm_config=config, n_obj=3, max_evaluations=200, seed=1, engine="numpy")

    assert _algorithm_spec(result)["config"]["reference_vectors"] == RIESZ
    stored = vamos.save_result(result, tmp_path / "run")
    assert vamos.verify_run(stored.root).effective_replayability == "exact"


# ---------------------------------------------------------------------------------------------------------------------
# An explicit vector choice always wins over the default Riesz s-energy set, and one that does not fit fails as before.


def _planned(algorithm: str, overrides: dict[str, Any], pop_size: int = 100) -> Any:
    spec = vamos.StudySpec(
        problems=["dtlz2"],
        algorithms=[algorithm],
        seeds=[0],
        pop_size=pop_size,
        n_obj=3,
        max_evaluations=400,
        engine="numpy",
        on_error="continue",
        algorithm_configs={algorithm: overrides},
    )
    return spec, vamos.plan_study(spec)


@pytest.mark.parametrize(
    "overrides", [{"n_partitions": 12}, {"n_partitions": 12, "reference_vectors": None}, {"pop_size": 100, "n_partitions": 12}]
)
def test_a_study_checks_rveas_explicit_partitions_against_the_population(overrides: dict[str, Any]) -> None:
    # The default configuration of 100 individuals takes the Riesz s-energy set; n_partitions=12 asks for the
    # lattice of 91 vectors, which does not fit, and the task fails as in VAMOS 1.5.3 instead of running Riesz.
    with pytest.raises(UnresolvedStudyTaskError) as caught:
        _planned("rvea", overrides)

    assert caught.value.reason == "REFERENCE_DIRECTION_POPULATION_MISMATCH"
    assert caught.value.execution_occurred is False


def test_a_study_runs_rveas_explicit_partitions_when_they_fit() -> None:
    config = _planned("rvea", {"n_partitions": 12}, pop_size=91)[1].plan.tasks[0].resolved_run_spec["algorithm"]["config"]

    assert config["n_partitions"] == 12 and config.get("reference_vectors") is None
    # Without a vector option, the population without a lattice takes the Riesz s-energy set.
    riesz = _planned("rvea", {"alpha": 2.0})[1].plan.tasks[0].resolved_run_spec["algorithm"]["config"]
    assert riesz["reference_vectors"] == RIESZ


@pytest.mark.parametrize("algorithm", ["moead", "pps"])
@pytest.mark.parametrize("weights", [{"divisions": 12}, {"path": None, "divisions": 12}, {"divisions": 3, "inner_divisions": 2}])
def test_a_study_keeps_explicit_weight_options(algorithm: str, weights: dict[str, Any]) -> None:
    config = _planned(algorithm, {"weight_vectors": weights})[1].plan.tasks[0].resolved_run_spec["algorithm"]["config"]

    assert config["weight_vectors"] == weights


@pytest.mark.parametrize("algorithm", ["moead", "pps"])
def test_explicit_weight_divisions_that_do_not_fit_fail_when_the_run_starts(algorithm: str, tmp_path: Path) -> None:
    # As in VAMOS 1.5.3: the plan keeps the lattice of 91 vectors, and the run of 100 individuals fails.
    spec, _ = _planned(algorithm, {"weight_vectors": {"divisions": 12}})

    vamos.create_study(spec, output=tmp_path / "study").run()

    attempt = vamos.load_study(tmp_path / "study").attempts[0]
    assert attempt.status == "failed"


@pytest.mark.parametrize("algorithm", ["moead", "pps"])
def test_a_weight_seed_without_a_method_is_not_replaced_by_the_default(algorithm: str) -> None:
    # A seed is the seed of a method; without one it is an error, not the default Riesz s-energy set of seed 0.
    weights = {"path": None, "divisions": None, "seed": 3}

    config = _planned(algorithm, {"weight_vectors": weights})[1].plan.tasks[0].resolved_run_spec["algorithm"]["config"]

    assert config["weight_vectors"] == weights
    built = (MOEADConfig if algorithm == "moead" else PPSConfig).default(pop_size=100, n_obj=3)
    with pytest.raises(ConfigurationError, match="needs method"):
        vamos.optimize(
            "dtlz2",
            algorithm=algorithm,
            algorithm_config=dataclasses.replace(built, weight_vectors=weights),
            n_obj=3,
            max_evaluations=200,
            seed=1,
            engine="numpy",
        )


@pytest.mark.parametrize(
    ("algorithm", "block"),
    [("rvea", {"n_partitions": 12}), ("moead", {"weight_vectors": {"divisions": 12}})],
)
def test_the_command_line_keeps_explicit_vectors_that_do_not_fit(
    algorithm: str, block: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json
    import sys

    from vamos.experiment.cli.main import main

    output_root = tmp_path / "results"
    config_file = tmp_path / "spec.json"
    spec = {
        "version": "1",
        "defaults": {
            "algorithm": algorithm,
            "engine": "numpy",
            "population_size": 100,
            "max_evaluations": 200,
            "output_root": str(output_root),
            algorithm: block,
        },
        "problems": {"dtlz2": {"seed": 1, "n_obj": 3}},
    }
    config_file.write_text(json.dumps(spec), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["vamos", "--config", str(config_file)])

    with pytest.raises((SystemExit, ValueError, ConfigurationError)):
        main()

    assert not list(output_root.rglob("manifest.json"))


def test_studio_passes_its_population_to_moead_pps_and_rvea() -> None:
    from vamos.ux.studio.algorithm_catalog import default_algorithm_config, population_is_derived

    assert [population_is_derived(name, 3) for name in ("moead", "pps", "rvea", "nsgaiii")] == [False, False, False, True]
    config = default_algorithm_config("rvea", encoding="real", n_var=12, n_obj=3, pop_size=100)
    assert config.to_dict()["reference_vectors"] == RIESZ


@pytest.mark.parametrize(("algorithm", "field"), [("moead", "weight_vectors"), ("rvea", "reference_vectors")])
def test_the_command_line_takes_the_vectors_of_optimize(algorithm: str, field: str) -> None:
    from vamos.experiment.experiment_config import ExperimentConfig
    from vamos.experiment.run_configuration import run_configuration
    from vamos.foundation.problem.dtlz import DTLZ2Problem

    for pop_size, expected in ((100, RIESZ), (105, None)):
        resolved = run_configuration(algorithm, DTLZ2Problem(n_var=12, n_obj=3), ExperimentConfig(population_size=pop_size))
        vectors = resolved.to_dict().get(field)
        if expected is None:
            assert vectors is None or vectors == {"path": None, "divisions": 13}
        else:
            assert vectors == expected


def test_no_packaged_file_is_read_without_a_path() -> None:
    # W8D_156.dat repeats vectors, and reading it warns: a run without options no longer reads it.
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        result = _run("moead", 8, 156)
    assert _algorithm_spec(result)["resolution"]["weight_vectors"]["source"] == "riesz_energy"
