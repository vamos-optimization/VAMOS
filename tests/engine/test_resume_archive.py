"""A resumed run keeps the external archive of the uninterrupted one: the same solutions, in the same order."""

from __future__ import annotations

import copy
import dataclasses
import pickle
from collections.abc import Mapping
from typing import Any

import numpy as np
import pytest

import vamos
from vamos.algorithms import MOEADConfig, NSGAIIConfig
from vamos.engine.archive import ExternalArchiveConfig
from vamos.foundation.exceptions import ConfigurationError

ALGORITHMS = ("moead", "nsgaii")
POPULATION = 20
BUDGET = 400
# The cuts fall on the end of a generation, early and late in the run.
CUTS = (60, 260)

ARCHIVES = {
    "unbounded": {"capacity": None},
    "unbounded-tolerance": {"capacity": None, "objective_tolerance": 0.05},
    "unbounded-decision": {"capacity": None, "deduplicate_in": "decision"},
    **{
        f"{pruning}-{size}": {"capacity": size, "pruning": pruning}
        for pruning in ("crowding", "hv", "knn", "maxmin", "ref_dirs")
        for size in (8, 30)
    },
    "crowding-truncate": {"capacity": 30, "truncate_size": 15},
    "crowding-tolerance": {"capacity": 30, "objective_tolerance": 0.05},
    "ref_dirs-truncate": {"capacity": 30, "truncate_size": 15, "pruning": "ref_dirs"},
}


def _config(algorithm: str, archive: Mapping[str, Any], n_var: int, n_obj: int) -> Any:
    if algorithm == "moead":
        config: Any = MOEADConfig.default(pop_size=POPULATION, n_var=n_var, n_obj=n_obj)
    else:
        config = NSGAIIConfig.default(pop_size=POPULATION, n_var=n_var)
    return dataclasses.replace(config, external_archive=ExternalArchiveConfig(**archive))


def _run(problem: str, algorithm: str, archive: Mapping[str, Any], evaluations: int, seed: int, checkpoint: Any = None) -> dict[str, Any]:
    selection = vamos.make_problem_selection(problem)
    config = _config(algorithm, archive, selection.n_var, selection.n_obj)
    # Each run gets its own copy of the checkpoint, so that several can resume from the same one.
    checkpoint = copy.deepcopy(checkpoint)
    result = vamos.optimize(
        problem, algorithm=algorithm, algorithm_config=config, engine="numpy", max_evaluations=evaluations, seed=seed, checkpoint=checkpoint
    )
    return dict(result.data)


def _assert_same_archive(expected: Mapping[str, Any], actual: Mapping[str, Any]) -> None:
    for key in ("X", "F", "G"):
        if expected["archive"].get(key) is None:
            assert actual["archive"].get(key) is None
        else:
            np.testing.assert_array_equal(actual["archive"][key], expected["archive"][key], err_msg=f"archive {key}")
    np.testing.assert_array_equal(actual["population"]["F"], expected["population"]["F"])


@pytest.mark.parametrize("problem", ["zdt4", "mw1", "dtlz2"])
@pytest.mark.parametrize("archive", list(ARCHIVES))
@pytest.mark.parametrize("algorithm", ALGORITHMS)
def test_a_resumed_run_keeps_the_archive_of_the_whole_one(algorithm: str, archive: str, problem: str) -> None:
    if problem == "dtlz2" and archive.startswith("hv"):
        pytest.importorskip("moocore")
    for seed in (1, 2):
        whole = _run(problem, algorithm, ARCHIVES[archive], BUDGET, seed)
        for cut in CUTS:
            stage = _run(problem, algorithm, ARCHIVES[archive], cut, seed)
            _assert_same_archive(whole, _run(problem, algorithm, ARCHIVES[archive], BUDGET, seed, stage["checkpoint"]))


@pytest.mark.parametrize("archive", ["crowding-8", "ref_dirs-8", "unbounded"])
@pytest.mark.parametrize("algorithm", ALGORITHMS)
def test_a_checkpoint_without_evaluations_left_returns_its_own_archive(algorithm: str, archive: str) -> None:
    stage = _run("zdt4", algorithm, ARCHIVES[archive], 260, 3)
    _assert_same_archive(stage, _run("zdt4", algorithm, ARCHIVES[archive], 260, 3, stage["checkpoint"]))


@pytest.mark.parametrize("algorithm", ALGORITHMS)
def test_a_pickled_checkpoint_resumes_the_random_pruning(algorithm: str) -> None:
    whole = _run("dtlz2", algorithm, ARCHIVES["ref_dirs-8"], BUDGET, 5)
    stage = _run("dtlz2", algorithm, ARCHIVES["ref_dirs-8"], 260, 5)
    _assert_same_archive(
        whole, _run("dtlz2", algorithm, ARCHIVES["ref_dirs-8"], BUDGET, 5, pickle.loads(pickle.dumps(stage["checkpoint"])))
    )


@pytest.mark.parametrize("algorithm", ALGORITHMS)
def test_a_checkpoint_of_an_earlier_version_still_resumes(algorithm: str) -> None:
    """VAMOS 1.6.0 and earlier did not save the state of the archive's generator, which then starts again from its seed."""
    stage = _run("dtlz2", algorithm, ARCHIVES["ref_dirs-8"], 260, 5)
    checkpoint = dict(stage["checkpoint"])
    checkpoint["extra"] = {key: value for key, value in checkpoint["extra"].items() if key != "archive_rng_state"}
    assert checkpoint["extra"] != stage["checkpoint"]["extra"]
    resumed = _run("dtlz2", algorithm, ARCHIVES["ref_dirs-8"], BUDGET, 5, checkpoint)
    assert resumed["archive"]["F"].shape == (8, 3)
    _assert_same_archive(resumed, _run("dtlz2", algorithm, ARCHIVES["ref_dirs-8"], BUDGET, 5, checkpoint))


@pytest.mark.parametrize("algorithm", ALGORITHMS)
def test_only_a_random_pruning_adds_its_generator_to_the_checkpoint(algorithm: str) -> None:
    for archive, saved in (("ref_dirs-8", True), ("crowding-8", False), ("unbounded", False)):
        extra = _run("zdt4", algorithm, ARCHIVES[archive], 60, 1)["checkpoint"]["extra"]
        assert ("archive_rng_state" in extra) is saved


@pytest.mark.parametrize("algorithm", ALGORITHMS)
def test_a_checkpoint_without_an_archive_starts_it_from_the_population(algorithm: str) -> None:
    config = _config(algorithm, {"capacity": 8}, 10, 2)
    without = dataclasses.replace(config, external_archive=None)
    shared: dict[str, Any] = {"algorithm": algorithm, "engine": "numpy", "max_evaluations": 260, "seed": 1}
    stage = vamos.optimize("zdt4", algorithm_config=without, **shared)
    resumed = vamos.optimize("zdt4", algorithm_config=config, checkpoint=stage.data["checkpoint"], **shared)
    archived = {tuple(row) for row in np.asarray(resumed.data["archive"]["F"]).tolist()}
    assert archived
    assert archived <= {tuple(row) for row in np.asarray(stage.data["population"]["F"]).tolist()}


@pytest.mark.parametrize("damage", ["shape", "generator", "constraints"])
@pytest.mark.parametrize("algorithm", ALGORITHMS)
def test_a_damaged_archive_is_a_configuration_error(algorithm: str, damage: str) -> None:
    stage = _run("mw1", algorithm, ARCHIVES["ref_dirs-30"], 260, 1)
    checkpoint = dict(stage["checkpoint"])
    assert np.asarray(checkpoint["archive_F"]).shape[0] > 0
    if damage == "shape":
        checkpoint["archive_F"] = np.asarray(checkpoint["archive_F"])[:, :1]
    elif damage == "generator":
        checkpoint["extra"] = {**checkpoint["extra"], "archive_rng_state": {"bit_generator": "unknown"}}
    else:
        checkpoint["archive_G"] = None
    with pytest.raises(ConfigurationError, match="checkpoint"):
        _run("mw1", algorithm, ARCHIVES["ref_dirs-30"], BUDGET, 1, checkpoint)
