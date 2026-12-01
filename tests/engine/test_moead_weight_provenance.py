"""Where MOEA/D's weight vectors come from, as a run artifact and ``vamos tune`` record it."""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import shutil
import threading
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import vamos
from vamos.engine.algorithm.components import weight_vectors
from vamos.engine.algorithm.components.weight_vectors import load_or_generate_weight_vectors
from vamos.engine.algorithm.config import MOEADConfig
from vamos.engine.reference_directions import das_dennis, riesz_energy
from vamos.resources import weight_path


def _resolved(pop_size: int, n_obj: int, config: MOEADConfig | None = None) -> dict[str, Any]:
    result = vamos.optimize(
        "dtlz2",
        algorithm="moead",
        algorithm_config=config,
        pop_size=None if config is not None else pop_size,
        n_obj=n_obj,
        max_evaluations=2 * pop_size,
        seed=1,
        engine="numpy",
    )
    return result.meta["run_artifact_resolved_spec"]


@pytest.mark.parametrize(
    ("pop_size", "n_obj", "expected"),
    [
        (91, 3, {"source": "das_dennis", "divisions": 12, "vectors": 91}),
        (136, 3, {"source": "das_dennis", "divisions": 15, "vectors": 136}),
        # Development after 1.5.3: the Riesz s-energy set of seed 0, where VAMOS 1.5.3 ran the packaged W3D_100.dat.
        (100, 3, None),
        # VAMOS also ships W3D_120.dat, but a complete lattice with that size comes first.
        (120, 3, {"source": "das_dennis", "divisions": 14, "vectors": 120}),
        (165, 4, {"source": "das_dennis", "divisions": 8, "vectors": 165}),
        (156, 8, None),  # W8D_156.dat in VAMOS 1.5.3
        (50, 2, {"source": "uniform", "vectors": 50}),
    ],
)
def test_the_resolved_spec_records_the_population_and_the_weights(pop_size: int, n_obj: int, expected: dict[str, Any] | None) -> None:
    resolved = _resolved(pop_size, n_obj)

    if expected is None:
        digest = weight_vectors.vector_digest(riesz_energy(n_obj, pop_size, seed=0))
        expected = {"source": "riesz_energy", "seed": 0, "vectors": pop_size, "sha256": digest}
    assert resolved["population"]["initial_size"] == pop_size
    assert resolved["algorithm"]["resolution"]["weight_vectors"] == expected


def test_a_population_without_a_lattice_is_planned_with_the_riesz_energy_set() -> None:
    # No lattice has 40 vectors for three objectives: Development after 1.5.3, the Riesz s-energy set of seed 0,
    # which the task names; VAMOS 1.5.3 planned the task without a record, and its run failed.
    spec = vamos.StudySpec(problems=["dtlz2"], algorithms=["moead"], seeds=[0], pop_size=40, max_evaluations=200, engine="numpy")

    plan = vamos.plan_study(spec)

    assert plan.valid
    algorithm = plan.plan.tasks[0].resolved_run_spec["algorithm"]
    assert algorithm["config"]["weight_vectors"] == {"path": None, "divisions": None, "method": "riesz_energy", "seed": 0}
    assert algorithm["resolution"]["weight_vectors"]["source"] == "riesz_energy"
    result = vamos.optimize("dtlz2", algorithm="moead", pop_size=40, n_obj=3, max_evaluations=80, seed=1, engine="numpy")
    np.testing.assert_array_equal(result.data["weights"], riesz_energy(3, 40, seed=0))


def test_a_weight_file_is_recorded_by_its_name(tmp_path: Path) -> None:
    # Weights other than the lattice that a run would generate and save, here in another order.
    weights = das_dennis(3, 4)[::-1]
    np.savetxt(tmp_path / "W3D_15.dat", weights)
    base = MOEADConfig.default(pop_size=15, n_var=12, n_obj=3)
    config = dataclasses.replace(base, weight_vectors={"path": str(tmp_path), "divisions": None})

    resolved = _resolved(15, 3, config)

    assert resolved["algorithm"]["resolution"]["weight_vectors"] == {"source": "file", "file": "W3D_15.dat", "vectors": 15}


@pytest.mark.parametrize(("pop_size", "n_obj", "divisions"), [(91, 3, None), (100, 3, None), (45, 3, 8), (210, 5, None), (30, 2, None)])
def test_the_description_names_the_weights_the_run_uses(pop_size: int, n_obj: int, divisions: int | None) -> None:
    described = weight_vectors.describe_weight_vectors(pop_size, n_obj, divisions=divisions)
    weights = load_or_generate_weight_vectors(pop_size, n_obj, divisions=divisions, mode="jmetalpy")

    assert described["vectors"] == len(weights)
    if described["source"] == "das_dennis":
        np.testing.assert_array_equal(weights, das_dennis(n_obj, int(described["divisions"])))
    elif described["source"] == "riesz_energy":
        np.testing.assert_array_equal(weights, riesz_energy(n_obj, pop_size, seed=0))
        assert described["sha256"] == weight_vectors.vector_digest(weights)
    else:
        assert described == {"source": "uniform", "vectors": pop_size}


def test_a_jmetal_file_is_a_file_and_the_lattice_a_run_saves_is_the_lattice(tmp_path: Path) -> None:
    shutil.copy(weight_path("W3D_91.dat"), tmp_path / "W3D_91.dat")

    assert weight_vectors.describe_weight_vectors(91, 3, path=str(tmp_path)) == {"source": "file", "file": "W3D_91.dat", "vectors": 91}

    np.savetxt(tmp_path / "W3D_91.dat", das_dennis(3, 12))  # as a run saves the lattice it generates

    lattice = {"source": "das_dennis", "divisions": 12, "vectors": 91}
    assert weight_vectors.describe_weight_vectors(91, 3, path=str(tmp_path)) == lattice


def test_a_weight_file_larger_than_the_saved_lattice_is_a_file_and_is_not_read_whole(tmp_path: Path) -> None:
    # The path comes from a stored configuration, which verification rebuilds: a large file must not be loaded.
    np.savetxt(tmp_path / "W3D_91.dat", das_dennis(3, 12))
    with open(tmp_path / "W3D_91.dat", "a", encoding="utf-8") as handle:
        handle.write("# padding\n" * 4000)  # np.loadtxt ignores it, so the values are still the lattice
    loaded: list[object] = []
    original = np.loadtxt
    real_loadtxt = lambda source, *args, **kwargs: (loaded.append(source), original(source, *args, **kwargs))[1]  # noqa: E731

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(weight_vectors.np, "loadtxt", real_loadtxt)
        description = weight_vectors.describe_weight_vectors(91, 3, path=str(tmp_path))

    assert description == {"source": "file", "file": "W3D_91.dat", "vectors": 91}
    assert loaded == []


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="FIFOs are POSIX")
def test_a_weight_fifo_does_not_block_the_description(tmp_path: Path) -> None:
    os.mkfifo(tmp_path / "W3D_91.dat")
    result: list[object] = []
    worker = threading.Thread(target=lambda: result.append(weight_vectors.describe_weight_vectors(91, 3, path=str(tmp_path))), daemon=True)

    worker.start()
    worker.join(timeout=10)

    assert not worker.is_alive(), "describing a FIFO blocked"
    assert result == [{"source": "file", "file": "W3D_91.dat", "vectors": 91}]


def test_a_study_whose_weight_directory_starts_empty_records_the_lattice_for_every_seed(tmp_path: Path) -> None:
    # The first run writes the lattice it generates to W3D_91.dat; later tasks and verification then find that file.
    weights = tmp_path / "weights"
    weights.mkdir()
    spec = vamos.StudySpec(
        problems=["dtlz2"],
        algorithms=["moead"],
        seeds=[0, 1, 2],
        pop_size=91,
        n_obj=3,
        max_evaluations=182,
        engine="numpy",
        algorithm_configs={"moead": {"weight_vectors": {"path": str(weights), "divisions": None}}},
    )
    root = tmp_path / "study"

    with pytest.warns(RuntimeWarning, match="Generated and saved"):
        study = vamos.create_study(spec, output=root).run()

    assert study.status == "completed"
    np.testing.assert_array_equal(np.loadtxt(weights / "W3D_91.dat"), das_dennis(3, 12))
    lattice = {"source": "das_dennis", "divisions": 12, "vectors": 91}
    for task in vamos.load_study(root).plan.tasks:
        assert task.resolved_run_spec["algorithm"]["resolution"]["weight_vectors"] == lattice
    for attempt in study.attempts:
        assert attempt.run_reference is not None
        run = root / "runs" / str(attempt.run_reference["run_id"])
        assert vamos.load_run(run).manifest.resolved_spec["algorithm"]["resolution"]["weight_vectors"] == lattice
        assert vamos.verify_run(run).effective_replayability == "exact"


def test_a_moead_run_with_the_riesz_energy_set_without_options_replays_exactly(tmp_path: Path) -> None:
    result = vamos.optimize("dtlz2", algorithm="moead", pop_size=100, n_obj=3, max_evaluations=200, seed=1, engine="numpy")
    source = vamos.save_result(result, tmp_path / "source")

    assert vamos.verify_run(source.root).effective_replayability == "exact"
    assert vamos.reproduce(source.root, output=tmp_path / "replay").exact is True


def test_tune_records_the_population_moead_ran(tmp_path: Path) -> None:
    from vamos.engine.tuning import Instance, Int, ParamSpace, TrialResult, TuningTask
    from vamos.experiment.cli._tune_post import persist_artifacts

    task = TuningTask(
        name="moead",
        param_space=ParamSpace(params={"pop_size": Int("pop_size", 20, 200)}),
        instances=[Instance(name="dtlz2", n_var=12, kwargs={})],
        seeds=[1],
        budget_per_run=300,
    )
    # 5001 individuals have no weight vectors with three objectives (no lattice, and the Riesz s-energy set stops at
    # 5000): MOEA/D runs 5000. Development after 1.5.3: 150, which ran 136 before, runs as it is.
    history = [TrialResult(0, {"pop_size": 5001}, 0.5), TrialResult(1, {"pop_size": 91}, 0.4), TrialResult(2, {"pop_size": 150}, 0.6)]
    args = argparse.Namespace(
        backend="random",
        problem="dtlz2",
        algorithm="moead",
        n_var=12,
        n_obj=3,
        seed=1,
        aggregate_mode="mean",
        runtime_penalty=0.0,
        failure_score=0.0,
    )

    persist_artifacts(tmp_path, args, task, {"pop_size": 5001}, history, 1.0, 1, available_backends_fn=dict)

    records = json.loads((tmp_path / "tuning_history.json").read_text(encoding="utf-8"))
    assert records[0]["details"]["effective"] == {"pop_size": 5000}
    assert "effective" not in records[1]["details"] and "effective" not in records[2]["details"]
    summary = json.loads((tmp_path / "tuning_summary.json").read_text(encoding="utf-8"))
    assert summary["best_config_effective"] == {"pop_size": 5000}


def test_tune_records_the_population_pps_ran() -> None:
    # PPS (VAMOS 1.5.3) takes MOEA/D's weight vectors, and the tuning bridge runs the population MOEA/D would.
    from vamos.engine.tuning.racing.bridge_assignments import assignment_adjustments
    from vamos.experiment.cli._tune_smoke import smallest_population

    assert assignment_adjustments("pps", {"pop_size": 5001, "n_obj": 3}) == {"pop_size": 5000}
    assert assignment_adjustments("pps", {"pop_size": 150, "n_obj": 3}) == {}
    assert assignment_adjustments("pps", {"pop_size": 150, "n_obj": 2}) == {}
    assert (smallest_population("pps", 3), smallest_population("pps", 2)) == (3, 2)


def test_a_moead_run_without_the_record_is_not_verified_as_exact(tmp_path: Path) -> None:
    from vamos.experiment.artifacts.jsonio import canonical_json_bytes, manifest_self_hash, sha256_bytes, stored_json_bytes

    result = vamos.optimize("dtlz2", algorithm="moead", pop_size=91, n_obj=3, max_evaluations=182, seed=1, engine="numpy")
    source = vamos.save_result(result, tmp_path / "source")
    manifest = json.loads((source.root / "manifest.json").read_text(encoding="utf-8"))
    # A run stored before the weights were recorded.
    del manifest["resolved_spec"]["algorithm"]["resolution"]["weight_vectors"]
    manifest["task_id"] = "sha256:" + sha256_bytes(canonical_json_bytes(manifest["resolved_spec"]))
    manifest["integrity"]["manifest_sha256"] = manifest_self_hash(manifest)
    (source.root / "manifest.json").write_bytes(stored_json_bytes(manifest))

    assert vamos.verify_run(source.root).effective_replayability != "exact"


def test_assignment_adjustments_name_only_what_changes() -> None:
    from vamos.engine.tuning.racing.bridge_assignments import assignment_adjustments

    assert assignment_adjustments("moead", {"pop_size": 5001, "n_obj": 3}) == {"pop_size": 5000}
    assert assignment_adjustments("moead_permutation", {"pop_size": 6000, "n_obj": 3}) == {"pop_size": 5995}
    assert assignment_adjustments("moead", {"pop_size": 150, "n_obj": 3}) == {}
    assert assignment_adjustments("moead", {"pop_size": 150, "n_obj": 2}) == {}
    assert assignment_adjustments("moead", {"pop_size": 150}) == {}
    assert assignment_adjustments("moead", {"pop_size": 2, "n_obj": 3}) == {}
    assert assignment_adjustments("nsgaii", {"pop_size": 150, "n_obj": 3}) == {}
