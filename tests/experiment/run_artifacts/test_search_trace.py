"""The optional ``trace.json`` of a run and the best solution in its result bundle: save, load, verify and replay."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import vamos
from vamos.experiment.artifacts.errors import ArtifactIntegrityError, ManifestValidationError
from vamos.experiment.artifacts.models import LoadLimits
from vamos.experiment.artifacts.trace_file import load_trace, trace_document
from vamos.experiment.optimization_result import SearchTrace
from vamos.foundation.problem.registry import specs
from vamos.foundation.problem.registry.common import ProblemSpec
from vamos.problems import KnownOptimum

COLUMNS = ("evaluations", "objective", "violation")


class _Sphere(vamos.Problem):
    n_constraints = 1
    known_optimum = KnownOptimum(1.0, "analytical")

    def __init__(self) -> None:
        self.n_var, self.n_obj, self.xl, self.xu = 4, 1, -2.0, 2.0

    def objectives(self, X: np.ndarray) -> np.ndarray:
        return np.sum(X**2, axis=1) / self.n_var

    def constraints(self, X: np.ndarray) -> np.ndarray:
        return self.n_var - np.sum(X, axis=1)


def _run(**kwargs: Any) -> vamos.OptimizationResult:
    options: dict[str, Any] = {"algorithm": "gde3", "max_evaluations": 200, "pop_size": 20, "seed": 2, "trace": True, **kwargs}
    return vamos.optimize(_Sphere(), **options)


def _assert_same_trace(actual: SearchTrace | None, expected: SearchTrace | None) -> None:
    assert actual is not None and expected is not None
    assert actual.n_evaluations == expected.n_evaluations
    for name in COLUMNS:
        left, right = getattr(actual, name), getattr(expected, name)
        assert left.dtype == right.dtype
        np.testing.assert_array_equal(left, right)


def test_a_run_has_a_trace_file_only_when_asked(tmp_path: Path) -> None:
    for trace in (False, True):
        root = vamos.save_result(_run(trace=trace), tmp_path / str(trace)).root
        expected = {"manifest.json", "result.npz", "environment.json"} | ({"trace.json"} if trace else set())
        assert {path.name for path in root.iterdir()} == expected


def test_the_record_survives_saving_and_loading(tmp_path: Path) -> None:
    result = _run()
    stored = vamos.save_result(result, tmp_path / "run")
    loaded = vamos.load_result(tmp_path / "run")

    _assert_same_trace(loaded.trace, result.trace)
    assert result.incumbent is not None and loaded.incumbent is not None
    for name in ("X", "F", "G"):
        np.testing.assert_array_equal(loaded.incumbent[name], result.incumbent[name])
    for name in ("value", "violation", "feasible", "evaluations"):
        assert loaded.incumbent[name] == result.incumbent[name]
    assert loaded.optimum_gap == result.optimum_gap
    assert stored.manifest["outcome"]["metrics"]["known_optimum"] == {"value": 1.0, "source": "analytical", "proven": True}
    # Saved again, it is still complete.
    again = vamos.save_result(loaded, tmp_path / "again").result
    _assert_same_trace(again.trace, result.trace)
    assert again.incumbent is not None and again.incumbent["evaluations"] == result.incumbent["evaluations"]


def test_the_manifest_describes_the_trace(tmp_path: Path) -> None:
    descriptor = vamos.save_result(_run(), tmp_path / "run").manifest.artifact("events")

    assert descriptor is not None and descriptor.path == "trace.json" and "load" in descriptor.required_for
    assert vamos.verify_run(tmp_path / "run").artifact_integrity == "valid"


def test_a_run_with_several_objectives_has_no_new_member(tmp_path: Path) -> None:
    result = vamos.optimize("zdt1", algorithm="nsgaii", max_evaluations=40, pop_size=20, seed=1)
    bundle = vamos.save_result(result, tmp_path / "run").manifest.artifact("result_bundle")

    assert bundle is not None and bundle.array_contract is not None
    assert not [name for name in bundle.array_contract if name.startswith("incumbent/")]


def test_a_changed_trace_is_detected(tmp_path: Path) -> None:
    vamos.save_result(_run(), tmp_path / "run")
    path = tmp_path / "run" / "trace.json"
    path.write_bytes(path.read_bytes().replace(b'"n_evaluations": 200', b'"n_evaluations": 201'))

    for access in (vamos.load_run, vamos.load_result, vamos.verify_run):
        with pytest.raises(ArtifactIntegrityError, match="trace.json"):
            access(tmp_path / "run")
    path.unlink()
    with pytest.raises(vamos.exceptions.RunArtifactError, match="trace.json"):
        vamos.load_result(tmp_path / "run")


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"document_type": "other"}, "identify"),
        ({"schema_version": "2.0.0"}, "identify"),
        ({"improvements": {"evaluations": [1]}}, "columns"),
        ({"evaluations": [1, 4]}, "different lengths"),
        ({"evaluations": [1, 4, 4]}, "increasing"),
        ({"evaluations": [0, 4, 9]}, "increasing"),
        ({"evaluations": [1, 4, 99]}, "increasing"),
        ({"evaluations": [1, 4.0, 9]}, "increasing"),
        ({"n_evaluations": True}, "increasing"),
        ({"objective": [5.0, "4", 3.0]}, "finite number"),
        ({"objective": [5.0, 9.0, 9.0]}, "improve"),
        ({"violation": [2.0, 0.0, 1.0]}, "improve"),
        ({"violation": [0.0, 0.0, -1.0]}, "improve"),
    ],
)
def test_a_malformed_trace_is_rejected(change: dict[str, Any], message: str, tmp_path: Path) -> None:
    trace = SearchTrace(np.array([1, 4, 9]), np.array([5.0, 9.0, 3.0]), np.array([1.0, 0.0, 0.0]), 20)
    document = trace_document(trace)
    path = tmp_path / "trace.json"
    path.write_text(json.dumps(document), encoding="utf-8")
    _assert_same_trace(load_trace(path, limits=LoadLimits(), operation="test"), trace)

    for key, value in change.items():
        (document["improvements"] if key in COLUMNS else document)[key] = value
    path.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(ManifestValidationError, match=message):
        load_trace(path, limits=LoadLimits(), operation="test")


@pytest.fixture
def registered(monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
    """A constrained problem with one objective in the registry, which exact replay needs."""
    from vamos.foundation.problem.registry import get_problem_specs

    entry = ProblemSpec("so_sphere", "Sphere", 4, 1, False, lambda n_var, n_obj: _Sphere(), fixed_n_var=True)
    known = {**get_problem_specs(), "so_sphere": entry}
    monkeypatch.setattr(specs, "_PROBLEM_SPECS", known, raising=False)
    yield "so_sphere"


CRITERIA = {"max_evaluations": 5000, "target": 1.05, "stagnation": {"evaluations": 2000, "min_improvement": 1e-6}}


def test_exact_replay_compares_the_incumbent_and_the_trace(registered: str, tmp_path: Path) -> None:
    result = vamos.optimize(registered, algorithm="gde3", termination=("any", CRITERIA), pop_size=20, seed=2, trace=True)
    stored = vamos.save_result(result, tmp_path / "run")

    assert stored.manifest["outcome"]["termination_reason"] == result.meta["stopped_by"] == "target"
    assert vamos.load_result(tmp_path / "run").meta["stopped_by"] == "target"
    assert vamos.verify_run(tmp_path / "run", require_level="exact").effective_replayability == "exact"
    report = vamos.reproduce(tmp_path / "run")
    assert report.exact
    roles = {item.role for item in report.comparisons}
    assert {"incumbent/F", "incumbent/X", "trace/evaluations", "trace/objective", "trace/violation"} <= roles
    _assert_same_trace(vamos.load_result(report.output_root).trace, result.trace)


class _StopAfter:
    """A callback that asks to stop from the given number of evaluations on."""

    def __init__(self, evaluations: int) -> None:
        self.limit, self.evaluations = evaluations, 0

    def on_start(self, ctx: Any = None) -> None: ...

    def on_generation(self, generation: int, F: Any = None, X: Any = None, stats: Any = None) -> None:
        self.evaluations = stats["evals"]

    def on_end(self, final_F: Any = None, final_stats: Any = None) -> None: ...

    def should_stop(self) -> bool:
        return self.evaluations >= self.limit


def test_a_callback_that_stops_before_the_criteria_leaves_no_exact_replay(registered: str, tmp_path: Path) -> None:
    criteria = {"max_evaluations": 200, "target": -1.0}
    result = vamos.optimize(
        registered, algorithm="gde3", termination=("any", criteria), pop_size=20, seed=2, engine="numpy", live_viz=_StopAfter(100)
    )
    stored = vamos.save_result(result, tmp_path / "run")

    assert result.meta["stopped_by"] == result.meta["early_stop"] == "callback"
    assert stored.manifest["outcome"]["termination_reason"] == "callback"
    assert {reason["code"] for reason in stored.manifest["replayability"]["reasons"]} == {"stopped_early"}
    assert vamos.load_result(tmp_path / "run").meta["early_stop"] == "callback"


@pytest.mark.parametrize("criteria", [CRITERIA, {"n_gen": 10, "target": -1.0}], ids=["target", "last-generation"])
def test_a_callback_that_stops_with_a_criterion_leaves_the_replay_exact(registered: str, tmp_path: Path, criteria: dict[str, Any]) -> None:
    options: dict[str, Any] = {"algorithm": "gde3", "termination": ("any", criteria), "pop_size": 20, "seed": 2, "engine": "numpy"}
    alone = vamos.optimize(registered, **options)
    both = vamos.optimize(registered, live_viz=_StopAfter(int(alone.data["evaluations"])), **options)
    np.testing.assert_array_equal(both.F, alone.F)

    stored = vamos.save_result(both, tmp_path / "run")
    assert "stopped_early" not in {reason["code"] for reason in stored.manifest["replayability"]["reasons"]}
    assert vamos.verify_run(tmp_path / "run").effective_replayability == stored.manifest["replayability"]["declared_level"]
    assert vamos.reproduce(tmp_path / "run").exact


def test_replay_of_a_run_without_a_trace_writes_none(registered: str, tmp_path: Path) -> None:
    result = vamos.optimize(registered, algorithm="gde3", max_evaluations=200, pop_size=20, seed=2)
    vamos.save_result(result, tmp_path / "run")

    assert vamos.load_result(vamos.reproduce(tmp_path / "run").output_root).trace is None


def test_a_combined_time_limit_is_not_replayable(tmp_path: Path) -> None:
    result = vamos.optimize("zdt1", algorithm="nsgaii", termination=("any", {"max_evaluations": 60, "max_time": 600}), pop_size=20, seed=1)
    stored = vamos.save_result(result, tmp_path / "run")

    assert stored.manifest["replayability"]["declared_level"] == "best_effort"
    assert "wall_clock_termination" in {reason["code"] for reason in stored.manifest["replayability"]["reasons"]}
    assert stored.manifest["outcome"]["termination_reason"] == "max_evaluations"
    assert vamos.load_result(tmp_path / "run").meta["time_limit_reached"] is False
    assert vamos.verify_run(tmp_path / "run").effective_replayability != "exact"


@pytest.mark.parametrize(
    ("problem", "algorithm"),
    [
        ("sphere", "gde3"),
        ("sphere", "de"),
        ("sphere", "lshade"),
        ("sphere", "cmaes"),
        ("sphere", "pso"),
        ("sphere", "ga"),
        ("sphere", "cro"),
        ("sphere", "crosl"),
        ("tsp_kroa100", "ils"),
        ("tsp_kroa100", "sa"),
        ("tsp_kroa100", "vns"),
        ("tsp_kroa100", "tabu"),
    ],
)
def test_a_run_that_did_not_record_its_incumbent_replays_exactly(
    problem: str, algorithm: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # VAMOS 1.6.0 and earlier did not record it.
    stored = tmp_path / "stored"
    with monkeypatch.context() as patch:
        patch.setattr("vamos.experiment.algorithm_run._incumbent_tracker", lambda request, *, follows_incumbent: None)
        vamos.save_result(vamos.optimize(problem, algorithm=algorithm, max_evaluations=600, seed=2, engine="numpy"), stored)
    assert vamos.load_result(stored).incumbent is None

    report = vamos.reproduce(stored, output=tmp_path / "replay")

    assert report.exact and not {item.role for item in report.comparisons if item.role.startswith("incumbent/")}
