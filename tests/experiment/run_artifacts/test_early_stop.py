"""A run that a callback or ``stopping.hv_convergence`` ends early is recorded as such, and not as an exact replay."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import vamos
from vamos.experiment.artifacts import replay as replay_module
from vamos.experiment.artifacts.errors import ReplayUnavailableError
from vamos.experiment.artifacts.jsonio import manifest_self_hash, stored_json_bytes

BUDGET = 200
POP_SIZE = 20


class _StopAt:
    """A callback that asks to stop once ``evaluations`` have been used, and only the first time it is asked."""

    def __init__(self, evaluations: int) -> None:
        self.limit = evaluations
        self.evaluations = 0
        self.asked = False
        self.calls: list[str] = []

    def on_start(self, ctx: Any = None) -> None:
        self.calls.append("start")

    def on_generation(self, generation: int, F: Any = None, X: Any = None, stats: Any = None) -> None:
        self.calls.append("generation")
        self.evaluations = stats["evals"]
        assert F is not None and X is not None

    def on_end(self, final_F: Any = None, final_stats: Any = None) -> None:
        self.calls.append("end")

    def should_stop(self) -> bool:
        if self.asked or self.evaluations < self.limit:
            return False
        self.asked = True
        return True


def _optimize(algorithm: str = "nsgaii", **kwargs: Any) -> Any:
    budget = {} if "termination" in kwargs else {"max_evaluations": BUDGET}
    return vamos.optimize("zdt1", algorithm=algorithm, pop_size=POP_SIZE, seed=3, engine="numpy", **budget, **kwargs)


def _codes(manifest: Any) -> set[str]:
    return {reason["code"] for reason in manifest["replayability"]["reasons"]}


def _refuses_to_replay(run: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """``reproduce`` refuses the run without evaluating anything."""

    def no_run(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("the replay started an optimization")

    monkeypatch.setattr(replay_module, "_run_config", no_run)
    with pytest.raises(ReplayUnavailableError):
        vamos.reproduce(run)


@pytest.mark.parametrize("algorithm", ["nsgaii", "moead", "smsemoa", "spea2", "paes"])
def test_a_run_that_a_callback_ends_is_not_an_exact_replay(algorithm: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    callback = _StopAt(100)
    result = _optimize(algorithm, live_viz=callback)
    assert result.data["evaluations"] < BUDGET
    assert callback.calls[0] == "start" and callback.calls[-1] == "end"
    assert result.meta["early_stop"] == "callback"

    stored = vamos.save_result(result, tmp_path / "run")
    assert stored.manifest["outcome"]["termination_reason"] == "callback"
    assert stored.manifest["replayability"]["declared_level"] == "manual"
    assert _codes(stored.manifest) == {"stopped_early"}
    # The resolved spec still says what the run was given.
    assert stored.manifest["resolved_spec"]["termination"]["config"]["max_evaluations"] == BUDGET

    report = vamos.verify_run(stored.root)
    assert report.effective_replayability == "manual"
    assert "stopped_early" in {reason.code for reason in report.reasons}
    _refuses_to_replay(stored.root, monkeypatch)


def test_a_loaded_run_keeps_what_stopped_it(tmp_path: Path) -> None:
    vamos.save_result(_optimize(live_viz=_StopAt(100)), tmp_path / "run")
    loaded = vamos.load_result(tmp_path / "run")
    assert loaded.meta["early_stop"] == "callback"
    again = vamos.save_result(loaded, tmp_path / "again")
    assert again.manifest["outcome"]["termination_reason"] == "callback"
    assert _codes(again.manifest) == {"loaded_result_saved_again"}


@pytest.mark.parametrize("limit", [BUDGET, 10 * BUDGET], ids=["at-the-end", "never"])
def test_a_callback_that_does_not_shorten_the_run_leaves_it_exact(limit: int, tmp_path: Path) -> None:
    result = _optimize(live_viz=_StopAt(limit))
    assert result.data["evaluations"] == BUDGET
    np.testing.assert_array_equal(result.F, _optimize().F)

    stored = vamos.save_result(result, tmp_path / "run")
    assert stored.manifest["outcome"]["termination_reason"] == "max_evaluations"
    assert "stopped_early" not in _codes(stored.manifest)
    assert vamos.verify_run(stored.root).effective_replayability == stored.manifest["replayability"]["declared_level"]
    assert "early_stop" not in vamos.load_result(stored.root).meta


HV_TARGET = {"target_value": 60.0, "reference_point": [11.0, 11.0], "max_evaluations": 10 * BUDGET}


@pytest.mark.parametrize("algorithm", ["nsgaii", "pesa2", "ibea", "rvea"])
@pytest.mark.parametrize("termination", [("n_gen", 10), ("hv", HV_TARGET)], ids=["n_gen", "hv"])
def test_a_callback_that_stops_where_the_termination_does_leaves_the_run_exact(termination: Any, algorithm: str, tmp_path: Path) -> None:
    whole = _optimize(algorithm, termination=termination)
    callback = _StopAt(whole.data["evaluations"])
    result = _optimize(algorithm, termination=termination, live_viz=callback)
    assert callback.asked
    np.testing.assert_array_equal(result.F, whole.F)

    stored = vamos.save_result(result, tmp_path / "run")
    assert stored.manifest["outcome"]["termination_reason"] == termination[0]
    assert "stopped_early" not in _codes(stored.manifest)
    assert "early_stop" not in vamos.load_result(stored.root).meta
    assert "stopped_early" not in {reason.code for reason in vamos.verify_run(stored.root).reasons}
    assert vamos.reproduce(stored.root).exact


@pytest.mark.parametrize(
    ("termination", "codes", "level"),
    [
        (("n_gen", 10), {"stopped_early"}, "manual"),
        (("hv", {**HV_TARGET, "target_value": 1000.0}), {"stopped_early"}, "manual"),
        # No run with a time limit can be replayed, stopped or not.
        (("max_time", 1000), {"stopped_early", "wall_clock_termination"}, "unavailable"),
        (("max_time", {"seconds": 1000, "max_evaluations": BUDGET}), {"stopped_early", "wall_clock_termination"}, "unavailable"),
    ],
    ids=["n_gen", "hv", "max_time", "max_time-cap"],
)
def test_a_callback_is_the_reason_with_every_termination(termination: Any, codes: set[str], level: str, tmp_path: Path) -> None:
    stored = vamos.save_result(_optimize(termination=termination, live_viz=_StopAt(60)), tmp_path / "run")
    assert stored.manifest["outcome"]["termination_reason"] == "callback"
    assert stored.manifest["replayability"]["declared_level"] == "manual"
    assert _codes(stored.manifest) == codes
    assert vamos.verify_run(stored.root).effective_replayability == level


def _cli_run(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, *, stops: bool) -> Path:
    from vamos.experiment.cli.main import main

    # An improvement below 10 is no improvement: it stops at the fourth sample. Nothing is below 0.
    block = {"enabled": True, "every_k": 20, "window": 2, "patience": 1, "min_points": 4, "ref_point": "auto"}
    config = tmp_path / "config.json"
    config.write_text(
        json.dumps({"version": "1", "stopping": {"hv_convergence": {**block, "epsilon": 10.0 if stops else 0.0, "epsilon_mode": "abs"}}}),
        encoding="utf-8",
    )
    argv = ["--config", str(config), "--problem", "zdt1", "--algorithm", "nsgaii", "--engine", "numpy", "--seed", "3"]
    argv += ["--population-size", str(POP_SIZE), "--max-evaluations", str(BUDGET), "--output-root", str(tmp_path / "out")]
    monkeypatch.setattr(sys, "argv", ["vamos", *argv])
    main()
    (manifest,) = (tmp_path / "out").rglob("manifest.json")
    return manifest.parent


def test_a_live_view_that_stops_a_command_line_run_is_the_reason(tmp_path: Path) -> None:
    from vamos.experiment.cli.orchestration import run_from_args
    from vamos.experiment.cli.parser import parse_args
    from vamos.foundation.core.experiment_config import ExperimentConfig

    config = ExperimentConfig(
        population_size=POP_SIZE, offspring_population_size=POP_SIZE, max_evaluations=BUDGET, output_root=str(tmp_path)
    )
    argv = ["--problem=zdt1", "--algorithm=nsgaii", "--engine=numpy", f"--population-size={POP_SIZE}", f"--output-root={tmp_path}"]
    run_from_args(parse_args(config, argv), config, live_viz_factory=lambda *args, **kwargs: _StopAt(100))

    (path,) = tmp_path.rglob("manifest.json")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    assert manifest["outcome"]["evaluations"] == 100
    assert manifest["outcome"]["termination_reason"] == manifest["outcome"]["metrics"]["termination"] == "callback"
    assert _codes(manifest) == {"stopped_early"}


def test_a_run_that_hv_convergence_stops_is_not_an_exact_replay(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    run = _cli_run(monkeypatch, tmp_path, stops=True)
    manifest = vamos.load_run(run).manifest
    assert manifest["outcome"]["evaluations"] < BUDGET
    assert manifest["outcome"]["termination_reason"] == "hv_convergence"
    assert manifest["replayability"]["declared_level"] == "manual"
    assert _codes(manifest) == {"stopped_early"}
    assert vamos.verify_run(run).effective_replayability == "manual"
    _refuses_to_replay(run, monkeypatch)


def test_a_stopping_block_that_does_not_stop_leaves_the_run_exact(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    run = _cli_run(monkeypatch, tmp_path, stops=False)
    manifest = vamos.load_run(run).manifest
    assert manifest["outcome"]["evaluations"] == BUDGET
    assert manifest["outcome"]["termination_reason"] == "max_evaluations"
    assert "stopped_early" not in _codes(manifest)


def test_verification_finds_the_early_stop_of_runs_saved_by_earlier_versions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    run = _cli_run(monkeypatch, tmp_path, stops=True)
    # VAMOS 1.6.0 wrote the stop in the metrics alone and declared the run exact.
    path = run / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    assert manifest["outcome"]["metrics"]["termination"] == "hv_convergence"
    manifest["outcome"]["termination_reason"] = "max_evaluations"
    manifest["replayability"].update({"declared_level": "exact", "reasons": []})
    manifest["integrity"]["manifest_sha256"] = manifest_self_hash(manifest)
    path.write_bytes(stored_json_bytes(manifest))

    report = vamos.verify_run(run)
    assert report.effective_replayability == "manual"
    assert "stopped_early" in {reason.code for reason in report.reasons}
    assert vamos.load_result(run).meta["early_stop"] == "hv_convergence"
    _refuses_to_replay(run, monkeypatch)


class _ShortSignatures:
    """A callback that takes only the arguments that the algorithms pass."""

    def __init__(self, stop: bool) -> None:
        self.stop = stop
        self.final_F: Any = None

    def on_start(self, ctx: Any) -> None:
        self.ctx = ctx

    def on_generation(self, generation: int, F: Any, X: Any, stats: Any) -> None:
        self.generation = generation

    def on_end(self, final_F: Any) -> None:
        self.final_F = final_F

    def should_stop(self) -> bool:
        return self.stop


@pytest.mark.parametrize("stop", [False, True])
@pytest.mark.parametrize("termination", [("max_evaluations", BUDGET), ("max_time", {"seconds": 600, "max_evaluations": BUDGET})])
def test_a_callback_receives_the_calls_as_the_algorithm_makes_them(termination: Any, stop: bool) -> None:
    callback = _ShortSignatures(stop)

    result = _optimize(live_viz=callback, termination=termination)

    assert callback.final_F is not None
    assert result.meta.get("early_stop") == ("callback" if stop else None)
