"""Ctrl+C in an NSGA-II run: the caller stops, and the shortened run never passes for a finished one."""

from __future__ import annotations

import json
import signal
import sys
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest

import vamos
from vamos.foundation.eval.backends import SerialEvalBackend

_BUDGET = 200
_POP = 20


@pytest.fixture(autouse=True)
def _python_handler() -> Iterator[None]:
    previous = signal.signal(signal.SIGINT, signal.default_int_handler)
    yield
    left = signal.signal(signal.SIGINT, previous)
    assert left is signal.default_int_handler, "a run left its own handler installed"


@pytest.fixture
def press(monkeypatch: pytest.MonkeyPatch) -> Callable[..., list[int]]:
    """Send Ctrl+C during the given evaluated batch, ``times`` times; return the list that counts the batches."""

    def _press(batch: int, *, times: int = 1) -> list[int]:
        evaluated: list[int] = []
        original = SerialEvalBackend.evaluate

        def evaluate(self: SerialEvalBackend, X: Any, problem: Any) -> Any:
            evaluated.append(len(X))
            if len(evaluated) == batch:
                for _ in range(times):
                    signal.raise_signal(signal.SIGINT)
            return original(self, X, problem)

        monkeypatch.setattr(SerialEvalBackend, "evaluate", evaluate)
        return evaluated

    return _press


def _optimize(**kwargs: Any) -> Any:
    options: dict[str, Any] = {"algorithm": "nsgaii", "max_evaluations": _BUDGET, "pop_size": _POP, "engine": "numpy", "seed": 1}
    return vamos.optimize("zdt1", **{**options, **kwargs})


def _cli(monkeypatch: pytest.MonkeyPatch, *argv: object) -> None:
    from vamos.experiment.cli.main import main

    monkeypatch.setattr(sys, "argv", ["vamos", *map(str, argv)])
    main()


def test_optimize_raises_with_what_it_had_found(tmp_path: Path, press: Callable[..., list[int]]) -> None:
    press(3)

    with pytest.raises(KeyboardInterrupt, match="after 60 evaluations") as stop:
        _optimize()

    # The built-in type: the interpreter ends the process as Ctrl+C does for that type only, not for a subclass.
    assert type(stop.value) is KeyboardInterrupt
    partial = stop.value.result  # type: ignore[attr-defined]
    assert partial.data["interrupted"] is True
    assert partial.data["evaluations"] == 60
    saved = vamos.save_result(partial, tmp_path / "partial")
    outcome = json.loads((saved.root / "manifest.json").read_text(encoding="utf-8"))["outcome"]
    assert (outcome["interrupted"], outcome["termination_reason"], outcome["evaluations"]) == (True, "interrupted", 60)


def test_an_interrupted_run_continues_from_its_checkpoint(monkeypatch: pytest.MonkeyPatch, press: Callable[..., list[int]]) -> None:
    whole = _optimize()
    press(3)
    with pytest.raises(KeyboardInterrupt) as stop:
        _optimize()

    resumed = _optimize(checkpoint=stop.value.result.data["checkpoint"])  # type: ignore[attr-defined]

    assert resumed.data["interrupted"] is False
    assert resumed.F.tobytes() == whole.F.tobytes()


def test_a_second_press_stops_at_once(press: Callable[..., list[int]]) -> None:
    evaluated = press(3, times=2)

    with pytest.raises(KeyboardInterrupt) as stop:
        _optimize()

    assert len(evaluated) == 3
    assert not hasattr(stop.value, "result")


def test_an_evaluation_that_the_interruption_breaks_is_an_interruption(monkeypatch: pytest.MonkeyPatch) -> None:
    # Ctrl+C reaches the worker processes of a parallel evaluation too, and their pool breaks.
    evaluated: list[int] = []
    original = SerialEvalBackend.evaluate

    def evaluate(self: SerialEvalBackend, X: Any, problem: Any) -> Any:
        evaluated.append(len(X))
        if len(evaluated) == 3:
            signal.raise_signal(signal.SIGINT)
            raise RuntimeError("broken pool")
        return original(self, X, problem)

    monkeypatch.setattr(SerialEvalBackend, "evaluate", evaluate)

    with pytest.raises(KeyboardInterrupt, match="after 40 evaluations") as stop:
        _optimize()

    assert isinstance(stop.value.__cause__, RuntimeError)
    assert stop.value.result is None  # type: ignore[attr-defined]


def test_several_seeds_stop_at_the_interrupted_one(press: Callable[..., list[int]]) -> None:
    evaluated = press(3)

    with pytest.raises(KeyboardInterrupt):
        _optimize(seed=[1, 2, 3])

    assert len(evaluated) == 3


@pytest.mark.parametrize("ignore", [False, True])
def test_a_program_that_handles_ctrl_c_itself_keeps_doing_so(press: Callable[..., list[int]], ignore: bool) -> None:
    received: list[int] = []
    handler: Any = signal.SIG_IGN if ignore else lambda signum, frame: received.append(signum)
    signal.signal(signal.SIGINT, handler)
    press(3)
    try:
        result = _optimize()
        assert signal.getsignal(signal.SIGINT) is handler
    finally:
        signal.signal(signal.SIGINT, signal.default_int_handler)

    assert result.data["interrupted"] is False
    assert result.data["evaluations"] == _BUDGET
    assert received == ([] if ignore else [signal.SIGINT])


@pytest.mark.parametrize("algorithm", ["nsgaii", "spea2"])
def test_a_study_is_cancelled(tmp_path: Path, press: Callable[..., list[int]], algorithm: str) -> None:
    spec = vamos.StudySpec(
        problems=["zdt1"], algorithms=[algorithm], seeds=[1, 2, 3], max_evaluations=_BUDGET, pop_size=_POP, engine="numpy"
    )
    study = vamos.create_study(spec, output=tmp_path / "study")
    evaluated = press(3)

    study = study.run()

    assert study.status == "cancelled"
    assert [task.state for task in study.tasks].count("succeeded") == 0
    assert len(evaluated) == 3


@pytest.mark.parametrize("algorithm", ["nsgaii", "spea2"])
def test_a_benchmark_stops_and_reports_nothing(tmp_path: Path, press: Callable[..., list[int]], algorithm: str) -> None:
    from vamos.experiment.benchmark.runner import run_benchmark_suite
    from vamos.experiment.benchmark.suites import BenchmarkExperiment, BenchmarkSuite

    experiments = [BenchmarkExperiment(name, {}, evaluation_budget=_BUDGET, seeds=[1, 2]) for name in ("zdt1", "zdt2")]
    suite = BenchmarkSuite("interrupted", experiments, [algorithm], ["hv"])
    evaluated = press(3)

    with pytest.raises(KeyboardInterrupt, match="study-0000"):
        run_benchmark_suite(suite, None, None, tmp_path, {"population_size": _POP, "engine": "numpy"})

    assert len(evaluated) == 3
    assert not (tmp_path / "summary").exists()


def test_an_ablation_stops(tmp_path: Path, press: Callable[..., list[int]]) -> None:
    from vamos.engine.tuning.ablation import AblationVariant, build_ablation_plan
    from vamos.experiment.ablation import run_ablation_plan

    variants = [AblationVariant("base"), AblationVariant("small", config_overrides={"population_size": 10})]
    plan = build_ablation_plan(problems=["zdt1"], variants=variants, seeds=[1], default_max_evals=_BUDGET, engine="numpy")
    evaluated = press(3)

    with pytest.raises(KeyboardInterrupt, match="study-0000"):
        run_ablation_plan(plan, algorithm="nsgaii", output=tmp_path, base_config={"population_size": _POP})

    assert len(evaluated) == 3


def test_the_command_saves_a_single_run_and_stops(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, press: Callable[..., list[int]]) -> None:
    monkeypatch.chdir(tmp_path)
    press(3)

    with pytest.raises(KeyboardInterrupt, match="60 of 200 evaluations.*is saved in"):
        _cli(
            monkeypatch,
            "--problem",
            "zdt1",
            "--max-evaluations",
            _BUDGET,
            "--population-size",
            _POP,
            "--engine",
            "numpy",
            "--output-root",
            "out",
        )

    (manifest,) = (tmp_path / "out").rglob("manifest.json")
    outcome = json.loads(manifest.read_text(encoding="utf-8"))["outcome"]
    assert (outcome["interrupted"], outcome["termination_reason"], outcome["evaluations"]) == (True, "interrupted", 60)


def test_the_command_with_several_algorithms_stops(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, press: Callable[..., list[int]]
) -> None:
    monkeypatch.chdir(tmp_path)
    evaluated = press(3)

    with pytest.raises(KeyboardInterrupt):
        _cli(
            monkeypatch,
            "--problem",
            "zdt1",
            "--algorithm",
            "both",
            "--max-evaluations",
            _BUDGET,
            "--population-size",
            _POP,
            "--output-root",
            "out",
        )

    assert len(evaluated) == 3
    assert len(list((tmp_path / "out").rglob("manifest.json"))) == 1


def test_tuning_stops_and_chooses_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, press: Callable[..., list[int]]) -> None:
    evaluated = press(3)

    with pytest.raises(KeyboardInterrupt):
        _cli(
            monkeypatch,
            *("tune", "--problem", "zdt1", "--algorithm", "nsgaii", "--backend", "random", "--budget", _BUDGET, "--tune-budget", 3),
            *("--n-seeds", 1, "--pop-size", _POP, "--n-jobs", 1, "--output-dir", tmp_path / "tune"),
        )

    assert len(evaluated) == 3
    assert not list(tmp_path.rglob("best_config*.json"))


def test_a_profile_stops(monkeypatch: pytest.MonkeyPatch, press: Callable[..., list[int]]) -> None:
    from vamos.experiment.profiler.runner import run_profile

    evaluated = press(3)

    with pytest.raises(KeyboardInterrupt):
        run_profile("zdt1", engines=("numpy",), budget=1000, repeats=2)

    assert len(evaluated) == 3


def test_a_replay_stops(tmp_path: Path, press: Callable[..., list[int]]) -> None:
    source = vamos.save_result(_optimize(), tmp_path / "source")
    press(3)

    with pytest.raises(KeyboardInterrupt):
        vamos.reproduce(source.root, output=tmp_path / "replay")

    assert not (tmp_path / "replay").exists()


def test_the_check_of_a_tuning_space_stops(press: Callable[..., list[int]]) -> None:
    from vamos.engine.tuning.grammar.builtin import builtin_parameter_space
    from vamos.engine.tuning.grammar.default_check import check_default_configuration
    from vamos.foundation.problem.registry import make_problem_selection

    press(3)

    with pytest.raises(KeyboardInterrupt):
        check_default_configuration(builtin_parameter_space("nsgaii"), make_problem_selection("zdt1").instantiate(), max_evaluations=300)
