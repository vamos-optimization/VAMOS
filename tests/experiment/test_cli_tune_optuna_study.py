"""A persistent Optuna study of ``vamos tune`` holds only the trials of one evaluation protocol."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest

from vamos.engine.tuning import Instance
from vamos.experiment.cli import _tune_runtime as tune_runtime
from vamos.experiment.cli import tune

_BASE = ["--algorithm", "nsgaii", "--backend", "optuna", "--optuna-storage", "sqlite:///tune.db"]


def _study_name(*options: str, base: list[str] = _BASE) -> str:
    """The name that ``vamos tune`` gives to the study of these options, without running it."""
    args = tune._parse_args([*base, *options])
    problems = [name.strip() for name in args.instances.split(",") if name.strip()] or [args.problem]
    task = tune_runtime.build_task(
        args,
        tune_runtime.BUILDERS[args.algorithm]().to_param_space(),
        budget_per_run=max(args.fidelity_levels or [args.budget]),
        instances=[Instance(name=name, n_var=args.n_var, kwargs={}) for name in problems],
    )
    return tune_runtime._versioned_optuna_study_name(args, task)


@pytest.mark.parametrize("named", [(), ("--optuna-study-name", "mine")])
@pytest.mark.parametrize(
    "options",
    [
        ("--instances", "dtlz2,dtlz5"),
        ("--instances", "zdt1,zdt2"),
        ("--problem", "zdt2"),
        ("--n-var", "10"),
        ("--n-obj", "3", "--problem", "dtlz2"),
        ("--n-seeds", "3"),
        ("--seed", "5"),
        ("--budget", "900"),
        ("--pop-size", "40"),
        ("--ref-point", "2,2"),
        ("--aggregate-mode", "median"),
        ("--runtime-penalty", "0.5"),
        ("--failure-score", "-1"),
        ("--fidelity-levels", "1000,5000"),
    ],
    ids=lambda options: " ".join(options),
)
def test_a_setting_that_changes_the_scores_names_another_study(named: tuple[str, ...], options: tuple[str, ...]) -> None:
    assert _study_name(*named, *options) != _study_name(*named)


@pytest.mark.parametrize(
    "options",
    [
        ("--fidelity-levels", "2000,5000"),
        ("--fidelity-min-instance-frac", "0.5"),
        ("--fidelity-min-seed-count", "1"),
        ("--fidelity-max-seed-count", "2"),
        ("--fidelity-selection-seed", "3"),
    ],
    ids=lambda options: " ".join(options),
)
def test_another_fidelity_schedule_names_another_study(options: tuple[str, ...]) -> None:
    schedule = ("--backend", "bohb_optuna", "--instances", "zdt1,dtlz2", "--fidelity-levels", "1000,5000")

    assert _study_name(*schedule, *options) != _study_name(*schedule)


@pytest.mark.parametrize("named", [(), ("--optuna-study-name", "mine")])
@pytest.mark.parametrize(
    "options",
    [
        (),
        ("--tune-budget", "400"),
        ("--n-jobs", "2"),
        ("--timeout-seconds", "60"),
        ("--name", "again"),
        ("--ref-point", "10,10"),
        ("--validation-topk", "3"),
        ("--instances", "zdt1"),
    ],
    ids=lambda options: " ".join(options) or "same command",
)
def test_a_command_that_scores_as_before_resumes_its_study(named: tuple[str, ...], options: tuple[str, ...]) -> None:
    assert _study_name(*named, *options) == _study_name(*named)


def test_the_name_keeps_the_base_the_contract_and_the_space() -> None:
    base = r"__vamos_cli_final_population_hv_[0-9a-f]{16}_[0-9a-f]{16}"

    assert re.fullmatch(f"mine{base}", _study_name("--optuna-study-name", "mine"))
    assert re.fullmatch(f"tune_zdt1_nsgaii_optuna_1{base}", _study_name("--problem", "zdt1"))
    # The names of the instances, not the default of --problem, which such a command does not use.
    assert re.fullmatch(f"tune_dtlz2-dtlz5_nsgaii_optuna_1{base}", _study_name("--instances", "dtlz2,dtlz5"))
    assert _study_name("--instances", "zdt1,zdt2,zdt3,zdt4,zdt6").startswith("tune_zdt1-zdt2-zdt3-and-2-more_nsgaii_optuna_1__")


def test_a_second_problem_in_the_same_storage_is_tuned(tmp_path: Path) -> None:
    pytest.importorskip("optuna")

    def run(name: str, *options: str) -> dict[str, Any]:
        command = ["--backend", "optuna", "--algorithm", "nsgaii", "--n-seeds", "1", "--n-jobs", "1", "--pop-size", "10"]
        command += ["--no-run-statistical-finisher", "--optuna-storage", f"sqlite:///{(tmp_path / 'tune.db').as_posix()}"]
        assert tune.main([*command, "--output-dir", str(tmp_path), "--name", name, *options]) == 0
        summary: dict[str, Any] = json.loads((tmp_path / name / "tuning_summary.json").read_text(encoding="utf-8"))
        return summary

    zdt = ("--instances", "zdt1,zdt2,zdt3", "--budget", "40")
    dtlz = ("--instances", "dtlz2,dtlz5,dtlz7", "--budget", "50")
    first = run("first", *zdt, "--tune-budget", "2")
    other = run("other", *dtlz, "--tune-budget", "2")
    resumed = run("resumed", *zdt, "--tune-budget", "3")

    trials = [(item["evaluations"], item["trials_observed"]) for item in (first, other, resumed)]
    per_trial = first["evaluations"] // 2
    assert trials == [(2 * per_trial, 2), (2 * per_trial, 2), (per_trial, 3)]
    assert (first["problem"], other["problem"]) == ("zdt1,zdt2,zdt3", "dtlz2,dtlz5,dtlz7")


def test_the_summary_names_the_tuned_problems(tmp_path: Path) -> None:
    command = ["--backend", "random", "--algorithm", "nsgaii", "--n-seeds", "1", "--n-jobs", "1", "--pop-size", "10"]
    command += ["--budget", "20", "--tune-budget", "1", "--no-run-statistical-finisher", "--output-dir", str(tmp_path)]

    assert tune.main([*command, "--name", "several", "--instances", "zdt2, zdt3"]) == 0
    assert tune.main([*command, "--name", "one", "--problem", "zdt4"]) == 0

    problems = [json.loads((tmp_path / name / "tuning_summary.json").read_text(encoding="utf-8"))["problem"] for name in ("several", "one")]
    assert problems == ["zdt2,zdt3", "zdt4"]
