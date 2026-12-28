"""A wrong value, file or folder ends ``vamos`` with a message and exit code 2, not with a Python traceback."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

from vamos.engine.tuning import config_from_assignment
from vamos.exceptions import ConfigurationError
from vamos.experiment.cli import tune
from vamos.experiment.cli._tune_args import check_run_budgets
from vamos.experiment.cli._tune_spaces import BUILDERS
from vamos.experiment.cli.main import main
from vamos.foundation.eval.backends import MultiprocessingEvalBackend

ABLATION = {
    "algorithm": "nsgaii",
    "engine": "numpy",
    "default_max_evals": 40,
    "problems": ["zdt1"],
    "seeds": [1],
    "base_config": {"population_size": 20},
    "variants": [{"name": "a"}],
}
TUNE = "tune --problem zdt1 --algorithm nsgaii --backend random --budget 40 --tune-budget 2 --n-seeds 1 --pop-size 20 --n-jobs 1"


@pytest.fixture(autouse=True)
def _in_an_empty_folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)


def _error(command: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> str:
    monkeypatch.setattr(sys, "argv", ["vamos", *command.split()])
    with pytest.raises(SystemExit) as caught:
        main()
    assert caught.value.code == 2
    return capsys.readouterr().err


@pytest.mark.parametrize(
    ("command", "message"),
    [
        ("--problem zdt1 --n-var 1", "ZDT1 requires at least two decision variables."),
        ("--problem dtlz2 --n-obj 12 --n-var 5 --max-evaluations 400", "DTLZ problems need n_var >= n_obj"),
        ("--problem zdt1 --hv-threshold 0.5 --hv-reference-front none.csv", "none.csv not found."),
        ("--problem zdt1 --max-evaluations 100 --output-root taken", "taken"),
        ("zoo run zdt1 --engine none", "Unknown engine 'none'"),
        ("zoo run zdt1 --budget 0", "max_evaluations must be a positive integer; got 0"),
        ("zoo run zdt1 --budget 50 --pop-size 100", "(max_evaluations=50, pop_size=100)"),
        ("zoo run zdt1 --budget 200 --seed -1", "non-negative"),
        ("zoo run zdt1 --budget 100 --output taken", "taken"),
        ("quickstart --yes --no-plot --template none", "Unknown template 'none'"),
        ("quickstart --yes --no-plot --budget 100 --pop-size 20 --config-path taken/c.json", "taken"),
        ("create-problem --yes --name x --output taken/x.py", "taken"),
        ("ablation --config none.json", "none.json' does not exist."),
        (f"{TUNE} --n-var 1", "Problem 'zdt1' does not accept --n-var 1 --n-obj 2: ZDT1 requires at least two"),
        (TUNE.replace("zdt1", "zdt5"), "Problem 'zdt5' does not accept --n-var 30 --n-obj 2"),
        (TUNE.replace("--n-jobs 1", "--n-jobs 0"), "--n-jobs must be >= 1, or -1"),
        (f"{TUNE} --seed -1", "--seed and --split-seed must be >= 0."),
        (f"{TUNE} --split-seed -1", "--seed and --split-seed must be >= 0."),
        ("profile --budget 300 --engines numpy --repeats 1 --seed -1", "argument --seed/-s: must be a non-negative integer, got -1"),
        ("profile --budget 100 --engines numpy --repeats 1 --output none/p.csv", "--output: cannot write 'none/p.csv'"),
        ("profile --budget 100 --engines numpy --repeats 1 --output .", "--output: cannot write '.'"),
    ],
)
def test_a_wrong_input_is_a_message(
    command: str, message: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    (tmp_path / "taken").write_text("a file, not a folder", encoding="utf-8")

    error = _error(command, monkeypatch, capsys)

    assert message in error and "Traceback" not in error
    assert [path.name for path in tmp_path.rglob("*") if path.is_file()] == ["taken"]


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ("--budget 10", "--budget 10 does not cover the initial population of nsgaii, 20 evaluations with --pop-size 20,"),
        ("--budget 39 --algorithm ccmo", "--budget 39 does not cover the initial population of ccmo, 40 evaluations"),
        ("--budget 14 --algorithm ctaea --n-obj 3 --problem dtlz2", "--budget 14 does not cover the initial population of ctaea, 15 eval"),
        ("--budget 1 --algorithm pesa2", "--budget 1 does not cover the initial population of pesa2, 2 evaluations"),
        ("--budget 10 --algorithm nsgaii_permutation --problem tsp6 --n-var 6", "initial population of nsgaii, 20 evaluations"),
        ("--fidelity-levels 5,10", "--fidelity-levels 10 does not cover"),
        ("--backend racing --multi-fidelity --initial-configs 1 --fidelity-levels 30,10,40", "--fidelity-levels 10 does not cover"),
        ("--backend racing --multi-fidelity --initial-configs 1 --pop-size 1001", "--fidelity-levels 1000 does not cover"),
        ("--validation-budget 10", "--validation-budget 10 does not cover"),
        ("--run-test --test-budget 10", "--test-budget 10 does not cover"),
        ("--finisher-budget 10", "--finisher-budget 10 does not cover"),
        ("--budget 10 --fidelity-levels 20,40", "--budget 10 does not cover"),
    ],
)
def test_a_tuning_budget_below_the_initial_population_is_a_message(
    options: str, message: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    error = _error(f"{TUNE} {options}", monkeypatch, capsys)

    assert message in error and "Traceback" not in error
    assert "or lower --pop-size." in error
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ("--pop-size 1 --algorithm ibea", "--pop-size 1 is below the smallest population of ibea with 2 objectives, 2."),
        ("--pop-size 3 --algorithm gde3", "--pop-size 3 is below the smallest population of gde3 with 2 objectives, 4."),
        ("--pop-size 2 --algorithm rvea --n-obj 3 --problem dtlz2", "of rvea with 3 objectives, 3."),
    ],
)
def test_a_tuning_population_below_the_smallest_is_a_message(
    options: str, message: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    error = _error(f"{TUNE} {options}", monkeypatch, capsys)

    assert message in error and "Traceback" not in error
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    "options",
    [
        "--budget 20",
        "--pop-size 1",
        "--budget 40 --pop-size 4 --algorithm gde3",
        "--smoke --algorithm nsgaiii --n-obj 3 --problem dtlz2 --pop-size 1",
        "--budget 40 --algorithm ccmo",
        "--budget 15 --algorithm ctaea --n-obj 3 --problem dtlz2",
        "--budget 20 --algorithm pesa2",
        "--budget 2 --algorithm paes",
        "--fidelity-levels 10,20",
        "--no-run-validation --validation-budget 10",
        "--test-budget 10",
        "--no-run-statistical-finisher --finisher-budget 10",
        "--backend racing --fidelity-levels 10,20",
        "--backend racing --multi-fidelity --initial-configs 1 --fidelity-levels 20,30",
    ],
)
def test_a_tuning_budget_that_covers_the_initial_population_runs(
    options: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    monkeypatch.setattr(sys, "argv", ["vamos", *f"{TUNE} --n-var 8 {options} --output-dir r".split()])
    main()

    output = capsys.readouterr()
    assert "Traceback" not in output.err + output.out
    summary = json.loads(next((tmp_path / "r").rglob("tuning_summary.json")).read_text(encoding="utf-8"))
    assert summary["failed_evaluations"] == 0 < summary["evaluations"]


@pytest.mark.parametrize("n_obj", [3, 5])
@pytest.mark.parametrize("algorithm", ["moead", "pps", "rvea"])
def test_a_tuning_budget_covers_the_population_that_has_weight_vectors(algorithm: str, n_obj: int) -> None:
    """Above 5000 individuals the runs take the largest population with weights, so the budget covers that one."""
    space = BUILDERS[algorithm]().to_param_space()
    assignment = {**space.sample(np.random.default_rng(1)), "pop_size": 6000, "n_obj": n_obj}
    population = config_from_assignment(algorithm, assignment).pop_size
    assert population < 6000

    def check(budget: int) -> None:
        options = f"--algorithm {algorithm} --n-obj {n_obj} --pop-size 6000 --budget {budget} --backend random"
        args = tune._parse_args(options.split())
        check_run_budgets(args, space, pop_size=6000)

    check(population)
    with pytest.raises(ConfigurationError, match=f"{population} evaluations with --pop-size 6000"):
        check(population - 1)


def test_tune_still_takes_all_the_cores() -> None:
    assert tune._parse_args(["--n-jobs", "-1"]).n_jobs == -1


def test_the_traceback_is_one_option_away(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    assert "Add --traceback to the command" in _error("zoo run zdt1 --engine none", monkeypatch, capsys)

    monkeypatch.setattr(sys, "argv", ["vamos", *"zoo run zdt1 --engine none --traceback".split()])
    with pytest.raises(ValueError, match="Unknown engine 'none'"):
        main()


def test_an_error_that_is_not_about_the_input_keeps_its_traceback(monkeypatch: pytest.MonkeyPatch) -> None:
    import vamos.experiment.zoo.cli as zoo

    def broken(argv: object) -> int:
        raise TypeError("a defect")

    monkeypatch.setattr(zoo, "main", broken)
    monkeypatch.setattr(sys, "argv", ["vamos", "zoo", "list"])
    with pytest.raises(TypeError, match="a defect"):
        main()


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"variants": []}, "'variants' must be a non-empty list."),
        ({"variants": [{"name": "a"}, {"name": "a"}]}, "unique names"),
        ({"variants": ["a"]}, "Each variant entry must be a mapping."),
        ({"default_max_evals": -1}, "positive integer 'default_max_evals'"),
        ({"seeds": ["one"]}, "'seeds' entries must be integers."),
        ({"none": 3}, "unsupported keys: none."),
        (None, "Ablation config must be a mapping"),
    ],
)
def test_a_wrong_ablation_file_is_a_message(
    changes: dict[str, object] | None, message: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    content = ["a", "list"] if changes is None else {**ABLATION, **changes}
    (tmp_path / "a.json").write_text(json.dumps(content), encoding="utf-8")

    assert message in _error("ablation --config a.json", monkeypatch, capsys)
    assert [path.name for path in tmp_path.iterdir()] == ["a.json"]


def _config(tmp_path: Path, name: str, value: object, *, in_the_problem_block: bool) -> None:
    defaults: dict[str, object] = {"problem": "zdt1", "n_var": 6, "population_size": 20, "max_evaluations": 40, "engine": "numpy"}
    block = {} if in_the_problem_block else {name: value}
    spec = {"version": "1", "defaults": {**defaults, **block}, "problems": {"zdt1": {name: value}} if in_the_problem_block else {}}
    (tmp_path / "c.json").write_text(json.dumps(spec), encoding="utf-8")


@pytest.mark.parametrize("in_the_problem_block", [False, True], ids=["defaults", "problem"])
@pytest.mark.parametrize("value", [[1, 2], {"a": 1}, True, 40.5, "many"], ids=str)
@pytest.mark.parametrize("name", ["max_evaluations", "population_size", "seed", "n_var", "selection_pressure"])
def test_a_config_value_that_is_not_an_integer_is_a_message(
    name: str,
    value: object,
    in_the_problem_block: bool,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    _config(tmp_path, name, value, in_the_problem_block=in_the_problem_block)
    error = _error("--config c.json --validate-config", monkeypatch, capsys)

    option = f"argument --{name.replace('_', '-')}"
    if in_the_problem_block:
        assert f"problems.zdt1.{name}: must be an integer, got {value!r}." in error
    elif value == "many":
        assert f"{option}: invalid int value: 'many'" in error
    else:
        assert f"{option}: must be an integer, got {value!r}. (set by defaults.{name} in the config file)" in error


@pytest.mark.parametrize(
    ("name", "value", "message"),
    [
        ("hv_threshold", [0.5], "must be a number, got [0.5]."),
        ("problem", ["zdt1", "zdt2"], "must be a single text value, got ['zdt1', 'zdt2']."),
        ("problem", 1.5, "must be a single text value, got 1.5."),
        ("output_root", {"a": 1}, "must be a single text value, got {'a': 1}."),
        ("max_evaluations", None, "--max-evaluations must be a positive integer."),
        ("population_size", None, "--population-size must be a positive integer."),
        ("selection_pressure", None, "--selection-pressure must be a positive integer."),
    ],
)
def test_the_other_wrong_config_values_are_messages(
    name: str, value: object, message: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    _config(tmp_path, name, value, in_the_problem_block=False)

    assert message in _error("--config c.json --validate-config", monkeypatch, capsys)


@pytest.mark.parametrize("in_the_problem_block", [False, True], ids=["defaults", "problem"])
@pytest.mark.parametrize(
    ("name", "value", "taken"), [("seed", 3.0, 3), ("seed", "3", 3), ("population_size", 10.0, 10), ("n_var", "8", 8), ("n_var", 8.0, 8)]
)
def test_whole_numbers_are_accepted_in_every_form(
    name: str, value: object, taken: int, in_the_problem_block: bool, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _config(tmp_path, name, value, in_the_problem_block=in_the_problem_block)
    monkeypatch.setattr(sys, "argv", ["vamos", "--config", "c.json", "--output-root", "r"])
    main()

    run = json.loads(next((tmp_path / "r").rglob("manifest.json")).read_text(encoding="utf-8"))["resolved_spec"]
    found = {"seed": run["seed"], "n_var": run["problem"]["config"]["n_var"], "population_size": run["population"]["initial_size"]}
    assert found[name] == taken


@pytest.mark.skipif(os.name != "nt", reason="Python limits the processes to wait for on Windows only.")
def test_too_many_workers_for_windows_are_refused_before_the_run(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    assert MultiprocessingEvalBackend(n_workers=61).n_workers == 61
    with pytest.raises(ConfigurationError, match="at most 61 on Windows, got 64"):
        MultiprocessingEvalBackend(n_workers=64)


@pytest.mark.parametrize("name", ["../b", "..", "a/../../b"])
def test_an_ablation_variant_cannot_write_outside_the_output_root(
    name: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    config = {**ABLATION, "output_root": "out", "variants": [{"name": "a"}, {"name": name}]}
    (tmp_path / "ablation.json").write_text(json.dumps(config), encoding="utf-8")

    error = _error("ablation --config ablation.json", monkeypatch, capsys)

    assert f"Ablation variant name {name!r} leads to " in error
    assert "outside the output folder" in error
    # Neither the variants before it nor the folder.
    assert [path.name for path in tmp_path.iterdir()] == ["ablation.json"]


def test_a_variant_that_does_not_name_a_folder_can_have_any_name(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    variants = [{"name": "../b"}, {"name": "../c", "config_overrides": {"output_root": "elsewhere"}}]
    config = {**ABLATION, "default_max_evals": 20, "output_root": "out", "variants": variants}
    (tmp_path / "ablation.json").write_text(json.dumps(config), encoding="utf-8")

    monkeypatch.setattr(sys, "argv", ["vamos", "ablation", "--config", "ablation.json", "--flat-output"])
    main()

    assert (tmp_path / "out" / "study-0000").is_dir()
    assert (tmp_path / "elsewhere" / "study-0001").is_dir()


@pytest.mark.parametrize("name", ["../b", "..", "a/../../b"])
def test_a_tune_name_cannot_write_outside_the_output_folder(
    name: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    error = _error(f"{TUNE} --output-dir out --name {name}", monkeypatch, capsys)

    assert f"--name {name!r} leads to " in error
    assert "outside the output folder" in error
    assert list(tmp_path.iterdir()) == []
