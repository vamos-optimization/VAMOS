from __future__ import annotations

import json
import os
import shlex
import subprocess
import sys

import pytest

from vamos.engine.config.spec import EXPERIMENT_SPEC_VERSION
from vamos.exceptions import ConfigurationError
from vamos.experiment.cli import quickstart, quickstart_output
from vamos.experiment.cli.main import main


def test_quickstart_template_demo_exists() -> None:
    template = quickstart.get_template("demo")
    assert template.defaults.problem == "zdt1"


def test_quickstart_template_list_smoke(capsys) -> None:
    with pytest.raises(SystemExit) as excinfo:
        quickstart.run_quickstart(["--template", "list", "--yes"])
    assert excinfo.value.code == 0
    out = capsys.readouterr().out
    assert "Quickstart templates:" in out
    assert "demo" in out


def test_quickstart_write_spec(tmp_path) -> None:
    template = quickstart.get_template("demo")
    spec_path = quickstart_output._write_spec(
        title="Quickstart: Demo",
        problem=template.defaults.problem,
        algorithm=template.defaults.algorithm,
        engine=template.defaults.engine,
        budget=template.defaults.budget,
        pop_size=template.defaults.pop_size,
        seed=template.defaults.seed,
        output_root=str(tmp_path / "results"),
        plot=template.defaults.plot,
        config_path=str(tmp_path / "quickstart.json"),
    )
    data = json.loads(spec_path.read_text(encoding="utf-8"))
    assert data["version"] == EXPERIMENT_SPEC_VERSION
    defaults = data["defaults"]
    assert defaults["problem"] == "zdt1"
    assert defaults["algorithm"] == "nsgaii"
    assert defaults["engine"] == "numpy"


@pytest.mark.cli
def test_quickstart_subprocess_smoke(tmp_path) -> None:
    output_root = tmp_path / "results"
    config_path = tmp_path / "quickstart.json"
    env = os.environ.copy()
    env.update({"MPLBACKEND": "Agg", "PYTHONHASHSEED": "0"})
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "vamos.experiment.cli.main",
            "quickstart",
            "--template",
            "demo",
            "--yes",
            "--no-plot",
            "--budget",
            "12",
            "--pop-size",
            "6",
            "--output-root",
            str(output_root),
            "--config-path",
            str(config_path),
            "--no-preflight",
        ],
        capture_output=True,
        timeout=120,
        env=env,
    )
    assert proc.returncode == 0, proc.stderr.decode()
    assert config_path.exists()
    run_dir = output_root / "ZDT1" / "nsgaii" / "numpy" / "seed_42"
    assert {path.name for path in run_dir.iterdir()} == {"manifest.json", "result.npz", "environment.json"}
    assert b"Quickstart complete." in proc.stdout


def _quickstart(output_root, *extra):
    from vamos.experiment.cli import quickstart

    base = ["--template", "demo", "--yes", "--no-plot", "--budget", "12", "--pop-size", "6", "--no-preflight"]
    quickstart.run_quickstart([*base, "--output-root", str(output_root), *extra])


def test_quickstart_twice_does_not_fail(tmp_path, capsys) -> None:
    output_root = tmp_path / "results"
    _quickstart(output_root)
    first = capsys.readouterr().out

    _quickstart(output_root)

    second = capsys.readouterr().out
    assert "seed_42" in first and "seed_43" in second
    assert "Seed 42 already has a run" in second
    assert len(list(output_root.rglob("manifest.json"))) == 2
    assert len(list(output_root.glob("quickstart_*.json"))) == 2
    # The suggested re-run command uses a free seed, and the line holds only the command, so a shell can run it.
    rerun = next(line for line in second.splitlines() if line.startswith("Re-run:"))
    command = shlex.split(rerun.removeprefix("Re-run:").strip(), posix=False)
    assert command[:2] == ["vamos", "--config"] and command[3:] == ["--seed", "44"]
    assert "disabled by --no-plot" in second


def test_quickstart_with_a_taken_explicit_seed_stops_before_writing(tmp_path, capsys) -> None:
    output_root = tmp_path / "results"
    _quickstart(output_root, "--seed", "5")
    capsys.readouterr()

    with pytest.raises(SystemExit) as excinfo:
        _quickstart(output_root, "--seed", "5")

    out = capsys.readouterr().out
    assert excinfo.value.code == 8
    assert "already exists" in out and "--seed 6" in out
    assert len(list(output_root.glob("quickstart_*.json"))) == 1


@pytest.mark.parametrize(
    ("option", "value", "smallest"),
    [("--budget", 0, 1), ("--budget", -7, 1), ("--pop-size", 0, 1), ("--pop-size", -4, 1), ("--seed", -3, 0)],
)
def test_quickstart_refuses_a_value_out_of_range(option: str, value: int, smallest: int, tmp_path, monkeypatch, capsys) -> None:
    # VAMOS 1.6.0 ran the default value instead, without saying so.
    monkeypatch.chdir(tmp_path)

    with pytest.raises(SystemExit) as caught:
        quickstart.run_quickstart(["--yes", "--no-plot", option, str(value)])

    assert caught.value.code == 2
    assert f"{option} must be >= {smallest}, got {value}." in capsys.readouterr().err
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    ("options", "message"),
    [
        (["--problem", "none"], "none"),
        (["--algorithm", "none"], "none"),
        (["--engine", "none"], "none"),
        (["--budget", "50", "--pop-size", "100"], "--max-evaluations"),
    ],
)
def test_quickstart_leaves_no_config_that_cannot_run(options: list[str], message: str, tmp_path, monkeypatch, capsys) -> None:
    monkeypatch.chdir(tmp_path)

    with pytest.raises(SystemExit) as caught:
        quickstart.run_quickstart(["--yes", "--no-plot", *options])

    assert caught.value.code == 2
    assert message in capsys.readouterr().err
    assert not [path for path in tmp_path.rglob("*") if path.is_file()]


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ("--pop-size 1", "selection_pressure (2) cannot exceed population_size (1) for problem 'zdt1'."),
        ("--algorithm smpso --problem zdt5", "the problem's encoding is 'binary'."),
    ],
)
def test_quickstart_refuses_what_validate_config_refuses(options: str, message: str, tmp_path, monkeypatch, capsys) -> None:
    # VAMOS 1.6.0 left the config file and ended with exit code 1.
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["vamos", "quickstart", "--yes", "--no-plot", *options.split()])

    with pytest.raises(SystemExit) as caught:
        main()

    assert caught.value.code == 2
    assert message in capsys.readouterr().err
    assert not [path for path in tmp_path.rglob("*") if path.is_file()]


@pytest.mark.parametrize("options", [["--problem", "none"], ["--pop-size", "1"]])
def test_quickstart_does_not_delete_a_config_that_was_there(options: list[str], tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "mine.json").write_text("{}", encoding="utf-8")

    with pytest.raises((SystemExit, ConfigurationError)):
        quickstart.run_quickstart(["--yes", "--no-plot", *options, "--config-path", "mine.json"])

    assert (tmp_path / "mine.json").exists()


def test_quickstart_takes_the_smallest_values(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)

    quickstart.run_quickstart(["--yes", "--no-plot", "--budget", "2", "--pop-size", "2", "--seed", "0"])

    config = json.loads(next(tmp_path.rglob("quickstart_*.json")).read_text(encoding="utf-8"))["defaults"]
    assert (config["max_evaluations"], config["population_size"], config["seed"]) == (2, 2, 0)
