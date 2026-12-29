"""The guide for AI assistants: its examples run, and its tables say what the installed VAMOS does."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import vamos
from vamos import algorithms
from vamos.algorithms import MOEADConfig, NSGAIIConfig, NSGAIIIConfig, SPEA2Config
from vamos.experiment.cli.main import main

GUIDE = Path(__file__).resolve().parents[2] / "docs" / "guide" / "ai-assistants.md"
TEXT = GUIDE.read_text(encoding="utf-8")


def section(title: str) -> str:
    return TEXT.split(f"\n## {title}\n", 1)[1].split("\n## ", 1)[0]


def run_example(title: str) -> dict[str, Any]:
    (code,) = re.findall(r"^```python\n(.*?)^```", section(title), flags=re.DOTALL | re.MULTILINE)
    if title == "Compare algorithms fairly":
        for long, short in [("list(range(5))", "list(range(2))"), ("max_evaluations=2_000", "max_evaluations=300")]:
            assert code.count(long) == 1
            code = code.replace(long, short)
    namespace: dict[str, Any] = {"__name__": "example"}
    exec(compile(code, str(GUIDE), "exec"), namespace)
    return namespace


def rows(title: str) -> list[list[str]]:
    lines = [line for line in section(title).splitlines() if line.startswith("|")]
    return [[cell.strip() for cell in line.strip("|").split("|")] for line in lines[2:]]


def run_json(capsys: pytest.CaptureFixture[str], *arguments: str) -> tuple[int, dict[str, Any]]:
    capsys.readouterr()
    code = 0
    try:
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr("sys.argv", ["vamos", *arguments, "--json"])
            main()
    except SystemExit as stop:
        code = int(stop.code or 0)
    document = json.loads(capsys.readouterr().out)
    assert isinstance(document, dict)
    return code, document


def has_path(document: Any, path: str) -> bool:
    for name in path.split("."):
        if not isinstance(document, dict) or name not in document:
            return False
        document = document[name]
    return True


def test_every_example_is_run_here() -> None:
    assert TEXT.count("```python") == 5


def test_the_public_modules_exist_and_the_names_are_listed(capsys: pytest.CaptureFixture[str]) -> None:
    title = "Rules that avoid most mistakes"
    for module in re.findall(r"`(vamos(?:\.\w+)?)`", section(title).split(" are internal", 1)[0]):
        __import__(module)
    run_example(title)
    printed = capsys.readouterr().out
    assert vamos.__version__ in printed and "nsgaii" in printed and "zdt1" in printed and "sbx" in printed


def test_the_constrained_problem(capsys: pytest.CaptureFixture[str]) -> None:
    example = run_example("A problem of your own, with constraints")
    assert "all feasible: True" in capsys.readouterr().out
    # A design checked by hand: 7.8e-6 kg/mm3, a diameter of 30 mm and a length of 400 mm.
    mass, deflection = example["objectives"](np.array([30.0, 400.0]))
    assert mass == pytest.approx(2.205, abs=1e-3)
    assert deflection == pytest.approx(64e3 * 400**3 / (3 * 207e3 * np.pi * 30**4))
    np.testing.assert_allclose(example["F"], [example["objectives"](x) for x in example["X"]])
    np.testing.assert_allclose(example["G"], [example["constraints"](x) for x in example["X"]])


def test_the_configured_algorithm() -> None:
    example = run_example("Choose and configure an algorithm")
    assert example["result"].X.shape[0] == 100
    assert example["result"].front().shape[0] > 20


def test_the_problem_with_one_objective() -> None:
    best = run_example("One objective")["best"]
    assert best["feasible"] and float(best["value"]) < 1e-6
    np.testing.assert_allclose(best["X"], 1.0, atol=1e-2)


def test_the_results_table(tmp_path: Path) -> None:
    result = vamos.optimize("zdt1", algorithm="nsgaii", pop_size=20, max_evaluations=100, engine="numpy", seed=1)
    assert not hasattr(result, "G")
    assert result.data["evaluations"] == 100
    vamos.save_result(result, tmp_path / "run")
    np.testing.assert_array_equal(vamos.load_result(tmp_path / "run").F, result.F)


def test_the_study(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    pytest.importorskip("moocore")
    monkeypatch.chdir(tmp_path)
    example = run_example("Compare algorithms fairly")
    assert {len(values) for values in example["igd"].values()} == {2} and len(example["igd"]) == 4
    assert re.findall(r"^(zdt[12]) .* A12=", capsys.readouterr().out, flags=re.MULTILINE) == ["zdt1", "zdt2"]


def test_the_equivalents_of_pymoo_and_jmetal_are_accepted() -> None:
    calls = [call for row in rows("From pymoo and jMetal") for call in re.findall(r"`(\.\w+\(.*?\))`", row[2])]
    assert len(calls) == 4
    for call in calls:
        crossover, mutation = ("single_point", "bitflip") if "bitflip" in call else ("sbx", "pm")
        builder = NSGAIIConfig.builder().pop_size(20).crossover(crossover).mutation(mutation).selection("tournament")
        eval(f"builder{call}.build()", {"builder": builder})
    result = vamos.optimize("zdt1", algorithm="nsgaii", pop_size=20, termination=("n_gen", 3), engine="numpy", seed=1)
    assert result.data["evaluations"] in (60, 80)
    with pytest.raises(TypeError):
        vamos.optimize("zdt1", algorithm="nsgaii", n_gen=100)  # type: ignore[call-overload]
    assert "simulated_binary" not in algorithms.available_crossover_methods("real")


def test_the_changes_since_1_x() -> None:
    for builder, name in [
        (NSGAIIConfig.builder(), "replacement_size"),
        (NSGAIIIConfig.builder(), "pop_size_auto"),
        (NSGAIIIConfig.builder(), "enforce_ref_dirs"),
        (SPEA2Config.builder(), "selection"),
    ]:
        assert name in section("From VAMOS 1.x to 2.0")
        assert not hasattr(builder, name)
    assert MOEADConfig.default().aggregation[0] == "tchebycheff"
    result = vamos.optimize("zdt1", algorithm="nsgaii", pop_size=20, max_evaluations=100, engine="numpy", seed=1)
    result.best("balanced_sum")
    with pytest.raises(ValueError):
        result.best("knee")


def test_the_json_of_the_command_line(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    pytest.importorskip("moocore")
    monkeypatch.chdir(tmp_path)
    title = "The command line in JSON"
    (config,) = re.findall(r"^```json\n(.*?)^```", section(title), flags=re.DOTALL | re.MULTILINE)
    study = json.loads(config) | {"seeds": [0], "problems": ["zdt1"], "max_evaluations": 200}
    Path("study.json").write_text(json.dumps(study), encoding="utf-8")
    vamos.save_result(vamos.optimize("zdt1", algorithm="nsgaii", pop_size=20, max_evaluations=100, seed=1), "RUN")

    documents = {}
    for command, fields in rows(title):
        words = command.strip("`").split()
        assert words[0] == "vamos" and words[-1] == "--json"
        code, document = run_json(capsys, *words[1:-1])
        assert code == 0 and document["document_type"], command
        documents[" ".join(words[1:3])] = document
        names = re.findall(r"`([^`]+)`", fields.split(", one per task", 1)[0])
        assert [name for name in names if not has_path(document, name)] == [], command
        if words[1] == "study":
            assert {"exit_code", "errors", "next_actions"} <= set(document)

    per_task = re.findall(r"`(\w+)`", next(fields for command, fields in rows(title) if "summarize" in command).split("one per task", 1)[1])
    summary = documents["study summarize"]["payload"]["summary"]["rows"]
    assert len(summary) == 2 and len(per_task) == 6
    assert all(set(per_task) <= set(row) and "igd_plus" in row["metrics"] for row in summary)
    assert sum(documents["study run"]["payload"]["report"]["counts"].values()) >= 2


def test_the_json_of_a_wrong_command(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    config = tmp_path / "study.json"
    config.write_text(json.dumps({"problems": ["zdt1"], "algorithms": ["nsgaii"], "seeds": [0], "max_evals": 100}), encoding="utf-8")
    code, document = run_json(capsys, "study", "plan", str(config))
    assert code == document["exit_code"] == 2
    assert document["errors"][0]["reason"] == "UNKNOWN_FIELD"
    assert {"expected", "action"} <= set(document["errors"][0])

    code, document = run_json(capsys, "results", "inspect", str(tmp_path / "missing"))
    assert code != 0 and document["error"]
