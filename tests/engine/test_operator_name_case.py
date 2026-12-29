"""The names of the operators in capitals, as the papers write them, are the same operators in every algorithm."""

from __future__ import annotations

import sys
from dataclasses import fields, replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import vamos.algorithms as algorithms
from vamos import optimize
from vamos.algorithms import CROSLConfig, NSGAIIConfig, SMPSOConfig
from vamos.exceptions import ConfigurationError
from vamos.experiment.cli.main import main
from vamos.run_artifacts import load_result, load_run, reproduce, save_result

CONFIGS = {
    name.removesuffix("Config").lower(): getattr(algorithms, name)
    for name in dir(algorithms)
    if name.endswith("Config") and hasattr(getattr(algorithms, name), "default")
}
WITH_MUTATION = sorted(name for name, config in CONFIGS.items() if "mutation" in {field.name for field in fields(config)})


def _names(algorithm: str) -> dict[str, tuple[str, dict[str, Any]]]:
    """An operator of each kind that the algorithm has, in lower case."""
    crossover = ("de", {"cr": 0.9, "f": 0.5}) if algorithm in ("pps", "top") else ("sbx", {"prob": 0.9, "eta": 20.0})
    given = {"crossover": crossover, "mutation": ("pm", {"prob": 0.1, "eta": 20.0}), "repair": ("reflect", {})}
    return {kind: operator for kind, operator in given.items() if kind in {field.name for field in fields(CONFIGS[algorithm])}}


@pytest.mark.parametrize("algorithm", WITH_MUTATION)
def test_an_operator_in_capitals_is_the_same_operator(algorithm: str) -> None:
    names = _names(algorithm)
    problem = "sphere" if algorithms.objective_range(algorithm).maximum == 1 else "dtlz2"
    default = CONFIGS[algorithm].default()
    written = {kind: (f" {name.upper()}", options) for kind, (name, options) in names.items()}
    config, capitals = replace(default, **names), replace(default, **written)
    assert capitals == config
    assert CONFIGS[algorithm].from_dict({**config.to_dict(), **written}) == config
    runs = [optimize(problem, algorithm=algorithm, algorithm_config=each, max_evaluations=400, seed=2) for each in (config, capitals)]
    np.testing.assert_array_equal(runs[1].F, runs[0].F)


@pytest.mark.parametrize("problem", ["bin_feat", "int_alloc", "tsp6", "mixed_design"])
@pytest.mark.parametrize("algorithm", ["nsgaii", "agemoea", "spea2"])
def test_the_operators_of_other_encodings_too(algorithm: str, problem: str) -> None:
    encoding = {"bin_feat": "binary", "int_alloc": "integer", "tsp6": "permutation", "mixed_design": "mixed"}[problem]
    config = CONFIGS[algorithm].default(encoding=encoding)
    capitals = replace(
        config, crossover=(config.crossover[0].upper(), config.crossover[1]), mutation=(config.mutation[0].title(), config.mutation[1])
    )
    runs = [optimize(problem, algorithm=algorithm, algorithm_config=each, max_evaluations=250, seed=2) for each in (config, capitals)]
    np.testing.assert_array_equal(runs[1].F, runs[0].F)


def test_every_form_of_an_operator() -> None:
    default = NSGAIIConfig.default()
    assert NSGAIIConfig.builder().pop_size(10).crossover("SBX").mutation("PM").selection("tournament").build().crossover == ("sbx", {})
    assert NSGAIIConfig.from_dict({**default.to_dict(), "crossover": ["BLX_Alpha", {"alpha": 0.3}]}).crossover == (
        "blx_alpha",
        {"alpha": 0.3},
    )
    assert replace(default, repair="Clip").repair == "clip"
    assert replace(default, repair={"method": "Clip"}).repair == {"method": "clip"}
    assert replace(default, repair="AUTO").repair == "auto"
    assert replace(SMPSOConfig.default(), repair="None").repair == "none"


def test_the_substrates_of_cro_sl() -> None:
    substrates = (("SBX", {"prob": 1.0}), ("Harmony", {}))
    config = replace(CROSLConfig.default(), substrates=substrates)
    assert [name for name, _ in config.substrates] == ["sbx", "harmony"]


def test_the_message_of_an_unknown_operator_repeats_what_was_written() -> None:
    with pytest.raises(ConfigurationError, match="Unknown crossover 'SBXX'. Did you mean 'sbx'?"):
        replace(NSGAIIConfig.default(), crossover=("SBXX", {}))
    with pytest.raises(ConfigurationError, match="Unknown substrate 'Harmonic'"):
        replace(CROSLConfig.default(), substrates=(("Harmonic", {}),))


def test_a_run_in_capitals_is_recorded_as_the_same_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Its record names the operator of VAMOS, so it can be replayed; from a configuration file too."""
    text = (
        "version: '1'\ndefaults:\n  problem: zdt1\n  algorithm: agemoea\n  engine: numpy\n  population_size: 20\n  max_evaluations: 100\n"
        "  seed: 3\n  output_root: {root}\n  agemoea:\n    crossover: {{method: {crossover}, prob: 0.8, eta: 5.0}}\n    mutation: {mutation}\n"
    )
    found = []
    for crossover, mutation in (("sbx", "pm"), ("SBX", "PM")):
        root = tmp_path / f"run{len(found)}"  # Not the name: Windows folders ignore case.
        path = tmp_path / f"run{len(found)}.yaml"
        path.write_text(text.format(root=root.as_posix(), crossover=crossover, mutation=mutation), encoding="utf-8")
        monkeypatch.setattr(sys, "argv", ["vamos", "--config", str(path)])
        main()
        found.append(load_result(next(root.rglob("result.npz")).parent))
    np.testing.assert_array_equal(found[1].F, found[0].F)
    config = replace(NSGAIIConfig.default(), crossover=("SBX", {}), mutation=("PM", {}))
    save_result(optimize("zdt1", algorithm="nsgaii", algorithm_config=config, max_evaluations=200, seed=1), tmp_path / "run")
    operators = load_run(tmp_path / "run").manifest.resolved_spec["operators"]
    assert operators["crossover"]["component_id"] == "vamos.operator:sbx@1" and operators["crossover"]["provider"]["type"] == "built_in"
    assert reproduce(tmp_path / "run", output=tmp_path / "replay").exact is True
