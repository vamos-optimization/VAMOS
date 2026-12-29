"""The algorithms for some encodings say, with a VAMOS error, which problems they cannot run."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

import vamos
from vamos.engine.algorithm.catalog import (
    ENABLED_ALGORITHMS,
    SUPPORTED_ENCODINGS,
    check_encoding,
    encoding_violation,
    runs_on,
)
from vamos.exceptions import ConfigurationError
from vamos.experiment.cli.main import main
from vamos.foundation.encoding import normalize_encoding
from vamos.foundation.problem.registry import make_problem_selection
from vamos.foundation.problem.registry.specs import get_problem_specs

from ._one_objective import ONE_OBJECTIVE, population

# A registry problem of each encoding.
PROBLEMS = {"real": "zdt1", "binary": "zdt5", "integer": "int_alloc", "permutation": "tsp6", "mixed": "mixed_design"}
PAIRS = [(name, encoding) for name, supported in sorted(SUPPORTED_ENCODINGS.items()) for encoding in PROBLEMS if encoding not in supported]


class _FirstObjective:
    """A registry problem with its first objective alone."""

    def __init__(self, name: str) -> None:
        self._problem = make_problem_selection(name).instantiate()
        self.n_obj = 1

    def __getattr__(self, name: str) -> object:
        return getattr(self._problem, name)

    def evaluate(self, X: np.ndarray, out: dict[str, np.ndarray]) -> None:
        full = dict(out, F=np.empty((X.shape[0], self._problem.n_obj)))
        self._problem.evaluate(X, full)
        out["F"][:] = full["F"][:, :1]


def _problem_for(algorithm: str, encoding: str) -> object:
    """A problem of this encoding with as many objectives as ``algorithm`` takes."""
    return _FirstObjective(PROBLEMS[encoding]) if algorithm in ONE_OBJECTIVE else PROBLEMS[encoding]


class _MixedWithPermutation:
    """A mixed problem with one real variable and a permutation of three items."""

    n_var, n_obj, n_constraints, encoding = 4, 2, 0, "mixed"
    xl, xu = np.zeros(4), np.array([1.0, 2.0, 2.0, 2.0])
    mixed_spec = {"real_idx": [0], "perm_idx": [1, 2, 3], "real_lower": [0.0], "real_upper": [1.0]}

    def evaluate(self, X: np.ndarray, out: dict[str, np.ndarray]) -> None:
        raise AssertionError("no solution should be evaluated")


@pytest.mark.parametrize("algorithm", ENABLED_ALGORITHMS)
@pytest.mark.parametrize("encoding", sorted(PROBLEMS))
def test_the_table_of_encodings_is_what_the_algorithms_run(algorithm: str, encoding: str) -> None:
    def run() -> object:
        problem = _problem_for(algorithm, encoding)
        return vamos.optimize(problem, algorithm=algorithm, max_evaluations=24, seed=1, engine="numpy", **population(algorithm, 12))

    if encoding_violation(algorithm, encoding) is None:
        assert run() is not None
    else:
        with pytest.raises(ConfigurationError, match=f"variables; the problem's encoding is '{encoding}'"):
            run()


def test_smpso_does_not_run_a_permutation_segment() -> None:
    problem = _MixedWithPermutation()
    assert encoding_violation("smpso", "mixed", {"perm_idx": []}) is None
    with pytest.raises(ConfigurationError, match="permutation segment"):
        check_encoding("smpso", "mixed", problem.mixed_spec)
    with pytest.raises(ConfigurationError, match="permutation segment"):
        vamos.optimize(problem, algorithm="smpso", max_evaluations=24, pop_size=12, seed=1, engine="numpy")


@pytest.mark.parametrize(("algorithm", "encoding"), PAIRS)
def test_the_algorithm_itself_rejects_the_problem_with_a_vamos_error(algorithm: str, encoding: str) -> None:
    # With a configuration of the caller, no builder runs: the check of the algorithm is the only one.
    from vamos.experiment.optimize import _build_algorithm_config

    problem, supported = _problem_for(algorithm, encoding), SUPPORTED_ENCODINGS[algorithm][0]
    config = _build_algorithm_config(algorithm, n_var=12, n_obj=2, encoding=supported, **population(algorithm, 12))
    with pytest.raises(ConfigurationError, match=f"the problem's encoding is '{encoding}'"):
        vamos.optimize(problem, algorithm=algorithm, algorithm_config=config, termination=("max_evaluations", 24), seed=1, engine="numpy")


@pytest.mark.parametrize("validate", [False, True], ids=["run", "validate-config"])
@pytest.mark.parametrize(("algorithm", "encoding"), PAIRS)
def test_the_command_line_rejects_the_problem_before_the_run(
    algorithm: str, encoding: str, validate: bool, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    monkeypatch.chdir(tmp_path)
    defaults = {"problem": PROBLEMS[encoding], "algorithm": algorithm, "max_evaluations": 200}
    (tmp_path / "config.json").write_text(json.dumps({"version": "1", "defaults": defaults}), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["vamos", "--config", "config.json", *(["--validate-config"] if validate else [])])

    with pytest.raises(SystemExit) as caught:
        main()

    assert caught.value.code == 2
    error = capsys.readouterr().err
    suggestion = "Use cro, whose reef takes every encoding" if algorithm == "crosl" else "nsgaii, moead or spea2"
    assert f"the problem's encoding is '{encoding}'" in error and suggestion in error
    assert [path.name for path in tmp_path.iterdir()] == ["config.json"]


def test_the_registry_and_the_problem_agree_on_what_each_algorithm_runs() -> None:
    # The command line decides with the registered encoding, an alias in some problems ("continuous"), and the
    # algorithm with that of the problem.
    checked = {"real": 0, "binary": 0, "integer": 0, "permutation": 0, "mixed": 0}
    for name, spec in get_problem_specs().items():
        try:
            problem = make_problem_selection(name).instantiate()
        except ImportError:  # MODAct needs its own package.
            continue
        encoding = normalize_encoding(getattr(problem, "encoding", "real"))
        checked[encoding] += 1
        for algorithm, supported in SUPPORTED_ENCODINGS.items():
            rejected = encoding_violation(algorithm, spec.encoding) is not None
            assert rejected == (encoding not in supported), (name, algorithm, spec.encoding)
    assert min(checked.values()) > 0 and checked["real"] > 300


@pytest.mark.parametrize("validate", [False, True], ids=["run", "validate-config"])
@pytest.mark.parametrize("algorithm", [name for name in sorted(SUPPORTED_ENCODINGS) if runs_on(name, n_obj=2, encoding="real")])
def test_the_command_line_runs_a_problem_registered_as_continuous(
    algorithm: str, validate: bool, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.chdir(tmp_path)
    defaults = {"problem": "rwa1", "algorithm": algorithm, "population_size": 6, "max_evaluations": 12, "engine": "numpy"}
    (tmp_path / "config.json").write_text(json.dumps({"version": "1", "defaults": defaults}), encoding="utf-8")
    options = ["--validate-config"] if validate else ["--output-root", "r"]
    monkeypatch.setattr(sys, "argv", ["vamos", "--config", "config.json", *options])

    if validate:
        with pytest.raises(SystemExit) as caught:
            main()
        assert caught.value.code == 0
    else:
        main()
        assert len(list(tmp_path.rglob("manifest.json"))) == 1


def test_the_algorithm_of_the_problem_block_is_the_one_checked(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)
    spec = {
        "version": "1",
        "defaults": {"problem": "tsp6", "algorithm": "gde3", "population_size": 6, "max_evaluations": 12, "engine": "numpy"},
        "problems": {"tsp6": {"algorithm": "nsgaii"}},
    }
    (tmp_path / "config.json").write_text(json.dumps(spec), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["vamos", "--config", "config.json", "--output-root", "r"])

    main()

    assert [path.parents[2].name for path in tmp_path.rglob("manifest.json")] == ["nsgaii"]


def test_a_set_of_problems_is_rejected_only_when_none_can_run(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    from vamos.foundation.problem import resolver

    def run(*names: str) -> tuple[object, str]:
        monkeypatch.setitem(resolver.PROBLEM_SET_PRESETS, "some", names)
        command = "vamos --problem-set some --algorithm gde3 --engine numpy --population-size 6 --max-evaluations 12"
        monkeypatch.setattr(sys, "argv", command.split())
        with pytest.raises(SystemExit) as caught:
            main()
        return caught.value.code, capsys.readouterr().err

    monkeypatch.chdir(tmp_path)
    code, error = run("tsp6", "zdt5")
    assert code == 2 and "the problem's encoding is 'permutation'" in error
    assert not list(tmp_path.iterdir())

    assert run("tsp6", "zdt1")[0] != 0
    assert [path.parents[3].name for path in tmp_path.rglob("manifest.json")] == ["ZDT1"]
