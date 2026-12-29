"""The operators of a config file reach the run as they are written, whatever block or option gives them.

The same operators given as command-line options, under ``defaults.<algorithm>`` or under
``problems.<name>.<algorithm>`` must build the same configuration, and an option must change only the
parameter that it names. Nothing runs: the test stops the command once its configuration is built.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import pytest

from vamos.experiment import execution
from vamos.experiment.cli.main import _run_standard_cli
from vamos.foundation.exceptions import ConfigurationError

# Algorithm name and the prefix of its operator options.
FLAGS = {"nsgaii": "nsgaii", "moead": "moead", "smsemoa": "smsemoa", "nsgaiii": "nsga3", "agemoea": "agemoea", "rvea": "rvea"}
SBX = {"method": "sbx", "prob": 0.7, "eta": 11.0}
PM = {"method": "polynomial", "prob": 0.2, "eta": 7.0}
_FIELDS = ("crossover", "mutation", "mutation_prob_factor", "repair", "aggregation", "selection")
Build = Callable[..., dict[str, Any]]


class _Built(BaseException):
    """Stops the command when the configuration of a run is built; ``algorithm: both`` would keep on after an ``Exception``."""


@pytest.fixture
def build(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Build:
    """Build the configuration of a command and return its operators, by name."""

    def _build(
        algorithm: str,
        *options: str,
        defaults: object = None,
        problem: object = None,
        on: str = "zdt1",
        selected: str | None = None,
    ) -> dict[str, Any]:
        found: list[dict[str, Any]] = []

        def built(request: Any, **_kwargs: Any) -> None:
            found.append(dict(request.algorithm_config.to_dict()))
            raise _Built

        monkeypatch.setattr(execution, "prepare_run", built)
        population = "21" if algorithm == "rvea" else "20"
        argv = [f"--algorithm={selected or algorithm}", f"--problem={on}", f"--population-size={population}", "--max-evaluations=100"]
        if algorithm == "rvea":
            argv.append("--n-obj=3")
        argv += [f"--output-root={tmp_path / 'results'}", "--engine=numpy", "--no-preflight", *options]
        spec: dict[str, Any] = {"version": "1"}
        if defaults is not None:
            spec["defaults"] = {algorithm: defaults}
        if problem is not None:
            spec["problems"] = {on: {algorithm: problem}}
        if len(spec) > 1:
            path = tmp_path / "spec.json"
            path.write_text(json.dumps(spec), encoding="utf-8")
            argv = [f"--config={path}", *argv]
        with pytest.raises(_Built):
            _run_standard_cli(argv)
        return {key: found[0].get(key) for key in _FIELDS}

    return _build


def _options(algorithm: str, block: Mapping[str, Mapping[str, object]]) -> list[str]:
    options = []
    for operator, fields in block.items():
        for name, value in fields.items():
            suffix = "" if name == "method" else f"-{name}"
            options.append(f"--{FLAGS[algorithm]}-{operator}{suffix}={value}")
    return options


def _problem(algorithm: str) -> str:
    return "dtlz2" if algorithm == "rvea" else "zdt1"


# Operators that have an option for each of their parameters.
WITH_OPTIONS = [
    *[(name, _problem(name), {"crossover": SBX, "mutation": PM}) for name in FLAGS],
    *[(name, _problem(name), {"mutation": {"method": "polynomial", "prob": 0.3}}) for name in FLAGS],
    *[(name, _problem(name), {"mutation": {"method": "polynomial", "prob": "2/n"}}) for name in FLAGS],
    *[(name, _problem(name), {"mutation": {"method": "polynomial", "prob": 1}}) for name in FLAGS],
    ("nsgaii", "zdt1", {"mutation": {"method": "non_uniform", "prob": 0.1, "perturbation": 0.4}}),
    ("nsgaii", "tsp6", {"crossover": {"method": "ox", "prob": 0.6}, "mutation": {"method": "swap", "prob": 0.4}}),
    *[
        (
            name,
            "bin_knapsack",
            {"crossover": {"method": "uniform", "prob": 0.6}, "mutation": {"method": "bitflip", "prob": 0.1}},
        )
        for name in ("moead", "smsemoa", "nsgaiii")
    ],
    *[
        (
            name,
            "int_alloc",
            {"crossover": {"method": "uniform", "prob": 0.6}, "mutation": {"method": "reset", "prob": 0.1}},
        )
        for name in ("moead", "smsemoa", "nsgaiii")
    ],
]

# Operators with a parameter, or a name, that no option gives.
WITHOUT_OPTIONS = [
    ("moead", "zdt1", {"crossover": {"method": "de", "f": 0.7, "cr": 0.4}}),
    ("moead", "zdt1", {"crossover": {"method": "de", "f": 0.7}}),
    ("moead", "int_alloc", {"mutation": {"method": "creep", "prob": 0.2, "step": 3}}),
    ("nsgaii", "zdt1", {"crossover": {"method": "pcx", "sigma_eta": 0.3, "sigma_zeta": 0.2}}),
    *[(name, _problem(name), {"mutation": {"method": "gaussian", "prob": 0.2, "sigma": 0.3}}) for name in FLAGS],
    ("nsgaii", "zdt1", {"crossover": ["sbx", {"prob": 0.7, "eta": 11.0}], "mutation": ["pm", {"prob": 0.2, "eta": 7.0}]}),
    ("nsgaii", "zdt1", {"mutation": ["gaussian", {"prob": 0.2, "sigma": 0.3}]}),
    ("nsgaii", "zdt1", {"crossover": {"name": "sbx", "eta": 5.0}, "mutation": "gaussian"}),
    ("nsgaii", "zdt1", {"crossover": {"method": "sbx", "prob": None, "eta": 5.0}}),
]


@pytest.mark.parametrize(("algorithm", "on", "block"), WITH_OPTIONS)
def test_options_defaults_and_problem_blocks_build_the_same_operators(
    build: Build, algorithm: str, on: str, block: dict[str, dict[str, object]]
) -> None:
    from_options = build(algorithm, *_options(algorithm, block), on=on)
    assert build(algorithm, defaults=block, on=on) == from_options
    assert build(algorithm, problem=block, on=on) == from_options


@pytest.mark.parametrize(("algorithm", "on", "block"), WITHOUT_OPTIONS)
def test_defaults_and_problem_blocks_build_the_same_operators(build: Build, algorithm: str, on: str, block: dict[str, object]) -> None:
    assert build(algorithm, defaults=block, on=on) == build(algorithm, problem=block, on=on)


def test_the_parameters_of_a_defaults_block_are_those_written(build: Build) -> None:
    """The values themselves, so that the comparisons above cannot agree on a wrong one."""
    operators = build("moead", defaults={"crossover": {"method": "de", "f": 0.7, "cr": 0.4}, "mutation": {**PM, "prob": 0.3}})
    assert operators["crossover"] == ("de", {"f": 0.7, "cr": 0.4})
    assert operators["mutation"] == ("polynomial", {"prob": 0.3, "eta": 7.0})


def test_algorithm_both_runs_the_operators_of_the_defaults_block(build: Build) -> None:
    operators = build("nsgaii", defaults={"crossover": SBX, "mutation": {**PM, "prob": 0.3}}, selected="both")
    assert operators["crossover"] == ("sbx", {"prob": 0.7, "eta": 11.0})
    assert operators["mutation"] == ("polynomial", {"prob": 0.3, "eta": 7.0})


@pytest.mark.parametrize("algorithm", list(FLAGS))
def test_an_option_changes_only_the_parameter_it_names(build: Build, algorithm: str) -> None:
    flag, on = FLAGS[algorithm], _problem(algorithm)
    block = {"crossover": SBX, "mutation": {**PM, "prob": 0.3}}
    written = build(algorithm, defaults=block, on=on)

    changed = build(algorithm, f"--{flag}-mutation-eta=33", defaults=block, on=on)
    assert changed == {**written, "mutation": ("polynomial", {"prob": 0.3, "eta": 33.0})}
    # Naming the operator that the block already has keeps its parameters too.
    changed = build(algorithm, f"--{flag}-crossover=sbx", f"--{flag}-crossover-prob=0.5", defaults=block, on=on)
    assert changed == {**written, "crossover": ("sbx", {"prob": 0.5, "eta": 11.0})}


@pytest.mark.parametrize("algorithm", list(FLAGS))
@pytest.mark.parametrize(
    "written",
    [
        {"mutation": {"method": "polynomial", "eta": 7.0, "prob_factor": 2.0}},
        {"mutation": ["polynomial", {"eta": 7.0, "mutation_prob_factor": 2.0}]},
        {"mutation": PM, "mutation_prob_factor": 2.0},
    ],
    ids=["prob_factor", "alias", "field"],
)
def test_a_mutation_probability_option_replaces_the_factor_of_the_block(build: Build, algorithm: str, written: dict[str, Any]) -> None:
    """A factor sets the probability after ``prob``, so one left next to the option would undo it."""
    option = f"--{FLAGS[algorithm]}-mutation-prob=0.5"
    operators = build(algorithm, option, defaults=written, on=_problem(algorithm))
    assert operators["mutation"] == ("polynomial", {"prob": 0.5, "eta": 7.0})
    assert operators["mutation_prob_factor"] is None


def test_other_options_keep_the_factor_of_the_block(build: Build) -> None:
    operators = build("nsgaii", "--nsgaii-mutation-eta=30", defaults={"mutation": {"method": "polynomial", "prob_factor": 2.0}})
    assert operators["mutation"][1].items() >= {"prob_factor": 2.0, "eta": 30.0}.items()
    block = {"mutation": {"method": "polynomial"}, "mutation_prob_factor": 2.0}
    operators = build("nsgaii", "--nsgaii-mutation-eta=30", defaults=block)
    assert operators["mutation_prob_factor"] == 2.0


def test_an_option_of_one_operator_leaves_the_others_as_written(build: Build) -> None:
    block = {"crossover": {"method": "de", "f": 0.7, "cr": 0.4}, "mutation": {"method": "gaussian", "prob": 0.2, "sigma": 0.3}}
    operators = build("moead", "--moead-mutation-prob=0.5", defaults=block)
    assert operators["crossover"] == ("de", {"f": 0.7, "cr": 0.4})
    assert operators["mutation"] == ("gaussian", {"prob": 0.5, "sigma": 0.3})


def test_an_option_that_names_another_operator_starts_from_its_own_defaults(build: Build) -> None:
    block = {"crossover": SBX, "mutation": {"method": "polynomial", "prob": 0.3, "eta": 7.0}}
    operators = build("nsgaii", "--nsgaii-crossover=blx_alpha", "--nsgaii-mutation=non_uniform", defaults=block)
    alone = build("nsgaii", "--nsgaii-crossover=blx_alpha", "--nsgaii-mutation=non_uniform")
    assert operators == alone
    # A parameter given with it counts, even when it repeats the value of the block.
    operators = build("nsgaii", "--nsgaii-crossover=blx_alpha", "--nsgaii-crossover-prob=0.7", defaults=block)
    assert operators["crossover"] == ("blx_alpha", {"prob": 0.7})


@pytest.mark.parametrize("algorithm", list(FLAGS))
def test_only_the_parameters_given_with_another_operator_apply_to_it(build: Build, algorithm: str) -> None:
    """``eta`` applies although it repeats the value of the file; the probability of the file does not."""
    flag, on = FLAGS[algorithm], _problem(algorithm)
    options = [f"--{flag}-mutation=polynomial", f"--{flag}-mutation-eta=7"]
    block = {"mutation": {"method": "linked_polynomial", "prob": 0.3, "eta": 7.0}}
    operators = build(algorithm, *options, defaults=block, on=on)
    assert operators == build(algorithm, *options, on=on)
    assert operators["mutation"][1]["eta"] == 7.0


def test_an_option_that_repeats_the_operator_under_another_name_keeps_its_parameters(build: Build) -> None:
    block = {"crossover": {"method": "cycle", "prob": 0.6}, "mutation": {"method": "swap", "prob": 0.4}}
    operators = build("nsgaii", "--nsgaii-crossover=cx", defaults=block, on="tsp6")
    assert operators["crossover"] == ("cx", {"prob": 0.6})
    block = {"mutation": {"method": "pm", "prob": 0.3, "eta": 7.0}}
    assert build("nsgaii", "--nsgaii-mutation=polynomial", defaults=block)["mutation"] == ("polynomial", {"prob": 0.3, "eta": 7.0})


def test_an_option_completes_an_operator_that_the_config_gives_by_name(build: Build) -> None:
    for written in ("sbx", {"name": "sbx"}, ["sbx", {}]):
        assert build("nsgaii", "--nsgaii-crossover-eta=5", defaults={"crossover": written})["crossover"] == (
            "sbx",
            {"prob": 0.9, "eta": 5.0},
        )


def test_an_aggregation_option_replaces_the_one_of_the_block_unless_it_is_the_same(build: Build) -> None:
    block = {"aggregation": {"method": "pbi", "theta": 3.0}}
    assert build("moead", defaults=block)["aggregation"] == ("pbi", {"theta": 3.0})
    assert build("moead", "--moead-aggregation=pbi", defaults=block)["aggregation"] == ("pbi", {"theta": 3.0})
    alone = build("moead", "--moead-aggregation=weighted_sum")["aggregation"]
    assert build("moead", "--moead-aggregation=weighted_sum", defaults=block)["aggregation"] == alone


def _error(capsys: pytest.CaptureFixture[str], tmp_path: Path, defaults: object, algorithm: str = "nsgaii") -> str:
    path = tmp_path / "spec.json"
    path.write_text(json.dumps({"version": "1", "defaults": {"algorithm": algorithm, algorithm: defaults}}), encoding="utf-8")
    with pytest.raises(SystemExit) as stopped:
        _run_standard_cli([f"--config={path}", "--problem=zdt1", "--validate-config"])
    assert stopped.value.code == 2
    return capsys.readouterr().err


@pytest.mark.parametrize("algorithm", list(FLAGS))
def test_an_impossible_mutation_probability_names_its_config_key(
    capsys: pytest.CaptureFixture[str], tmp_path: Path, algorithm: str
) -> None:
    error = _error(capsys, tmp_path, {"mutation": {"method": "polynomial", "prob": 3.0}}, algorithm)
    assert "must be within [0, 1]" in error
    assert f"defaults.{algorithm}.mutation.prob" in error


@pytest.mark.parametrize("operator", [["sbx", 3], ["sbx"], [3, {}]])
def test_a_malformed_operator_list_is_a_usage_error(capsys: pytest.CaptureFixture[str], tmp_path: Path, operator: object) -> None:
    assert "defaults.nsgaii.crossover" in _error(capsys, tmp_path, {"crossover": operator})


def test_a_repair_option_replaces_the_one_of_the_block(build: Build) -> None:
    alone = build("nsgaii", "--nsgaii-repair=round")["repair"]
    for block in ({"crossover": SBX}, {"repair": "reflect"}, {"repair": {"method": "reflect"}}):
        assert build("nsgaii", "--nsgaii-repair=round", defaults=block)["repair"] == alone
    assert alone != build("nsgaii")["repair"]
    assert build("nsgaii", defaults={"repair": {"method": "reflect"}})["repair"][0] == "reflect"


def test_the_repair_option_does_not_offer_none(build: Build, capsys: pytest.CaptureFixture[str]) -> None:
    """VAMOS 1.6.0 offered it "to disable" the repair, and the run always failed."""
    with pytest.raises(SystemExit) as stopped:
        build("nsgaii", "--nsgaii-repair=none")
    assert stopped.value.code == 2
    assert "argument --nsgaii-repair: invalid choice: 'none'" in capsys.readouterr().err

    with pytest.raises(SystemExit):
        _run_standard_cli(["--help"])
    usage = " ".join(capsys.readouterr().out.split())
    assert "Repair strategy for NSGA-II" in usage
    assert "'none' to disable" not in usage


@pytest.mark.parametrize("algorithm", ["nsgaii", "moead"])
@pytest.mark.parametrize("repair", ["none", {"method": "none"}])
def test_a_config_file_cannot_turn_the_repair_off(build: Build, algorithm: str, repair: object) -> None:
    with pytest.raises(ConfigurationError, match=r"repair 'none' for real encoding: .* cannot be turned off\..* clip, .*reflect"):
        build(algorithm, defaults={"repair": repair})
