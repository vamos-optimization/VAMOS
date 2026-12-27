"""An option of the command line wins over the config file, also over a ``problems.<name>`` block."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from vamos.experiment.cli.main import _build_runtime_config, _run_standard_cli
from vamos.experiment.cli.orchestration import _effective_run
from vamos.experiment.cli.parser import parse_args
from vamos.foundation.core.experiment_config import ExperimentConfig
from vamos.foundation.problem.resolver import resolve_problem_selections

SBX = {"method": "sbx", "prob": 0.7, "eta": 11.0}
PM = {"method": "polynomial", "prob": 0.2, "eta": 7.0}


def _effective(tmp_path: Path, block: dict[str, Any], *options: str, defaults: dict[str, Any] | None = None) -> tuple[Any, Any, Any]:
    """The selection, configuration and arguments that ``zdt1`` runs with."""
    path = tmp_path / "spec.json"
    path.write_text(json.dumps({"version": "1", "defaults": defaults or {}, "problems": {"ZDT1": block}}), encoding="utf-8")
    default = ExperimentConfig()
    args = parse_args(default, [f"--config={path}", "--problem=zdt1", *options])
    config = _build_runtime_config(args=args, default_config=default)
    (selection,) = resolve_problem_selections(args)
    return _effective_run(args, config, selection, args.problem_overrides)[:3]


# Option, its value, what the problem block says, and where the run reads it: 0 selection, 1 configuration, 2 arguments.
_SETTINGS = [
    ("algorithm", "moead", "nsgaii", 2),
    ("engine", "numpy", "numba", 2),
    ("population_size", 30, 40, 1),
    ("offspring_population_size", 12, 14, 1),
    ("max_evaluations", 300, 400, 1),
    ("seed", 3, 7, 1),
    ("n_var", 12, 8, 0),
    ("output_root", "here", "there", 1),
    ("eval_strategy", "serial", "multiprocessing", 1),
    ("n_workers", 2, 3, 1),
    ("dask_address", "tcp://a:1", "tcp://b:1", 2),
    ("selection_pressure", 3, 4, 2),
    ("live_viz_interval", 6, 7, 1),
    ("live_viz_max_points", 60, 70, 1),
    ("hv_threshold", 0.5, 0.6, 2),
]


@pytest.mark.parametrize(("key", "option", "written", "where"), _SETTINGS, ids=[setting[0] for setting in _SETTINGS])
def test_an_option_wins_over_the_problem_block(key: str, option: Any, written: Any, where: int, tmp_path: Path) -> None:
    flag = f"--{key.replace('_', '-')}={option}"
    assert getattr(_effective(tmp_path, {key: written})[where], key) == written
    assert getattr(_effective(tmp_path, {key: written}, flag)[where], key) == option
    # Also when the option repeats the value that the defaults have.
    assert getattr(_effective(tmp_path, {key: written}, flag, defaults={key: option})[where], key) == option


def test_the_block_keeps_what_the_command_line_does_not_give(tmp_path: Path) -> None:
    block = {"population_size": 40, "max_evaluations": 400, "seed": 7, "algorithm": "spea2"}
    _, config, args = _effective(tmp_path, block, "--seed=3", defaults={"population_size": 50, "seed": 5})
    assert (config.population_size, config.max_evaluations, config.seed, args.algorithm) == (40, 400, 3, "spea2")
    assert args.cli_request["seed"] == 3


def test_the_archive_options_win_one_by_one(tmp_path: Path) -> None:
    block = {"external_archive_size": 25, "external_archive_pruning": "knn"}
    archive = _effective(tmp_path, block, "--external-archive-size=35")[2].external_archive
    assert (archive.capacity, archive.pruning) == (35, "knn")
    archive = _effective(tmp_path, block, "--external-archive-pruning=maxmin")[2].external_archive
    assert (archive.capacity, archive.pruning) == (25, "maxmin")


@pytest.mark.parametrize("defaults", [{}, {"nsgaii": {"crossover": {"method": "blx_alpha", "alpha": 0.3}, "mutation": PM}}])
@pytest.mark.parametrize(
    ("options", "crossover"),
    [
        ((), SBX),
        (("--nsgaii-crossover-eta=33",), {**SBX, "eta": 33.0}),
        (("--nsgaii-crossover=sbx",), SBX),
        (("--nsgaii-crossover=sbx", "--nsgaii-crossover-prob=0.4"), {**SBX, "prob": 0.4}),
        (("--nsgaii-mutation-eta=33",), SBX),
    ],
    ids=["none", "eta", "same-name", "same-name-prob", "another-operator-field"],
)
def test_an_operator_option_changes_only_what_it_names(
    options: tuple[str, ...], crossover: dict[str, Any], defaults: dict[str, Any], tmp_path: Path
) -> None:
    args = _effective(tmp_path, {"nsgaii": {"crossover": SBX, "mutation": PM}}, *options, defaults=defaults)[2]
    assert args.nsgaii_variation["crossover"] == crossover
    assert args.nsgaii_variation["mutation"] == ({**PM, "eta": 33.0} if "--nsgaii-mutation-eta=33" in options else PM)


def test_an_option_that_names_another_operator_discards_the_one_of_the_block(tmp_path: Path) -> None:
    block = {"nsgaii": {"crossover": SBX, "mutation": PM}}
    option = "--nsgaii-crossover=blx_alpha"
    assert _effective(tmp_path, block, option)[2].nsgaii_variation["crossover"] == {"method": "blx_alpha"}
    # The operator of the defaults keeps its parameters, as without the block.
    defaults = {"nsgaii": {"crossover": {"method": "blx_alpha", "alpha": 0.3}}}
    variation = _effective(tmp_path, block, option, defaults=defaults)[2].nsgaii_variation
    assert variation == {"crossover": {"method": "blx_alpha", "alpha": 0.3}, "mutation": PM}


@pytest.mark.parametrize("field", ["prob_factor", "mutation_prob_factor"])
def test_a_mutation_probability_option_replaces_the_factor_of_the_block(field: str, tmp_path: Path) -> None:
    mutation = {"method": "polynomial", "eta": 7.0}
    block = {"mutation": {**mutation, field: 2.0}, "mutation_prob_factor": 3.0}
    args = _effective(tmp_path, {"nsgaii": block, "moead": block}, "--nsgaii-mutation-prob=0.5")[2]
    assert args.nsgaii_variation == {"mutation": {**mutation, "prob": 0.5}}
    assert args.moead_variation == block
    # Another option leaves the factors in place.
    args = _effective(tmp_path, {"nsgaii": block}, "--nsgaii-mutation-eta=30")[2]
    assert args.nsgaii_variation == {**block, "mutation": {**block["mutation"], "eta": 30.0}}


def test_the_options_of_an_algorithm_leave_the_blocks_of_the_others(tmp_path: Path) -> None:
    block = {
        "nsgaii": {"crossover": SBX},
        "moead": {"crossover": SBX, "neighbor_size": 7, "aggregation": "pbi"},
        "spea2": {"crossover": SBX},
    }
    args = _effective(tmp_path, block, "--moead-crossover-eta=33", "--moead-aggregation=tchebycheff")[2]
    assert args.nsgaii_variation == {"crossover": SBX}
    assert args.spea2_variation == {"crossover": SBX}
    assert args.moead_variation == {"crossover": {**SBX, "eta": 33.0}, "neighbor_size": 7, "aggregation": "tchebycheff"}


def test_operators_without_an_option_stay_as_written(tmp_path: Path) -> None:
    block = {"crossover": ["sbx", {"prob": 0.7}], "repair": "clip"}
    args = _effective(tmp_path, {"nsgaii": block}, "--seed=3", "--nsgaii-mutation=polynomial")[2]
    assert args.nsgaii_variation == {**block, "mutation": {"method": "polynomial"}}


def test_the_run_is_the_one_of_the_command_line(tmp_path: Path) -> None:
    path = tmp_path / "spec.json"
    block = {"algorithm": "spea2", "population_size": 10, "max_evaluations": 40, "seed": 7}
    path.write_text(json.dumps({"version": "1", "problems": {"zdt1": block}}), encoding="utf-8")
    options = ["--algorithm=nsgaii", "--population-size=20", "--engine=numpy", f"--output-root={tmp_path / 'out'}"]
    for seed in (1, 2):
        _run_standard_cli([f"--config={path}", "--problem=zdt1", f"--seed={seed}", *options])

    manifests = [json.loads(file.read_text(encoding="utf-8")) for file in sorted((tmp_path / "out").rglob("manifest.json"))]
    assert [manifest["resolved_spec"]["seed"] for manifest in manifests] == [1, 2]
    for manifest in manifests:
        assert manifest["resolved_spec"]["algorithm"]["component_id"] == "vamos.algorithm:nsgaii@1"
        assert manifest["outcome"]["evaluations"] == 40
        assert manifest["requested_spec"]["config_file"]["problems"] == {"zdt1": block}
