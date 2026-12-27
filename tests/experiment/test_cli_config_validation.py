import json
import sys
from pathlib import Path

import pytest

import vamos
from vamos.foundation.exceptions import VAMOSError


def test_cli_validate_config_exits_cleanly(monkeypatch, tmp_path):
    config_file = tmp_path / "spec.json"
    config_file.write_text(
        json.dumps(
            {
                "version": "1",
                "defaults": {
                    "algorithm": "nsgaii",
                    "engine": "numpy",
                    "population_size": 10,
                    "max_evaluations": 30,
                },
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setattr(sys, "argv", ["prog", "--config", str(config_file), "--validate-config"])
    from vamos.experiment.cli.main import main

    with pytest.raises(SystemExit) as excinfo:
        main()
    assert excinfo.value.code == 0


def test_cli_config_requires_version(monkeypatch, tmp_path):
    config_file = tmp_path / "spec.json"
    config_file.write_text(
        json.dumps(
            {
                "defaults": {
                    "algorithm": "nsgaii",
                    "engine": "numpy",
                    "population_size": 10,
                    "max_evaluations": 30,
                },
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setattr(sys, "argv", ["prog", "--config", str(config_file)])
    from vamos.experiment.cli.main import main

    with pytest.raises(SystemExit) as excinfo:
        main()
    assert excinfo.value.code == 2


def test_cli_vamos_error_barrier_suppresses_traceback(monkeypatch, capsys):
    from vamos.experiment.cli import main as cli_main

    def boom(argv=None):  # noqa: ANN001
        raise VAMOSError("bad config", suggestion="fix it")

    monkeypatch.setattr(sys, "argv", ["prog"])
    monkeypatch.setattr(cli_main, "_dispatch_subcommand", lambda argv: False)
    monkeypatch.setattr(cli_main, "_config_only_path", lambda argv: None)
    monkeypatch.setattr(cli_main, "_run_standard_cli", boom)

    with pytest.raises(SystemExit) as excinfo:
        cli_main.main()

    captured = capsys.readouterr()
    assert excinfo.value.code == 2
    assert "Error: bad config" in captured.err
    assert "Suggestion: fix it" in captured.err
    assert "Traceback" not in captured.err


def test_cli_traceback_flag_preserves_vamos_error(monkeypatch):
    from vamos.experiment.cli import main as cli_main

    def boom(argv=None):  # noqa: ANN001
        raise VAMOSError("bad config")

    monkeypatch.setattr(sys, "argv", ["prog", "--traceback"])
    monkeypatch.setattr(cli_main, "_dispatch_subcommand", lambda argv: False)
    monkeypatch.setattr(cli_main, "_config_only_path", lambda argv: None)
    monkeypatch.setattr(cli_main, "_run_standard_cli", boom)

    with pytest.raises(VAMOSError):
        cli_main.main()


# Algorithm name and the prefix of its variation flags (NSGA-III's flags are spelled --nsga3-*).
_VARIATION_FLAG_PREFIXES = [
    ("nsgaii", "nsgaii"),
    ("moead", "moead"),
    ("smsemoa", "smsemoa"),
    ("nsgaiii", "nsga3"),
    ("agemoea", "agemoea"),
    ("rvea", "rvea"),
]


def _parse(monkeypatch, *argv):
    from vamos.experiment import cli
    from vamos.foundation.core.experiment_config import ExperimentConfig

    monkeypatch.setattr(sys, "argv", ["prog", *argv])
    return cli.parse_args(ExperimentConfig())


def _run_and_load(monkeypatch, tmp_path, *argv):
    import vamos
    from vamos.experiment.cli.main import main

    output_root = tmp_path / "results"
    base = ["prog", "--problem", "zdt1", "--engine", "numpy", "--population-size", "13", "--max-evaluations", "26", "--seed", "1"]
    monkeypatch.setattr(sys, "argv", [*base, "--output-root", str(output_root), *argv])
    main()
    return vamos.load_run(next(output_root.rglob("manifest.json")).parent)


def _usage_error(monkeypatch, capsys, *argv):
    with pytest.raises(SystemExit) as excinfo:
        _parse(monkeypatch, *argv)
    err = capsys.readouterr().err
    assert excinfo.value.code == 2, err
    assert "Traceback" not in err
    return err


@pytest.mark.parametrize(("algorithm", "flag"), _VARIATION_FLAG_PREFIXES)
def test_nsga3_variation_options_reach_resolved_spec(monkeypatch, tmp_path, algorithm, flag):
    stored = _run_and_load(
        monkeypatch,
        tmp_path,
        *("--algorithm", algorithm, f"--{flag}-crossover", "sbx", f"--{flag}-crossover-prob", "0.5", f"--{flag}-crossover-eta", "5"),
        *(f"--{flag}-mutation", "polynomial", f"--{flag}-mutation-eta", "7"),
    )

    operators = stored.manifest.resolved_spec["operators"]
    assert dict(operators["crossover"]["config"]) == {"prob": 0.5, "eta": 5.0}
    assert operators["mutation"]["config"]["eta"] == 7.0


def test_nsga3_config_defaults_reach_resolved_spec(monkeypatch, tmp_path):
    config_path = tmp_path / "spec.json"
    config_path.write_text(
        json.dumps(
            {
                "version": "1",
                "defaults": {
                    "algorithm": "nsgaiii",
                    "nsgaiii": {"crossover": {"method": "sbx", "prob": 0.5, "eta": 5}, "mutation": {"method": "polynomial", "eta": 7}},
                },
            }
        ),
        encoding="utf-8",
    )

    stored = _run_and_load(monkeypatch, tmp_path, "--config", str(config_path))

    operators = stored.manifest.resolved_spec["operators"]
    assert dict(operators["crossover"]["config"]) == {"prob": 0.5, "eta": 5.0}
    assert operators["mutation"]["config"]["eta"] == 7.0


def test_nsga3_probability_is_range_checked(monkeypatch, capsys):
    err = _usage_error(monkeypatch, capsys, "--algorithm", "nsgaiii", "--nsga3-crossover", "sbx", "--nsga3-crossover-prob", "7")
    assert "--nsga3-crossover-prob must be within [0, 1]" in err


def _run_error(monkeypatch, capsys, tmp_path, *argv):
    """Run the CLI and return stderr of a configuration error that stopped it before any run."""
    from vamos.experiment.cli.main import main

    output_root = tmp_path / "results"
    base = ["prog", "--problem", "zdt1", "--engine", "numpy", "--population-size", "13", "--max-evaluations", "26"]
    monkeypatch.setattr(sys, "argv", [*base, "--output-root", str(output_root), *argv])
    with pytest.raises(SystemExit) as excinfo:
        main()
    err = capsys.readouterr().err
    assert excinfo.value.code == 2, err
    assert "Traceback" not in err
    assert not output_root.exists()
    return err


@pytest.mark.parametrize(("algorithm", "flag"), _VARIATION_FLAG_PREFIXES)
def test_partial_operator_option_is_completed_or_rejected(monkeypatch, capsys, tmp_path, algorithm, flag):
    err = _run_error(monkeypatch, capsys, tmp_path, "--algorithm", algorithm, f"--{flag}-crossover-prob", "0.5")
    assert f"--{flag}-crossover-prob" in err
    assert f"--{flag}-crossover " in err


def test_problem_operator_override_completes_an_unnamed_cli_operator(monkeypatch, tmp_path):
    spec = {"problems": {"zdt1": {"nsgaii": {"crossover": {"method": "sbx", "prob": 0.8}}}}}
    config = tmp_path / "spec.json"
    config.write_text(json.dumps({"version": "1", **spec}), encoding="utf-8")

    stored = _run_and_load(monkeypatch, tmp_path, "--config", str(config), "--algorithm", "nsgaii", "--nsgaii-crossover-prob", "0.5")

    assert stored.manifest.resolved_spec["operators"]["crossover"]["component_id"] == "vamos.operator:sbx@1"
    assert stored.manifest.resolved_spec["operators"]["crossover"]["config"]["prob"] == 0.5


def test_genealogy_is_checked_against_each_problems_algorithm(monkeypatch, capsys, tmp_path):
    spec = {"defaults": {"algorithm": "agemoea", "track_genealogy": True}, "problems": {"zdt1": {"algorithm": "nsgaii"}}}
    config = tmp_path / "spec.json"
    config.write_text(json.dumps({"version": "1", **spec}), encoding="utf-8")

    stored = _run_and_load(monkeypatch, tmp_path, "--config", str(config))
    assert stored.result.F is not None

    # AGE-MOEA records no genealogy, so the run would ignore the request.
    err = _run_error(monkeypatch, capsys, tmp_path / "other", "--algorithm", "agemoea", "--track-genealogy")
    assert "track_genealogy" in err and "agemoea" in err


@pytest.mark.parametrize("algorithm", ["moead", "smsemoa", "nsgaiii", "spea2", "ibea", "smpso"])
def test_cli_genealogy_runs_with_every_tracking_algorithm(monkeypatch, tmp_path, algorithm):
    # VAMOS 1.1.0 accepted --track-genealogy only with NSGA-II.
    stored = _run_and_load(monkeypatch, tmp_path, "--algorithm", algorithm, "--track-genealogy")

    assert stored.manifest["outcome"]["metrics"]["genealogy"]


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        (("--seed", "-1"), "--seed"),
        (("--n-var", "0"), "--n-var"),
        (("--problem", "zdt1", "--n-obj", "3"), "fixed number of objectives"),
        (("--problem", "re21", "--n-var", "10"), "fixed number of variables"),
        (("--problem", "mw1", "--n-obj", "3"), "fixed number of objectives"),
    ],
)
def test_invalid_cli_inputs_exit_with_usage_error(monkeypatch, capsys, argv, message):
    err = _usage_error(monkeypatch, capsys, *argv)
    assert message in err


def test_options_of_other_algorithms_warn(monkeypatch, caplog):
    caplog.set_level("WARNING")

    _parse(monkeypatch, "--algorithm", "smsemoa", "--nsga3-crossover", "sbx", "--external-archive-size", "10")

    messages = " ".join(record.getMessage() for record in caplog.records)
    assert "--nsga3-crossover" in messages
    assert "--external-archive-size" in messages


@pytest.mark.parametrize("algorithm", ["nsgaii", "spea2", "smpso"])
def test_external_archive_size_does_not_warn_for_archive_algorithms(monkeypatch, caplog, algorithm):
    caplog.set_level("WARNING")

    _parse(monkeypatch, "--algorithm", algorithm, "--external-archive-size", "10")

    assert "--external-archive-size" not in " ".join(record.getMessage() for record in caplog.records)


def test_config_blocks_of_other_algorithms_do_not_warn(monkeypatch, tmp_path, caplog):
    # A config may carry blocks for several algorithms; only flags given on the command line are "ignored".
    config_path = tmp_path / "spec.json"
    config_path.write_text(
        json.dumps(
            {"version": "1", "defaults": {"algorithm": "nsgaii", "moead": {"crossover": {"method": "sbx", "prob": 1.0, "eta": 20}}}}
        ),
        encoding="utf-8",
    )
    caplog.set_level("WARNING")

    _parse(monkeypatch, "--config", str(config_path))

    assert "Ignoring" not in " ".join(record.getMessage() for record in caplog.records)


def _write_spec(tmp_path, spec):
    config_file = tmp_path / "spec.json"
    config_file.write_text(json.dumps({"version": "1", **spec}), encoding="utf-8")
    return config_file


def test_selection_pressure_is_checked_against_each_problems_own_population(monkeypatch, tmp_path):
    from vamos.experiment.cli.main import main

    defaults = {"algorithm": "nsgaii", "engine": "numpy", "population_size": 20, "selection_pressure": 50, "max_evaluations": 200}
    spec = {"defaults": {**defaults, "output_root": str(tmp_path / "results")}, "problems": {"zdt1": {"population_size": 100}}}
    monkeypatch.setattr(sys, "argv", ["prog", "--config", str(_write_spec(tmp_path, spec)), "--problem", "zdt1"])

    main()

    assert list((tmp_path / "results").rglob("manifest.json"))


def test_selection_pressure_above_a_problems_population_stops_before_any_run(monkeypatch, tmp_path, capsys):
    from vamos.experiment.cli.main import main

    output_root = tmp_path / "results"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "prog",
            "--problem",
            "zdt1",
            "--population-size",
            "20",
            "--max-evaluations",
            "40",
            "--selection-pressure",
            "50",
            "--output-root",
            str(output_root),
        ],
    )

    with pytest.raises(SystemExit) as excinfo:
        main()

    err = capsys.readouterr().err
    assert excinfo.value.code == 2, err
    assert "selection_pressure (50) cannot exceed population_size (20)" in err
    assert "Traceback" not in err
    assert not output_root.exists()


def test_selection_pressure_does_not_size_the_parents_of_nsgaiii(monkeypatch, tmp_path):
    # VAMOS 1.5.0: NSGA-III draws its parents at random, so the pressure is neither used nor checked.
    from vamos.experiment.cli.main import main

    defaults = {"algorithm": "nsgaiii", "engine": "numpy", "population_size": 20, "selection_pressure": 50, "max_evaluations": 40}
    spec = {"defaults": {**defaults, "output_root": str(tmp_path / "results")}}
    monkeypatch.setattr(sys, "argv", ["prog", "--config", str(_write_spec(tmp_path, spec)), "--problem", "zdt1"])

    main()

    (manifest,) = (tmp_path / "results").rglob("manifest.json")
    selection = json.loads(manifest.read_text(encoding="utf-8"))["resolved_spec"]["operators"]["selection"]
    assert selection["component_id"].startswith("vamos.operator:random@")


def test_problem_operator_named_with_name_key_completes_an_unnamed_cli_operator(monkeypatch, tmp_path):
    spec = {"problems": {"zdt1": {"nsgaii": {"crossover": {"name": "sbx", "prob": 0.8}}}}}
    config = tmp_path / "spec.json"
    config.write_text(json.dumps({"version": "1", **spec}), encoding="utf-8")

    stored = _run_and_load(monkeypatch, tmp_path, "--config", str(config), "--algorithm", "nsgaii", "--nsgaii-crossover-prob", "0.5")

    assert stored.manifest.resolved_spec["operators"]["crossover"]["component_id"] == "vamos.operator:sbx@1"
    assert stored.manifest.resolved_spec["operators"]["crossover"]["config"]["prob"] == 0.5


def test_explicit_selection_operator_replaces_the_pressure_check(monkeypatch, tmp_path):
    from vamos.experiment.cli.main import main

    defaults = {"algorithm": "nsgaii", "engine": "numpy", "population_size": 20, "selection_pressure": 50, "max_evaluations": 40}
    spec = {
        "defaults": {**defaults, "output_root": str(tmp_path / "results")},
        "problems": {"zdt1": {"nsgaii": {"selection": {"method": "tournament", "size": 2}}}},
    }
    config = tmp_path / "spec.json"
    config.write_text(json.dumps({"version": "1", **spec}), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["prog", "--config", str(config), "--problem", "zdt1"])

    main()

    assert list((tmp_path / "results").rglob("manifest.json"))


_YAML_ALGORITHM_FIELDS = [
    ("moead", {"neighbor_size": 7, "delta": 0.5, "replace_limit": 5, "batch_size": 2}),
    ("nsgaiii", {"reference_directions": {"divisions": 6}, "enforce_ref_dirs": False}),
    ("smsemoa", {"eliminate_duplicates": True, "reference_point": {"vector": None, "offset": 2.0, "adaptive": True}}),
    ("smpso", {"archive_size": 7}),
    ("nsgaii", {"result_mode": "non_dominated", "live_callback_mode": "population"}),
    ("spea2", {"constraint_mode": "none", "mutation_prob_factor": 2.0}),
    ("ibea", {"constraint_mode": "none", "result_mode": "population"}),
    ("agemoea", {"constraint_mode": "none"}),
    ("rvea", {"mutation_prob_factor": 2.0}),
]


@pytest.mark.parametrize(("algorithm", "fields"), _YAML_ALGORITHM_FIELDS, ids=[case[0] for case in _YAML_ALGORITHM_FIELDS])
def test_cli_yaml_algorithm_fields_reach_the_resolved_config(monkeypatch, tmp_path, algorithm, fields):
    config = _write_spec(tmp_path, {"defaults": {"algorithm": algorithm, algorithm: fields}})

    stored = _run_and_load(monkeypatch, tmp_path, "--config", str(config))

    resolved = stored.manifest.resolved_spec["algorithm"]["config"]
    for name, value in fields.items():
        if isinstance(value, dict):
            assert {key: resolved[name][key] for key in value} == value, name
        else:
            assert resolved[name] == value, name


def test_cli_problem_block_algorithm_fields_override_the_defaults_block(monkeypatch, tmp_path):
    spec = {"defaults": {"algorithm": "moead", "moead": {"delta": 0.5}}, "problems": {"zdt1": {"moead": {"delta": 0.7}}}}

    stored = _run_and_load(monkeypatch, tmp_path, "--config", str(_write_spec(tmp_path, spec)))

    assert stored.manifest.resolved_spec["algorithm"]["config"]["delta"] == 0.7


@pytest.mark.parametrize(
    ("algorithm", "field", "value", "hint"),
    [
        ("nsgaii", "pop_size", 50, "population_size"),
        ("nsgaii", "offspring_size", 10, "offspring_population_size"),
        ("spea2", "external_archive", {"capacity": 10}, "archive"),
        ("nsgaii", "track_genealogy", True, "track_genealogy"),
        ("nsgaii", "generation_callback", "module.fn", "Python API"),
        ("nsgaii", "parent_selection_filter", "module.fn", "Python API"),
        ("nsgaiii", "pop_size_auto", True, "population_size"),
    ],
)
def test_cli_yaml_rejects_algorithm_fields_the_cli_sets_elsewhere(monkeypatch, capsys, tmp_path, algorithm, field, value, hint):
    config = _write_spec(tmp_path, {"defaults": {"algorithm": algorithm, algorithm: {field: value}}})

    err = _usage_error(monkeypatch, capsys, "--config", str(config))

    assert f"{algorithm}.{field}" in err
    assert hint in err


def test_cli_yaml_out_of_domain_algorithm_field_stops_before_any_run(monkeypatch, capsys, tmp_path):
    from vamos.experiment.cli.main import main

    output_root = tmp_path / "results"
    spec = {"defaults": {"algorithm": "moead", "moead": {"neighbor_size": 50}}}
    base = ["prog", "--problem", "zdt1", "--population-size", "13", "--max-evaluations", "26", "--output-root", str(output_root)]
    monkeypatch.setattr(sys, "argv", [*base, "--config", str(_write_spec(tmp_path, spec))])

    with pytest.raises(SystemExit) as excinfo:
        main()

    err = capsys.readouterr().err
    assert excinfo.value.code == 2, err
    assert "neighbor_size" in err
    assert not output_root.exists()


def test_cli_yaml_initializer_reaches_the_resolved_operators(monkeypatch, tmp_path):
    config = _write_spec(tmp_path, {"defaults": {"algorithm": "ibea", "ibea": {"initializer": {"type": "lhs"}}}})

    stored = _run_and_load(monkeypatch, tmp_path, "--config", str(config))

    assert stored.manifest.resolved_spec["operators"]["initializer"]["component_id"] == "vamos.operator:lhs@1"


def test_cli_yaml_steady_state_runs_with_one_offspring(monkeypatch, capsys, tmp_path):
    spec = {"defaults": {"algorithm": "nsgaii", "offspring_population_size": 1, "nsgaii": {"steady_state": True}}}

    stored = _run_and_load(monkeypatch, tmp_path, "--config", str(_write_spec(tmp_path, spec)))

    assert stored.manifest.resolved_spec["algorithm"]["config"]["steady_state"] is True

    conflicting = _write_spec(tmp_path, {"defaults": {"algorithm": "nsgaii", "nsgaii": {"steady_state": True}}})
    with pytest.raises(SystemExit) as excinfo:
        _run_and_load(monkeypatch, tmp_path / "conflict", "--config", str(conflicting))
    err = capsys.readouterr().err
    assert excinfo.value.code == 2, err
    assert "steady_state" in err and "Traceback" not in err


@pytest.mark.parametrize(
    ("block", "message"),
    [
        ({"moead": {"delta": 1.5}}, "delta"),
        ({"moead": {"neighbor_size": 50}}, "neighbor_size"),
        ({"ibea": {"indicator": "hv"}}, "indicator"),
        ({"nsgaii": {"constraint_mode": "invalid"}}, "constraint_mode"),
        ({"nsgaii": {"live_callback_mode": "all"}}, "live_callback_mode"),
        ({"nsgaii": {"steady_state": True}}, "steady_state"),
    ],
)
def test_invalid_algorithm_field_of_a_later_problem_stops_before_any_run(monkeypatch, capsys, tmp_path, block, message):
    from vamos.experiment.cli.main import main

    output_root = tmp_path / "results"
    algorithm = next(iter(block))
    defaults = {"algorithm": algorithm, "engine": "numpy", "population_size": 13, "max_evaluations": 26, "output_root": str(output_root)}
    spec = {"defaults": defaults, "problems": {"zdt1": {}, "zdt2": block}}
    monkeypatch.setattr(sys, "argv", ["prog", "--config", str(_write_spec(tmp_path, spec)), "--problem-set", "zdt"])

    with pytest.raises(SystemExit) as excinfo:
        main()

    err = capsys.readouterr().err
    assert excinfo.value.code == 2, err
    assert message in err and "zdt2" in err
    assert not output_root.exists()


def test_cli_yaml_defaults_selection_is_applied_and_validated(monkeypatch, capsys, tmp_path):
    spec = {"defaults": {"algorithm": "nsgaii", "nsgaii": {"selection": {"method": "tournament", "size": 3}}}}

    stored = _run_and_load(monkeypatch, tmp_path, "--config", str(_write_spec(tmp_path, spec)))

    assert stored.manifest.resolved_spec["operators"]["selection"]["config"]["size"] == 3

    invalid = {"defaults": {"algorithm": "nsgaii", "nsgaii": {"selection": {"method": "tournament", "pressure": 2}}}}
    with pytest.raises(SystemExit) as excinfo:
        _run_and_load(monkeypatch, tmp_path / "invalid", "--config", str(_write_spec(tmp_path, invalid)))
    err = capsys.readouterr().err
    assert excinfo.value.code == 2, err
    assert "pressure" in err and "'size'" in err and "Traceback" not in err


_SMALL_RUN = {"algorithm": "nsgaii", "engine": "numpy", "population_size": 13, "max_evaluations": 26}
_INVALID_HOOKS = [
    # Values that are invalid on their own fail the spec validation, which names their key.
    pytest.param(
        {"stopping": {"hv_convergence": {"enabled": True, "window": 1}}},
        "'stopping.hv_convergence.window': window must be >= 2",
        id="stopping",
    ),
    pytest.param(
        {"archive": {"external": {"enabled": True, "pruning": "hypervolume"}}},
        "'archive.external.pruning': Unsupported pruning 'hypervolume'",
        id="archive",
    ),
    # Values that conflict only once the blocks are merged fail when the problem's hooks are built.
    pytest.param(
        {"stopping": {"hv_convergence": {"enabled": True, "window": 30}}},
        "stopping.hv_convergence block of problem 'zdt1': min_points must be at least window+2",
        id="merged-stopping",
    ),
    pytest.param(
        {"stopping": {"hv_convergence": {"enabled": True, "window": 4, "confidence": 0.95}}},
        "stopping.hv_convergence block of problem 'zdt1': window must be at least 5 with confidence",
        id="merged-confidence",
    ),
]


def _exit_of_main(monkeypatch, capsys, *argv):
    """Run ``vamos`` with ``argv``; return its exit code, stdout and stderr."""
    from vamos.experiment.cli.main import main

    monkeypatch.setattr(sys, "argv", ["prog", *argv])
    with pytest.raises(SystemExit) as excinfo:
        main()
    captured = capsys.readouterr()
    return excinfo.value.code, captured.out, captured.err


@pytest.mark.parametrize(("hooks", "reason"), _INVALID_HOOKS)
def test_invalid_hook_config_aborts_run(monkeypatch, capsys, tmp_path, hooks, reason):
    output_root = tmp_path / "results"
    spec = {"defaults": {**_SMALL_RUN, "output_root": str(output_root)}, **hooks}

    code, _, err = _exit_of_main(monkeypatch, capsys, "--config", str(_write_spec(tmp_path, spec)), "--problem", "zdt1")

    assert code == 2, err
    assert reason in err and f"{next(iter(hooks))}." in err
    assert "Traceback" not in err
    assert not output_root.exists()


@pytest.mark.parametrize(
    ("defaults", "key"),
    [
        ({"max_evaluations": -48}, "defaults.max_evaluations"),
        ({"nsgaii": {"crossover": {"method": "sbx", "prob": 1.7}}}, "defaults.nsgaii.crossover.prob"),
    ],
)
def test_validate_config_rejects_invalid_values(monkeypatch, capsys, tmp_path, defaults, key):
    spec = {"defaults": {**_SMALL_RUN, **defaults}}

    code, _, err = _exit_of_main(monkeypatch, capsys, "--config", str(_write_spec(tmp_path, spec)), "--validate-config")

    assert code == 2, err
    assert key in err
    assert "Config OK." not in err


def test_cli_value_error_does_not_name_the_config_file(monkeypatch, capsys, tmp_path):
    config = _write_spec(tmp_path, {"defaults": _SMALL_RUN})

    code, _, err = _exit_of_main(monkeypatch, capsys, "--config", str(config), "--max-evaluations", "-5", "--validate-config")

    assert code == 2, err
    assert "--max-evaluations must be a positive integer" in err
    assert "defaults.max_evaluations" not in err


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        *_INVALID_HOOKS,
        pytest.param({"problems": {"zdt1": {"population_size": 4, "selection_pressure": 8}}}, "selection_pressure (8)", id="pressure"),
        pytest.param({"problems": {"zdt1": {"algorithm": "moead", "moead": {"neighbor_size": 50}}}}, "neighbor_size", id="field"),
    ],
)
def test_validate_config_runs_the_pre_run_checks(monkeypatch, capsys, tmp_path, extra, message):
    output_root = tmp_path / "results"
    spec = {"defaults": {**_SMALL_RUN, "output_root": str(output_root)}, **extra}
    argv = ("--config", str(_write_spec(tmp_path, spec)), "--problem", "zdt1", "--validate-config")

    code, _, err = _exit_of_main(monkeypatch, capsys, *argv)

    assert code == 2, err
    assert message in err and "Config OK." not in err
    assert not output_root.exists()


def test_validate_config_accepts_a_valid_config_without_running(monkeypatch, capsys, tmp_path):
    output_root = tmp_path / "results"
    hooks = {"stopping": {"hv_convergence": {"enabled": True}}, "archive": {"external": {"enabled": True, "capacity": 20}}}
    spec = {"defaults": {**_SMALL_RUN, "output_root": str(output_root)}, **hooks}

    code, _, err = _exit_of_main(monkeypatch, capsys, "--config", str(_write_spec(tmp_path, spec)), "--validate-config")

    assert code == 0, err
    assert "Config OK." in err
    assert not output_root.exists()


def _config_exit(monkeypatch, capsys, config, *argv):
    """Run ``vamos --config config``; return its exit code (0 when it returns) and stderr."""
    from vamos.experiment.cli.main import main

    monkeypatch.setattr(sys, "argv", ["prog", "--config", str(config), *argv])
    try:
        main()
    except SystemExit as exc:
        return exc.code, capsys.readouterr().err
    return 0, capsys.readouterr().err


# A config value of an option with choices, and one of the choices the error lists.
_INVALID_CHOICES = [
    pytest.param("algorithm", "not_an_algorithm", "'nsgaii'", id="algorithm"),
    pytest.param("algorithm", ["nsgaii", "moead"], "'nsgaii'", id="algorithm-list"),
    # The run never matched algorithm names in another case.
    pytest.param("algorithm", "NSGAII", "'nsgaii'", id="algorithm-upper-case"),
    pytest.param("engine", "not_an_engine", "'numpy'", id="engine"),
    pytest.param("eval_strategy", "not_a_strategy", "'serial'", id="eval_strategy"),
    pytest.param("external_archive_pruning", "not_a_policy", "'crowding'", id="external_archive_pruning"),
]


@pytest.mark.parametrize("argv", [(), ("--validate-config",)], ids=["run", "validate-config"])
@pytest.mark.parametrize(("key", "value", "choice"), _INVALID_CHOICES)
def test_config_value_outside_its_options_choices_stops_the_command(monkeypatch, capsys, tmp_path, key, value, choice, argv):
    # The command line rejects these values; in VAMOS 1.1.0 a config file passed them on, and
    # `algorithm: not_an_algorithm` printed "No runs were executed" and exited with code 0.
    output_root = tmp_path / "results"
    spec = {"defaults": {**_SMALL_RUN, "output_root": str(output_root), "external_archive_size": 5, key: value}}

    code, err = _config_exit(monkeypatch, capsys, _write_spec(tmp_path, spec), *argv)

    assert code == 2, err
    assert f"invalid choice: {value!r}" in err and choice in err
    assert f"defaults.{key}" in err
    assert "Config OK." not in err and "Traceback" not in err
    assert not output_root.exists()


@pytest.mark.parametrize("argv", [(), ("--validate-config",)], ids=["run", "validate-config"])
@pytest.mark.parametrize(
    ("key", "value", "choice"),
    [*_INVALID_CHOICES, pytest.param("experiment", "not_an_experiment", "'backends'", id="experiment")],
)
def test_problem_block_value_outside_its_options_choices_stops_the_command(monkeypatch, capsys, tmp_path, key, value, choice, argv):
    output_root = tmp_path / "results"
    spec = {
        "defaults": {**_SMALL_RUN, "output_root": str(output_root), "external_archive_size": 5},
        "problems": {"zdt1": {key: value}},
    }

    code, err = _config_exit(monkeypatch, capsys, _write_spec(tmp_path, spec), *argv)

    assert code == 2, err
    assert f"problems.zdt1.{key}: invalid choice: {value!r}" in err and choice in err
    assert "Config OK." not in err and "Traceback" not in err
    assert not output_root.exists()


@pytest.mark.parametrize(
    "spec",
    [
        # A null value leaves the option at its default.
        pytest.param({"defaults": {**_SMALL_RUN, "engine": None}, "problems": {"zdt1": {"algorithm": None}}}, id="null"),
        # A config block may name operators that the command-line options do not offer.
        pytest.param(
            {"defaults": {**_SMALL_RUN, "problem": "bin_knapsack", "nsgaii": {"crossover": {"method": "uniform"}}}},
            id="operator-block",
        ),
    ],
)
def test_config_choice_check_leaves_unset_values_and_operator_blocks_alone(monkeypatch, capsys, tmp_path, spec):
    code, err = _config_exit(monkeypatch, capsys, _write_spec(tmp_path, spec), "--validate-config")

    assert code == 0, err
    assert "Config OK." in err


def test_config_engine_and_eval_strategy_match_their_choices_in_any_case(monkeypatch, capsys, tmp_path):
    # The run lower-cases both values, and configs that spelled them in upper case ran in VAMOS 1.1.0.
    output_root = tmp_path / "results"
    spec = {
        "defaults": {**_SMALL_RUN, "engine": "NUMPY", "eval_strategy": "SERIAL", "output_root": str(output_root)},
        "problems": {"zdt1": {"engine": "NumPy", "eval_strategy": "Serial"}},
    }
    config = _write_spec(tmp_path, spec)

    code, err = _config_exit(monkeypatch, capsys, config, "--validate-config")
    assert code == 0, err
    assert "Config OK." in err

    code, err = _config_exit(monkeypatch, capsys, config)
    assert code == 0, err
    assert list(output_root.rglob("manifest.json"))


def test_upper_case_problem_override_reaches_the_run(monkeypatch, tmp_path):
    # In VAMOS 1.1.0 the spec accepted problems.ZDT1, but the run looked up "zdt1" and applied nothing.
    output_root = tmp_path / "results"
    spec = {
        "defaults": {**_SMALL_RUN, "output_root": str(output_root)},
        "problems": {"ZDT1": {"max_evaluations": 39, "archive": {"external": {"enabled": True, "capacity": 5}}}},
    }
    monkeypatch.setattr(sys, "argv", ["prog", "--config", str(_write_spec(tmp_path, spec)), "--problem", "zdt1", "--seed", "1"])
    from vamos.experiment.cli.main import main

    main()

    import vamos

    outcome = vamos.load_run(next(output_root.rglob("manifest.json")).parent).manifest["outcome"]
    assert outcome["evaluations"] == 39
    assert outcome["metrics"]["hooks"]["archive"]["enabled"] is True


# C-TAEA with the directory of the jMetal weight files that VAMOS ships, which holds W3D_100.dat.
_CTAEA_W3D_100 = {
    "algorithm": "ctaea",
    "problem": "dtlz2",
    "population_size": 100,
    "ctaea": {"weight_vectors": {"path": str(Path(vamos.__file__).parent / "resources" / "weights")}},
}


@pytest.mark.parametrize(
    ("defaults", "code", "message"),
    [
        # C-TAEA's initial population is one solution per weight vector: 91 for 100 and three objectives.
        pytest.param({"algorithm": "ctaea", "problem": "dtlz2", "population_size": 100, "max_evaluations": 95}, 0, "", id="ctaea-95"),
        pytest.param(
            {"algorithm": "ctaea", "problem": "dtlz2", "population_size": 100, "max_evaluations": 90}, 2, "at least 91", id="ctaea-90"
        ),
        # With weight_vectors (VAMOS 1.5.3), one solution per vector: 100 with jMetal's W3D_100.dat.
        pytest.param({**_CTAEA_W3D_100, "max_evaluations": 95}, 2, "at least 100", id="ctaea-weight-vectors-95"),
        pytest.param({**_CTAEA_W3D_100, "max_evaluations": 100}, 0, "", id="ctaea-weight-vectors-100"),
        # CCMO's two initial populations take twice the population size.
        pytest.param(
            {"algorithm": "ccmo", "problem": "zdt1", "population_size": 10, "max_evaluations": 15}, 2, "at least 20", id="ccmo-15"
        ),
        pytest.param(
            {"algorithm": "nsgaii", "problem": "zdt1", "population_size": 10, "max_evaluations": 5}, 2, "--population-size", id="nsgaii-5"
        ),
        # CMOEA-MS's initial population takes the population size.
        pytest.param(
            {"algorithm": "cmoeams", "problem": "mw3", "population_size": 10, "max_evaluations": 9}, 2, "--population-size", id="cmoeams-9"
        ),
        pytest.param({"algorithm": "cmoeams", "problem": "mw3", "population_size": 10, "max_evaluations": 10}, 0, "", id="cmoeams-10"),
        # PPS's initial population takes the population size.
        pytest.param(
            {"algorithm": "pps", "problem": "mw3", "population_size": 10, "max_evaluations": 9}, 2, "--population-size", id="pps-9"
        ),
        pytest.param({"algorithm": "pps", "problem": "mw3", "population_size": 10, "max_evaluations": 10}, 0, "", id="pps-10"),
        # PAES starts from one solution, whatever the size of its archive.
        pytest.param({"algorithm": "paes", "problem": "zdt1", "population_size": 10, "max_evaluations": 1}, 0, "", id="paes-1"),
        # GDE3's initial population takes the population size.
        pytest.param(
            {"algorithm": "gde3", "problem": "zdt1", "population_size": 10, "max_evaluations": 9}, 2, "--population-size", id="gde3-9"
        ),
        pytest.param({"algorithm": "gde3", "problem": "zdt1", "population_size": 10, "max_evaluations": 10}, 0, "", id="gde3-10"),
        # PESA-II's initial internal population takes its own size, 10 by default, whatever the size of its archive.
        pytest.param(
            {"algorithm": "pesa2", "problem": "zdt1", "population_size": 100, "max_evaluations": 9}, 2, "at least 10", id="pesa2-9"
        ),
        pytest.param({"algorithm": "pesa2", "problem": "zdt1", "population_size": 100, "max_evaluations": 10}, 0, "", id="pesa2-10"),
        pytest.param(
            {"algorithm": "pesa2", "problem": "zdt1", "population_size": 2, "max_evaluations": 4, "pesa2": {"internal_population_size": 4}},
            0,
            "",
            id="pesa2-internal-4",
        ),
        pytest.param(
            {"algorithm": "pesa2", "problem": "zdt1", "population_size": 2, "max_evaluations": 3, "pesa2": {"internal_population_size": 4}},
            2,
            "at least 4",
            id="pesa2-internal-3",
        ),
    ],
)
def test_the_budget_must_cover_the_initial_population_of_the_algorithm(monkeypatch, capsys, tmp_path, defaults, code, message):
    spec = {"version": "1", "defaults": {"engine": "numpy", **defaults}}

    exit_code, _, err = _exit_of_main(monkeypatch, capsys, "--config", str(_write_spec(tmp_path, spec)), "--validate-config")

    assert exit_code == code, err
    assert message in err
