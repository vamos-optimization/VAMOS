from __future__ import annotations

import dataclasses
import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = Path(__file__).resolve().parent / "v2_0_0"


def test_structural_snapshots_are_current() -> None:
    result = subprocess.run(
        [sys.executable, "tools/generate_compatibility_snapshots.py", "--check"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stdout + result.stderr


def test_snapshot_documents_have_frozen_identity() -> None:
    for path in FIXTURES.glob("stable_*.json"):
        payload = json.loads(path.read_text(encoding="utf-8"))
        assert payload["document_type"].startswith("vamos.stable-")
        assert payload["schema_version"] == "1.0.0"


def test_cli_snapshot_contains_only_supported_lifecycle_commands() -> None:
    payload = json.loads((FIXTURES / "stable_cli_tree.json").read_text(encoding="utf-8"))
    commands = set(payload["commands"])

    assert "vamos results inspect" in commands
    assert "vamos results verify" in commands
    assert "vamos reproduce" in commands
    assert "vamos study cancel" not in commands
    assert {"vamos study run", "vamos study resume", "vamos study retry"} <= commands


def _generator() -> ModuleType:
    spec = importlib.util.spec_from_file_location("_snapshot_generator", ROOT / "tools" / "generate_compatibility_snapshots.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _committed(name: str) -> Any:
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


def test_cli_snapshot_detects_a_removed_option_that_is_a_substring(monkeypatch: pytest.MonkeyPatch) -> None:
    """`--population-size` is a substring of `--offspring-population-size`."""
    generator = _generator()
    monkeypatch.setattr(generator, "STABLE_CLI", {"vamos": generator.STABLE_CLI["vamos"]})
    actual = generator._cli_arguments

    def without_population_size(command: str) -> frozenset[str]:
        return actual(command) - {"--population-size"}

    monkeypatch.setattr(generator, "_cli_arguments", without_population_size)
    with pytest.raises(RuntimeError, match="--population-size"):
        generator._stable_cli_snapshot()


def test_snapshot_detects_a_changed_config_default(monkeypatch: pytest.MonkeyPatch) -> None:
    """A changed default of a stable configuration changes the snapshot."""
    from vamos.algorithms import NSGAIIConfig

    generator = _generator()
    committed = _committed("stable_algorithm_configs.json")

    def generated() -> dict[str, object]:
        return dict(json.loads(generator._json_bytes(generator._algorithm_snapshot())))

    added = generator._added_config_fields(committed, generated())
    assert added is not None
    assert generator._keeps_frozen_configs(committed, generated(), added)
    default = NSGAIIConfig.default

    def changed_default(*args: object, **kwargs: object) -> NSGAIIConfig:
        return dataclasses.replace(default(*args, **kwargs), crossover=("sbx", {"prob": 1.0, "eta": 20.0}))

    monkeypatch.setattr(NSGAIIConfig, "default", changed_default)
    assert not generator._keeps_frozen_configs(committed, generated(), added)


def test_snapshot_detects_a_changed_signature(monkeypatch: pytest.MonkeyPatch) -> None:
    """A changed default or parameter of a stable function changes the snapshot."""
    import vamos

    generator = _generator()
    committed = _committed("stable_public_api.json")
    added = generator._added_config_fields(
        _committed("stable_algorithm_configs.json"), json.loads(generator._json_bytes(generator._algorithm_snapshot()))
    )
    assert added is not None

    def generated() -> object:
        return json.loads(generator._json_bytes(generator._stable_api_snapshot()))

    assert generator._keeps_frozen_api(committed, generated(), added)
    optimize = vamos.optimize

    def other_seed(problem: object, algorithm: str = "auto", *, seed: int = 7, **kwargs: object) -> object:
        return optimize(problem, algorithm, seed=seed, **kwargs)

    monkeypatch.setattr(vamos, "optimize", other_seed)
    assert not generator._keeps_frozen_api(committed, generated(), added)


def test_type_aliases_record_no_signature() -> None:
    """A type alias is not a callable API; whether typing makes one callable changes with the Python version."""
    import inspect

    generator = _generator()
    signatures = generator._stable_api_snapshot()["signatures"]
    aliases = [
        f"{module_name}.{name}"
        for module_name, names in generator.STABLE_API.items()
        for name in names
        if not (inspect.isroutine(obj := getattr(importlib.import_module(module_name), name)) or inspect.isclass(obj))
    ]

    assert "vamos.algorithms.ProbabilityValue" in aliases
    assert [alias for alias in aliases if alias in signatures] == []


def test_exit_code_snapshot_reads_the_cli_mapping(monkeypatch: pytest.MonkeyPatch) -> None:
    """The frozen exit codes come from the code that maps errors to codes."""
    from vamos.experiment.artifacts.errors import OutputCollisionError
    from vamos.experiment.cli import run_artifact_cli

    generator = _generator()
    assert generator._exit_code_snapshot() == _committed("stable_exit_codes.json")
    actual = run_artifact_cli.run_artifact_exit_code
    monkeypatch.setattr(run_artifact_cli, "run_artifact_exit_code", lambda exc: 9 if isinstance(exc, OutputCollisionError) else actual(exc))
    assert generator._exit_code_snapshot()["run"]["output_collision"] == 9


def _configs(fields: list[str], defaults: dict[str, object], default_config: dict[str, object]) -> dict[str, Any]:
    return {
        "algorithm_ids": ["nsgaii"],
        "config_field_defaults": {"NSGAIIConfig": defaults},
        "config_fields": {"NSGAIIConfig": fields},
        "default_configs": {"NSGAIIConfig": default_config},
        "document_type": "vamos.stable-algorithm-configs",
    }


def test_configuration_classes_may_gain_optional_fields_after_the_frozen_ones() -> None:
    generator = _generator()
    frozen = _configs(
        ["pop_size", "constraint_mode"], {"constraint_mode": "feasibility"}, {"pop_size": 100, "constraint_mode": "feasibility"}
    )
    added = _configs(
        ["pop_size", "constraint_mode", "constraint_handling"],
        {"constraint_mode": "feasibility", "constraint_handling": None},
        {"pop_size": 100, "constraint_mode": "feasibility", "constraint_handling": None},
    )

    assert generator._added_config_fields(frozen, added) == {"NSGAIIConfig": ["constraint_handling"]}
    assert generator._keeps_frozen_configs(frozen, added, {"NSGAIIConfig": ["constraint_handling"]})
    # A new field before a frozen one would move the constructor's positional parameters.
    inserted = _configs(
        ["pop_size", "constraint_handling", "constraint_mode"], {"constraint_mode": "feasibility", "constraint_handling": None}, {}
    )
    assert generator._added_config_fields(frozen, inserted) is None
    assert generator._added_config_fields(frozen, _configs(["pop_size"], {}, {})) is None
    assert (
        generator._added_config_fields(
            frozen, _configs(["pop_size", "constraint_mode", "required"], {"constraint_mode": "feasibility"}, {})
        )
        is None
    )
    changed_default = _configs(
        ["pop_size", "constraint_mode"], {"constraint_mode": "none"}, {"pop_size": 100, "constraint_mode": "feasibility"}
    )
    assert not generator._keeps_frozen_configs(frozen, changed_default, {"NSGAIIConfig": []})
    changed_config = _configs(
        ["pop_size", "constraint_mode"], {"constraint_mode": "feasibility"}, {"pop_size": 50, "constraint_mode": "feasibility"}
    )
    assert not generator._keeps_frozen_configs(frozen, changed_config, {"NSGAIIConfig": []})


def test_only_the_constructor_of_a_configuration_class_with_added_fields_may_extend_its_signature() -> None:
    generator = _generator()
    frozen = "(pop_size, constraint_mode='feasibility')"
    added = {"NSGAIIConfig": ["constraint_handling"], "SPEA2Config": []}
    api: dict[str, Any] = {
        "modules": {"vamos.algorithms": ["NSGAIIConfig", "SPEA2Config"]},
        "signatures": {
            "vamos.algorithms.NSGAIIConfig": frozen,
            "vamos.algorithms.NSGAIIConfig.builder": "()",
            "vamos.algorithms.SPEA2Config": frozen,
        },
    }
    extended = "(pop_size, constraint_mode='feasibility', constraint_handling=None)"

    assert generator._extends_constructor(frozen, extended, ["constraint_handling"])
    assert not generator._extends_constructor(
        frozen, "(pop_size, constraint_handling=None, constraint_mode='feasibility')", ["constraint_handling"]
    )
    assert not generator._extends_constructor("(pop_size)", "(pop_size, constraint_handling)", ["constraint_handling"])
    assert not generator._extends_constructor(frozen, extended, [])

    def with_signature(key: str, signature: str) -> dict[str, Any]:
        return {**api, "signatures": {**api["signatures"], key: signature}}

    assert generator._keeps_frozen_api(api, with_signature("vamos.algorithms.NSGAIIConfig", extended), added)
    assert not generator._keeps_frozen_api(api, with_signature("vamos.algorithms.SPEA2Config", extended), added)
    assert not generator._keeps_frozen_api(api, with_signature("vamos.algorithms.NSGAIIConfig.builder", "(name)"), added)


def test_built_in_algorithms_may_be_added_but_not_removed() -> None:
    """Built-in algorithms added during 2.x keep the 2.0 snapshot; a lost 2.0 identifier does not."""
    generator = _generator()
    frozen = _configs(["pop_size"], {}, {"pop_size": 100})
    added = {**frozen, "algorithm_ids": ["ccmo", "nsgaii"]}

    assert generator._keeps_frozen_configs(frozen, added, {"NSGAIIConfig": []})
    assert not generator._keeps_frozen_configs(frozen, {**frozen, "algorithm_ids": ["ccmo"]}, {"NSGAIIConfig": []})
    assert not generator._keeps_frozen_configs(frozen, {**frozen, "algorithm_ids": ["nsgaii", "nsgaii"]}, {"NSGAIIConfig": []})


def test_an_experimental_algorithm_may_disappear_but_a_stable_one_may_not(monkeypatch: pytest.MonkeyPatch) -> None:
    """The snapshot holds the stable algorithms only, so a 2.x release may drop or rename an experimental one."""
    from vamos.engine.algorithm import registry

    generator = _generator()
    committed = _committed("stable_algorithm_configs.json")
    names = registry.get_builtin_algorithm_names()
    assert "cmaes" in names and "cmaes" not in committed["algorithm_ids"]
    assert "CMAESConfig" not in committed["config_fields"]

    monkeypatch.setattr(registry, "get_builtin_algorithm_names", lambda: tuple(name for name in names if name != "cmaes"))
    generated = json.loads(generator._json_bytes(generator._algorithm_snapshot()))
    added = generator._added_config_fields(committed, generated)
    assert added is not None
    assert generator._keeps_frozen_configs(committed, generated, added)

    monkeypatch.setattr(registry, "get_builtin_algorithm_names", lambda: tuple(name for name in names if name != "ctaea"))
    with pytest.raises(RuntimeError, match="missing stable algorithms: ctaea"):
        generator._algorithm_snapshot()


def test_every_name_of_the_stable_facades_is_frozen_or_declared_unstable() -> None:
    """A name that a stable facade exports is in the snapshot, or the policy says that it is not stable.

    ``problems`` is the module, whose names the snapshot holds under ``vamos.problems``.
    """
    generator = _generator()
    policy = (ROOT / "docs" / "project" / "stability-and-versioning.md").read_text(encoding="utf-8")
    not_stable = policy.split("### Names that are not stable", 1)[1].split("\n#", 1)[0]
    unlisted = [
        f"{module_name}.{name}"
        for module_name, names in generator.STABLE_API.items()
        for name in importlib.import_module(module_name).__all__
        if name not in names and name != "problems" and f"`{name}`" not in not_stable
    ]

    assert unlisted == []


def test_exception_snapshot_detects_a_lost_base(monkeypatch: pytest.MonkeyPatch) -> None:
    """The contract of an error is what catches it: ``except ValueError`` keeps catching ConfigurationError."""
    import vamos.exceptions

    generator = _generator()
    names = generator.STABLE_API["vamos.exceptions"]
    frozen = _committed("stable_public_api.json")["exception_bases"]
    assert generator._exception_bases(names) == frozen
    assert {"ValueError", "VAMOSError"} <= set(frozen["ConfigurationError"])
    assert {"DataError", "InvalidResultsError"} <= set(frozen["ResultSelectionError"])

    class ConfigurationError(vamos.exceptions.VAMOSError):
        pass

    monkeypatch.setattr(vamos.exceptions, "ConfigurationError", ConfigurationError)
    assert generator._exception_bases(names) != frozen


def test_stable_functions_may_gain_optional_keyword_only_arguments() -> None:
    generator = _generator()
    frozen = "(path, *, limits=None)"
    api: dict[str, Any] = {"modules": {"vamos": ["load_study"]}, "signatures": {"vamos.load_study": frozen}}

    def keeps(signature: str) -> bool:
        return bool(generator._keeps_frozen_api(api, {**api, "signatures": {"vamos.load_study": signature}}, {}))

    assert keeps("(path, *, limits=None, verify='all', run_limits=None)")
    assert keeps("(path, *, verify='all', limits=None)")
    assert not keeps("(path, *, limits=None, verify)")  # a new argument without a default
    assert not keeps("(path, verify='all', *, limits=None)")  # a new positional argument
    assert not keeps("(path, *, verify='all')")  # a frozen argument removed
    assert not keeps("(source, *, limits=None, verify='all')")  # a frozen argument renamed
    assert not keeps("(path, *, limits=1, verify='all')")  # a frozen default changed
    assert not keeps("(path, limits=None, *, verify='all')")  # a frozen keyword-only argument made positional
    assert not keeps("(path, **kwargs)")
    assert generator._adds_keyword_arguments("(a, *, b=1, c=2)", "(a, *, c=2, b=1, d=3)") is False  # reordered
    assert generator._adds_keyword_arguments("(a, *, b=1)", "(a, *, b=1, d=<factory>)") is False  # no source default


def test_regenerating_a_changed_frozen_value_keeps_the_baseline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Writing the snapshots records a reviewed change of a frozen value, and none of the additions after 2.0.

    The check accepts fields, algorithms, constructor parameters and keyword-only arguments added
    after 2.0 without recording them (see ``test_built_in_algorithms_may_be_added_but_not_removed``
    and ``test_stable_functions_may_gain_optional_keyword_only_arguments``), so the snapshot written
    after a changed default holds the 2.0 baseline with only that value changed.
    """
    generator = _generator()
    frozen_configs = {**_configs(["pop_size"], {}, {"pop_size": 100}), "schema_version": "1.0.0"}
    generated_configs = {
        **_configs(["pop_size", "constraint_handling"], {"constraint_handling": None}, {"pop_size": 50, "constraint_handling": None}),
        "algorithm_ids": ["ccmo", "nsgaii"],
        "schema_version": "1.0.0",
    }
    constructor, default = "vamos.algorithms.NSGAIIConfig", "vamos.algorithms.NSGAIIConfig.default"
    operators = "vamos.algorithms.NSGAIIConfig.default_operators"
    frozen_signatures = {constructor: "(pop_size)", default: "(pop_size=None)", operators: "(encoding='real')"}
    frozen_api = {"modules": {"vamos.algorithms": ["NSGAIIConfig"]}, "signatures": frozen_signatures}
    generated_api = {
        **frozen_api,
        "signatures": {
            constructor: "(pop_size, constraint_handling=None)",
            default: "(pop_size=None, *, variant='de')",
            operators: "(encoding='binary')",
        },
    }
    (tmp_path / generator.CONFIGS_SNAPSHOT).write_bytes(generator._json_bytes(frozen_configs))
    (tmp_path / generator.API_SNAPSHOT).write_bytes(generator._json_bytes(frozen_api))
    monkeypatch.setattr(generator, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(generator, "OUTPUT_ROOT", tmp_path)
    monkeypatch.setattr(
        generator, "snapshots", lambda: {generator.CONFIGS_SNAPSHOT: generated_configs, generator.API_SNAPSHOT: generated_api}
    )

    assert generator.main(["--check"]) == 1
    assert generator.main([]) == 0

    written_configs = json.loads((tmp_path / generator.CONFIGS_SNAPSHOT).read_text(encoding="utf-8"))
    written_api = json.loads((tmp_path / generator.API_SNAPSHOT).read_text(encoding="utf-8"))
    assert written_configs == {**frozen_configs, "default_configs": {"NSGAIIConfig": {"pop_size": 50}}}
    assert written_api == {**frozen_api, "signatures": {**frozen_signatures, operators: "(encoding='binary')"}}
    assert generator.main(["--check"]) == 0
