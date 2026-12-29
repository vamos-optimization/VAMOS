"""Named contenders: several configurations of one algorithm in one study (VAMOS 1.6.0)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

import vamos
from vamos.engine.algorithm.catalog import objective_range
from vamos.engine.tuning.grammar import builtin_parameter_space, builtin_parameter_space_names, configuration
from vamos.engine.tuning.racing.bridge_assignments import config_from_assignment
from vamos.experiment.artifacts.jsonio import normalize_json
from vamos.experiment.artifacts.models import deep_thaw
from vamos.experiment.study.errors import DuplicateStudyTaskError, InvalidStudySpecError, UnresolvedStudyTaskError

# The values of the nsgaii space, with a more exploratory SBX than its default.
TUNED = {**builtin_parameter_space("nsgaii").default_values(), "crossover_probability": 1.0, "sbx_distribution_index": 5.0}
DE = {"algorithm": "nsgaii", "config": {"crossover": ["de", {}]}}


def _spec(algorithms: Any, **changes: Any) -> vamos.StudySpec:
    values: dict[str, Any] = {
        "problems": ["zdt1"],
        "algorithms": algorithms,
        "seeds": [0, 1],
        "max_evaluations": 24,
        "pop_size": 8,
        "engine": "numpy",
    }
    values.update(changes)
    return vamos.StudySpec(**values)


def _resolved(task: Any) -> dict[str, Any]:
    return dict(deep_thaw(task.resolved_run_spec))


def _rows_by_contender(study: vamos.Study) -> dict[str, list[Any]]:
    rows: dict[str, list[Any]] = {}
    for row in study.summarize().rows:
        rows.setdefault(str(row.contender), []).append(row)
    return rows


def test_contenders_are_validated_and_stored_by_name() -> None:
    spec = _spec({" nsgaii-de ": DE, "nsgaii": {"algorithm": " nsgaii ", "config": None}})

    assert list(spec.algorithms) == ["nsgaii", "nsgaii-de"]
    assert spec.as_intent_dict()["matrix"]["algorithms"] == {"nsgaii": {"algorithm": "nsgaii"}, "nsgaii-de": DE}


@pytest.mark.parametrize(
    ("algorithms", "field", "reason"),
    [
        ({"a": {"algorithm": "nsgaii"}, " a": {"algorithm": "moead"}}, "algorithms. a", "CONTENDER_NAME_COLLISION"),
        ({"": {"algorithm": "nsgaii"}}, "algorithms.", "INVALID_STUDY_SPEC"),
        ({"a": "nsgaii"}, "algorithms.a", "INVALID_STUDY_SPEC"),
        ({"a": {"config": {}}}, "algorithms.a.algorithm", "MISSING_FIELD"),
        ({"a": {"algorithm": "nsgaii", "settings": {}}}, "algorithms.a.settings", "UNKNOWN_FIELD"),
        ({"a": {"algorithm": "auto"}}, "algorithms.a.algorithm", "INVALID_STUDY_SPEC"),
        ({"a": {"algorithm": "nsgaii", "config": {}, "space": "nsgaii", "values": {}}}, "algorithms.a", "INVALID_STUDY_SPEC"),
        ({"a": {"algorithm": "nsgaii", "space": "nsgaii"}}, "algorithms.a.values", "MISSING_FIELD"),
        ({"a": {"algorithm": "nsgaii", "config": [1]}}, "algorithms.a.config", "INVALID_STUDY_SPEC"),
    ],
)
def test_malformed_contenders_are_rejected(algorithms: Any, field: str, reason: str) -> None:
    with pytest.raises(InvalidStudySpecError) as caught:
        _spec(algorithms)
    assert (caught.value.field, caught.value.reason) == (field, reason)


@pytest.mark.parametrize(
    ("contender", "field", "reason"),
    [
        ({"algorithm": "nsga2"}, "algorithms.x.algorithm", "UNKNOWN_ALGORITHM"),
        ({"algorithm": "nsgaii", "space": "nsgaii_tuned", "values": TUNED}, "algorithms.x.space", "UNKNOWN_PARAMETER_SPACE"),
        ({"algorithm": "nsgaii", "space": "moead", "values": TUNED}, "algorithms.x.space", "UNKNOWN_PARAMETER_SPACE"),
        (
            {"algorithm": "nsgaii", "space": "nsgaii", "values": {**TUNED, "sbx_distribution_index": -1.0}},
            "algorithms.x.values",
            "INVALID_PARAMETER_VALUES",
        ),
        ({"algorithm": "nsgaii", "space": "nsgaii", "values": {**TUNED, "eta": 5.0}}, "algorithms.x.values", "INVALID_PARAMETER_VALUES"),
        (
            {"algorithm": "nsgaii", "space": "nsgaii", "values": {k: v for k, v in TUNED.items() if k != "crossover"}},
            "algorithms.x.values",
            "INVALID_PARAMETER_VALUES",
        ),
    ],
)
def test_contenders_this_vamos_cannot_plan_are_refused(contender: dict[str, Any], field: str, reason: str) -> None:
    with pytest.raises(InvalidStudySpecError) as caught:
        vamos.plan_study(_spec({"x": contender}))
    assert (caught.value.field, caught.value.reason) == (field, reason)


def test_a_contender_named_after_another_algorithm_and_shared_configs_are_refused() -> None:
    with pytest.raises(InvalidStudySpecError) as named:
        vamos.plan_study(_spec({"moead": {"algorithm": "nsgaii"}}))
    assert (named.value.field, named.value.reason) == ("algorithms.moead", "CONTENDER_NAME_COLLISION")
    with pytest.raises(InvalidStudySpecError) as shared:
        vamos.plan_study(_spec({"nsgaii": {"algorithm": "nsgaii"}}, algorithm_configs={"nsgaii": {}}))
    assert (shared.value.field, shared.value.reason) == ("algorithm_configs.nsgaii", "INVALID_STUDY_SPEC")


@pytest.mark.parametrize(("problem", "refused"), [("sphere", True), ("zdt1", False), ("tsp_kroa100", False)])
def test_a_name_is_refused_only_when_its_algorithm_could_run_a_problem_of_the_study(problem: str, refused: bool) -> None:
    # DE takes one objective and real variables, so the rows of zdt1 and of tsp_kroa100 named "de" cannot be its own.
    crossover = ["ox", {}] if problem.startswith("tsp") else ["de", {}]
    spec = _spec({"de": {"algorithm": "nsgaii", "config": {"crossover": crossover}}}, problems=[problem])
    if not refused:
        assert vamos.plan_study(spec).task_count == 2
        return
    with pytest.raises(InvalidStudySpecError) as caught:
        vamos.plan_study(spec)
    assert (caught.value.field, caught.value.reason) == ("algorithms.de", "CONTENDER_NAME_COLLISION")


def test_pl_024_two_nsgaii_contenders_with_different_crossovers_plan_and_run_apart(tmp_path: Path) -> None:
    spec = _spec({"nsgaii-sbx": {"algorithm": "nsgaii"}, "nsgaii-de": DE})
    report = vamos.plan_study(spec)

    assert report.task_count == 4
    assert len(set(report.task_ids)) == 4
    crossovers = {task.plan_index: _resolved(task)["operators"]["crossover"]["component_id"] for task in report.plan.tasks}
    # Contenders are ordered by name, so plan indexes 0-1 are nsgaii-de and 2-3 nsgaii-sbx.
    assert crossovers == {
        0: "vamos.operator:differential_evolution@1",
        1: "vamos.operator:differential_evolution@1",
        2: "vamos.operator:sbx@1",
        3: "vamos.operator:sbx@1",
    }

    completed = vamos.create_study(spec, output=tmp_path / "s").run()

    assert completed.status == "completed"
    rows = _rows_by_contender(completed)
    assert sorted(rows) == ["nsgaii-de", "nsgaii-sbx"]
    for contender, operator in (("nsgaii-de", "differential_evolution"), ("nsgaii-sbx", "sbx")):
        assert [row.seed for row in rows[contender]] == [0, 1]
        for row in rows[contender]:
            assert row.algorithm_id == "vamos.algorithm:nsgaii@1"
            run = vamos.load_run(tmp_path / "s" / Path(str(row.run_manifest_path)).parent)
            assert run.manifest.resolved_spec["operators"]["crossover"]["component_id"] == f"vamos.operator:{operator}@1"


def test_pl_024_a_grammar_contender_runs_the_configuration_its_values_give(tmp_path: Path) -> None:
    spec = _spec({"default": {"algorithm": "nsgaii"}, "tuned": {"algorithm": "nsgaii", "space": "nsgaii", "values": TUNED}}, seeds=[3])
    report = vamos.plan_study(spec)

    space = builtin_parameter_space("nsgaii")
    expected = config_from_assignment(space.variant, {**configuration(space, TUNED).to_values(), "pop_size": 8, "n_obj": 2}).to_dict()
    tuned = next(task for task in report.plan.tasks if task.plan_index == 1)
    resolved = _resolved(tuned)
    assert resolved["operators"]["crossover"]["config"] == {"prob": 1.0, "eta": 5.0}
    assert resolved["algorithm"]["config"]["result_mode"] == normalize_json(expected["result_mode"], field="$")
    # The resolved spec holds the configuration itself; nothing in it refers to the grammar.
    assert "space" not in json.dumps(resolved) and "sbx_distribution_index" not in json.dumps(resolved)

    completed = vamos.create_study(spec, output=tmp_path / "s").run()

    assert completed.status == "completed"
    row = _rows_by_contender(completed)["tuned"][0]
    run_root = tmp_path / "s" / Path(str(row.run_manifest_path)).parent
    assert deep_thaw(vamos.load_run(run_root).manifest.resolved_spec) == resolved
    verification = vamos.verify_run(run_root, require_level="exact")
    assert verification.effective_replayability == "exact"


def test_contenders_with_equal_configurations_are_one_task() -> None:
    with pytest.raises(DuplicateStudyTaskError):
        vamos.plan_study(_spec({"a": {"algorithm": "nsgaii"}, "b": {"algorithm": "nsgaii", "config": {}}}))
    # The space's default configuration is its algorithm's default (rule G7), but not field for field.
    defaults = builtin_parameter_space("nsgaii").default_values()
    report = vamos.plan_study(_spec({"a": {"algorithm": "nsgaii"}, "b": {"algorithm": "nsgaii", "space": "nsgaii", "values": defaults}}))
    assert report.task_count == 4


def test_contenders_plan_as_the_list_form_and_algorithm_configs() -> None:
    plain = vamos.plan_study(_spec(["nsgaii", "moead"], algorithm_configs={"nsgaii": {"crossover": ["de", {}]}}))
    named = vamos.plan_study(_spec({"first": DE, "second": {"algorithm": "moead"}}))

    assert plain.plan_id == named.plan_id
    assert sorted(plain.task_ids) == sorted(named.task_ids)


@pytest.mark.parametrize("pop_size", [91, 100])
@pytest.mark.parametrize("name", [name for name in builtin_parameter_space_names() if builtin_parameter_space(name).encoding == "real"])
def test_the_default_configuration_of_every_real_space_plans(name: str, pop_size: int) -> None:
    space = builtin_parameter_space(name)
    constrained = "constrained" in name or space.algorithm in {"ccmo", "ctaea", "top", "cmoeams", "pps"}
    one_objective = objective_range(space.algorithm).maximum == 1
    problem: Any = "rastrigin" if one_objective else {"problem": "c1dtlz1" if constrained else "dtlz2", "n_obj": 3}
    contender = {"algorithm": space.algorithm, "space": name, "values": space.default_values()}
    # NSGA-III's bridge leaves its reference directions to the run; the study freezes the lattice of its population.
    # 91 is a lattice for three objectives and 100 is not: the bridge may run another population than the study's.
    report = vamos.plan_study(_spec({"default": contender}, problems=[problem], seeds=[0], max_evaluations=5_000, pop_size=pop_size))
    assert report.task_count == 1


@pytest.mark.parametrize("algorithm", ["ils", "vns", "sa", "tabu", "ga", "cro"])
def test_a_space_of_permutations_for_one_objective_runs(algorithm: str, tmp_path: Path) -> None:
    name = f"{algorithm}_permutation"
    contender = {"algorithm": algorithm, "space": name, "values": builtin_parameter_space(name).default_values()}
    spec = _spec({"tuned": contender}, problems=["qap_tai12a"], seeds=[0], max_evaluations=400, pop_size=20)
    completed = vamos.create_study(spec, output=tmp_path / "s").run()
    assert completed.status == "completed"


def test_a_grammar_contender_plans_and_runs_the_population_its_configuration_resolves(tmp_path: Path) -> None:
    space = builtin_parameter_space("rvea")
    contender = {"algorithm": "rvea", "space": "rvea", "values": space.default_values()}
    spec = _spec({"rvea": contender}, problems=[{"problem": "dtlz2", "n_obj": 3}], seeds=[0], max_evaluations=400, pop_size=100)
    expected = config_from_assignment(space.variant, {**space.default_values(), "pop_size": 100, "n_obj": 3}).to_dict()["pop_size"]

    report = vamos.plan_study(spec)

    # The configuration's population, not the study's, sizes the default the configuration applies over.
    assert report.population_sizes == (expected,)
    resolved = _resolved(report.plan.tasks[0])
    assert resolved["algorithm"]["config"]["pop_size"] == resolved["population"]["initial_size"] == expected
    completed = vamos.create_study(spec, output=tmp_path / "s").run()
    assert completed.status == "completed"
    assert completed.summarize().rows[0].population_size == expected


def test_a_grammar_space_of_another_encoding_is_refused() -> None:
    values = builtin_parameter_space("nsgaii_binary").default_values()
    with pytest.raises(UnresolvedStudyTaskError) as caught:
        vamos.plan_study(_spec({"binary": {"algorithm": "nsgaii", "space": "nsgaii_binary", "values": values}}))
    assert caught.value.field == "$.matrix[0].algorithm"


def test_a_contender_can_use_any_built_in_operator(tmp_path: Path) -> None:
    # VAMOS 1.6.0 and earlier refused BLX-alpha, as every operator that no algorithm has by default.
    values = {key: value for key, value in TUNED.items() if key != "sbx_distribution_index"}
    values.update({"crossover": "blx_alpha", "crossover_alpha": 0.5})
    spec = _spec({"blx": {"algorithm": "nsgaii", "space": "nsgaii", "values": values}})
    completed = vamos.create_study(spec, output=tmp_path / "study").run()
    assert completed.status == "completed"
    row = completed.summarize().rows[0]
    assert row.run_manifest_path is not None
    run = completed.root / Path(row.run_manifest_path).parent
    assert vamos.load_result(run).manifest.resolved_spec["operators"]["crossover"]["component_id"] == "vamos.operator:blx_alpha@1"
    assert vamos.reproduce(run, output=tmp_path / "replay").exact is True


def test_a_configuration_with_an_operator_replay_does_not_support_is_refused() -> None:
    config = {
        "pop_size": 20,
        "crossover": ["my_crossover", {"prob": 0.9}],
        "mutation": ["pm", {"prob": 0.1}],
        "selection": ["tournament", {}],
    }
    with pytest.raises(UnresolvedStudyTaskError) as caught:
        vamos.plan_study(_spec({"mine": {"algorithm": "nsgaii", "config": config}}))
    assert (caught.value.reason, caught.value.field) == ("UNAVAILABLE_COMPONENT", "$.matrix[0].operators.crossover")


def test_stored_contenders_load_unchanged(tmp_path: Path) -> None:
    spec = _spec({"tuned": {"algorithm": "nsgaii", "space": "nsgaii", "values": TUNED}, "de": DE})
    created = vamos.create_study(spec, output=tmp_path / "s")
    stored = json.loads((tmp_path / "s" / "study-spec.json").read_text(encoding="utf-8"))

    assert list(stored["matrix"]["algorithms"]) == ["de", "tuned"]
    loaded = vamos.load_study(tmp_path / "s")
    assert loaded.spec == created.spec
    assert vamos.plan_study(loaded.spec).plan_id == created.plan_id
    assert [row.contender for row in loaded.summarize().rows] == ["de", "de", "tuned", "tuned"]


def test_list_form_rows_are_named_after_their_algorithm(tmp_path: Path) -> None:
    created = vamos.create_study(_spec(["nsgaii", "auto"], seeds=[0]), output=tmp_path / "s")
    assert [(row.contender, row.algorithm_id) for row in created.summarize().rows] == [
        ("nsgaii", "vamos.algorithm:nsgaii@1"),
        ("auto", "vamos.algorithm:nsgaii@1"),
    ]


def test_cli_plans_and_creates_contenders_from_json(tmp_path: Path) -> None:
    fields = {
        "problems": ["zdt1"],
        "algorithms": {"de": DE, "tuned": {"algorithm": "nsgaii", "space": "nsgaii", "values": TUNED}},
        "seeds": [0],
        "max_evaluations": 24,
        "pop_size": 8,
        "engine": "numpy",
    }
    config = tmp_path / "study.json"
    config.write_text(json.dumps(fields), encoding="utf-8")

    def command(*args: str) -> dict[str, Any]:
        completed = subprocess.run(
            [sys.executable, "-m", "vamos.experiment.cli.main", "study", *args, "--json"],
            cwd=tmp_path,
            env=os.environ.copy(),
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=120,
            check=False,
        )
        assert completed.returncode == 0, completed.stderr
        return dict(json.loads(completed.stdout))

    expected = vamos.plan_study(vamos.StudySpec(**fields))
    planned = command("plan", str(config))
    created = command("create", str(config), "--output", "s")

    assert planned["plan_id"] == created["plan_id"] == expected.plan_id
    assert [row.contender for row in vamos.load_study(tmp_path / "s").summarize().rows] == ["de", "tuned"]


@pytest.mark.parametrize("name", ["auto", "AUTO", " Auto "])
def test_auto_is_not_a_contender_name(name: str) -> None:
    # "auto" names automatic algorithm selection in the list form; a contender of that name would share its label
    # in the summary readers, which show list-form "auto" rows under the algorithm they resolved.
    algorithms = {name: {"algorithm": "nsgaii"}, "nsgaii": {"algorithm": "nsgaii", "config": {"crossover": ["de", {}]}}}
    with pytest.raises(InvalidStudySpecError) as caught:
        _spec(algorithms)
    assert caught.value.reason == "CONTENDER_NAME_COLLISION"
    assert caught.value.field == f"algorithms.{name}"


def test_list_form_auto_rows_keep_the_algorithm_they_resolved(tmp_path: Path) -> None:
    pytest.importorskip("pandas")
    from vamos.experiment.study_analysis import SummarySource, derive_summary_rows
    from vamos.ux.analysis.tuning_viz import study_summary_to_dataframe

    completed = vamos.create_study(_spec(["auto"], seeds=[0]), output=tmp_path / "s").run()
    summary = completed.summarize()

    assert [row.contender for row in summary.rows] == ["auto"]
    assert list(study_summary_to_dataframe(summary)["algorithm"]) == ["nsgaii"]
    assert [row["algorithm"] for row in derive_summary_rows([SummarySource(completed.root, summary, {})])] == ["nsgaii"]


@pytest.mark.parametrize("algorithm", ["moead", "pps"])
def test_each_contender_names_the_riesz_set_of_its_own_population(algorithm: str) -> None:
    from vamos.engine.algorithm.components.weight_vectors import vector_digest
    from vamos.engine.reference_directions import riesz_energy

    # Neither 100 nor 110 is a Das-Dennis lattice size for three objectives (91 and 105 are), so each runs a Riesz set.
    algorithms = {"small": {"algorithm": algorithm}, "large": {"algorithm": algorithm, "config": {"pop_size": 110}}}
    spec = _spec(algorithms, problems=[{"problem": "dtlz2", "n_obj": 3}], seeds=[0], max_evaluations=400, pop_size=100)

    resolved = {task.plan_index: _resolved(task)["algorithm"] for task in vamos.plan_study(spec).plan.tasks}

    # Contenders are ordered by name: "large" (110 individuals) then "small" (the study's 100).
    for index, size in ((0, 110), (1, 100)):
        assert resolved[index]["config"]["pop_size"] == size
        assert resolved[index]["config"]["weight_vectors"] == {"path": None, "divisions": None, "method": "riesz_energy", "seed": 0}
        record = resolved[index]["resolution"]["weight_vectors"]
        assert (record["vectors"], record["sha256"]) == (size, vector_digest(riesz_energy(3, size, seed=0)))
