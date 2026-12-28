"""A StudySpec written with the plain forms plans exactly as VAMOS 1.5.3 planned it.

``plain_spec_identities_1_5_3.json`` was recorded once with VAMOS 1.5.3 and is never regenerated: for
each spec it holds the stored intent (``study-spec.json`` without its identity), every task's requested
run and the identities of the plan. The resolved spec names the installed NumPy version, so both sides
replace it with a placeholder before hashing; any other change of a resolved spec changes an identity.
VAMOS 2.0 removed fields without effect and changed the default aggregation of MOEA/D; the test puts back the value
that VAMOS 1.5.3 recorded.
"""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

import vamos
from vamos.experiment.artifacts.jsonio import canonical_json_bytes
from vamos.experiment.artifacts.models import deep_thaw

FIXTURE = Path(__file__).with_name("plain_spec_identities_1_5_3.json")
CASES: dict[str, Any] = json.loads(FIXTURE.read_text(encoding="utf-8"))["cases"]


# The fields without effect that VAMOS 1.5.3 recorded in every default configuration and VAMOS 2.0 does not have.
REMOVED_IN_2_0 = {
    "vamos.algorithm:nsgaii@1": {"replacement_size": None},
    "vamos.algorithm:nsgaiii@1": {"enforce_ref_dirs": True, "pop_size_auto": True},
    "vamos.algorithm:agemoea@1": {"track_genealogy": False},
    "vamos.algorithm:rvea@1": {"track_genealogy": False},
}

# The default values that VAMOS 2.0 changed: the new one and the one that VAMOS 1.5.3 recorded.
CHANGED_IN_2_0 = {
    "vamos.algorithm:moead@1": {"aggregation": (["tchebycheff", {}], ["pbi", {"theta": 5.0}])},
}


def _recorded_request(task: dict[str, Any]) -> Any:
    """The requested run that VAMOS 1.5.3 recorded, without the fields that VAMOS 2.0 removed."""
    requested = copy.deepcopy(task["requested_run"])
    for algorithm, config in requested.get("algorithms", {}).items():
        for name, value in REMOVED_IN_2_0.get(f"vamos.algorithm:{algorithm}@1", {}).items():
            if name in config:
                assert config.pop(name) == value
    return requested


def _normalized_task_id(resolved: Any) -> str:
    value = copy.deepcopy(deep_thaw(resolved))
    removed = REMOVED_IN_2_0.get(value["algorithm"]["component_id"], {})
    assert not removed.keys() & value["algorithm"]["config"].keys()
    value["algorithm"]["config"].update(removed)
    for name, (current, recorded) in CHANGED_IN_2_0.get(value["algorithm"]["component_id"], {}).items():
        assert value["algorithm"]["config"][name] == current
        value["algorithm"]["config"][name] = recorded
    value["backend"]["kernel"]["resolution"]["version"] = "<kernel-version>"
    return "sha256:" + hashlib.sha256(canonical_json_bytes(value)).hexdigest()


def test_fixture_was_recorded_by_vamos_1_5_3() -> None:
    document = json.loads(FIXTURE.read_text(encoding="utf-8"))
    assert document["producer_version"] == "1.5.3"
    assert len(CASES) == 5


@pytest.mark.parametrize("name", sorted(CASES))
def test_plain_spec_plans_to_the_1_5_3_identities(name: str) -> None:
    case = CASES[name]
    spec = vamos.StudySpec(**case["spec"])
    report = vamos.plan_study(spec)

    assert canonical_json_bytes(spec.as_intent_dict()) == canonical_json_bytes(case["intent"])
    tasks = sorted(report.plan.tasks, key=lambda task: task.plan_index)
    assert [task.plan_index for task in tasks] == [task["plan_index"] for task in case["tasks"]]
    assert [deep_thaw(task.requested_run) for task in tasks] == [_recorded_request(task) for task in case["tasks"]]
    normalized = [_normalized_task_id(task.resolved_run_spec) for task in tasks]
    assert normalized == [task["normalized_task_id"] for task in case["tasks"]]
    plan_id = "sha256:" + hashlib.sha256(canonical_json_bytes(sorted(normalized))).hexdigest()
    assert plan_id == case["normalized_plan_id"]
