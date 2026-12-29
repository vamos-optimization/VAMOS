"""Assignments saved from the tuning spaces of VAMOS 1.3.0 keep building the configurations they built.

``data/tuning_assignments_1_3_0.json`` holds seeded draws of every space of VAMOS 1.3.0, before the
spaces became YAML grammars, with ``pop_size`` among their parameters and the external archive as
``use_external_archive`` and ``archive_unbounded``, and the configuration that each one built then.
The same draws with the names of VAMOS 1.2.1 (``crossover_eta``, ``selection_pressure``, ...) build
the same configurations too.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from vamos.engine.tuning import config_from_assignment
from vamos.engine.tuning.racing.parameter_names import bridge_assignment

FIXTURE = json.loads((Path(__file__).parent / "data" / "tuning_assignments_1_3_0.json").read_text(encoding="utf-8"))["spaces"]


def _plain(value: object) -> Any:
    return json.loads(json.dumps(value, default=str))


# The fields without effect that VAMOS 2.0 removed. SPEA2's stored selection is always its own binary tournament.
REMOVED_IN_2_0 = {"enforce_ref_dirs", "pop_size_auto", "replacement_size"}
REMOVED_BY_ALGORITHM = {"spea2": {"selection"}, "agemoea": {"track_genealogy"}, "rvea": {"track_genealogy"}}


def _same_fields(name: str, built: dict[str, Any], stored: dict[str, Any]) -> dict[str, tuple[Any, Any]]:
    """The stored fields that the new configuration gives another value (fields added since 1.3.0 are not compared)."""
    removed = REMOVED_IN_2_0 | REMOVED_BY_ALGORITHM.get(name.split("_")[0], set())
    assert not removed & built.keys()
    return {key: (value, built.get(key)) for key, value in stored.items() if key not in removed and built.get(key) != value}


def _built(name: str, assignment: dict[str, Any], stored: dict[str, Any]) -> dict[str, Any]:
    """The configuration an assignment builds now, with the population that VAMOS 1.3.0 ran.

    VAMOS 1.6.0: MOEA/D and RVEA run their sampled population with three or more objectives,
    which has weight or reference vectors (the Riesz s-energy set), where VAMOS 1.3.0 ran the largest
    lattice up to it. With the population of 1.3.0, a lattice size, the assignment builds the
    configuration of 1.3.0.
    """
    built = _plain(config_from_assignment(name, dict(assignment)).to_dict())
    if name.startswith(("moead", "rvea")) and built["pop_size"] != stored["pop_size"]:
        assert built["pop_size"] == assignment["pop_size"], assignment
        if name.startswith("rvea"):
            assert built["reference_vectors"] == {"path": None, "divisions": None, "method": "riesz_energy", "seed": 0}
        built = _plain(config_from_assignment(name, {**assignment, "pop_size": stored["pop_size"]}).to_dict())
    return built


@pytest.mark.parametrize("name", sorted(FIXTURE))
def test_an_assignment_of_1_3_0_builds_the_same_configuration(name: str) -> None:
    for entry in FIXTURE[name]:
        built = _built(name, entry["assignment"], entry["config"])
        assert _same_fields(name, built, entry["config"]) == {}, entry["assignment"]


@pytest.mark.parametrize("name", sorted(FIXTURE))
def test_the_same_assignment_with_the_names_of_1_2_1_builds_it_too(name: str) -> None:
    for entry in FIXTURE[name]:
        earlier = bridge_assignment(entry["assignment"])
        built = _built(name, earlier, entry["config"])
        assert _same_fields(name, built, entry["config"]) == {}, earlier


# Spaces added after VAMOS 1.3.0, of which no assignment was saved then.
ADDED_AFTER_1_3_0 = {
    "pps",
    "paes",
    "paes_binary",
    "paes_integer",
    "paes_permutation",
    "paes_mixed",
    "gde3",
    *(f"pesa2{suffix}" for suffix in ("", "_binary", "_integer", "_permutation", "_mixed")),
}


def test_the_fixture_covers_every_space_with_its_population() -> None:
    from vamos.engine.tuning.racing import bridge_spaces

    spaces = {name[len("build_") : -len("_config_space")] for name in bridge_spaces.__all__ if name.startswith("build_")}
    assert ADDED_AFTER_1_3_0 <= spaces
    assert sorted(FIXTURE) == sorted(spaces - ADDED_AFTER_1_3_0)
    assert all("pop_size" in entry["assignment"] for entries in FIXTURE.values() for entry in entries)
