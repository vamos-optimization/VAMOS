"""The numbers of objectives that each built-in algorithm runs with."""

from __future__ import annotations

import pytest

import vamos
from vamos.algorithms import ObjectiveRange, objective_range
from vamos.engine.algorithm import catalog
from vamos.exceptions import ConfigurationError, InvalidAlgorithmError
from vamos.experiment.study.errors import UnresolvedStudyTaskError


def test_the_range_of_every_built_in_algorithm() -> None:
    ranges = {name: objective_range(name) for name in catalog.ENABLED_ALGORITHMS}

    assert ranges["nsgaii"] == ObjectiveRange(1, None) and ranges["nsgaiii"] == ObjectiveRange(2, None)
    assert {name for name, limits in ranges.items() if limits.minimum == 1} == {
        *("ccmo", "cmoeams", "gde3", "ibea", "moead", "nsgaii"),
        *("paes", "pesa2", "pps", "smpso", "spea2", "top"),
    }
    assert objective_range(" NSGAII ") == ranges["nsgaii"]


def test_an_unknown_algorithm_has_no_range() -> None:
    with pytest.raises(InvalidAlgorithmError):
        objective_range("my_plugin")


def test_a_maximum_is_checked_before_the_run(monkeypatch: pytest.MonkeyPatch) -> None:
    # No built-in algorithm has a maximum yet, so one is given to NSGA-II.
    monkeypatch.setitem(catalog.ALGORITHM_MAX_OBJECTIVES, "nsgaii", 1)

    with pytest.raises(ConfigurationError, match="NSGA-II takes at most 1 objective; the problem has 2") as error:
        vamos.optimize("zdt1", algorithm="nsgaii", max_evaluations=100, pop_size=10)
    assert error.value.details["maximum"] == 1

    spec = vamos.StudySpec(problems=["zdt1"], algorithms=["nsgaii"], seeds=[1], max_evaluations=100, pop_size=10)
    with pytest.raises(UnresolvedStudyTaskError, match="UNSUPPORTED_OBJECTIVE_COUNT") as planned:
        vamos.plan_study(spec)
    assert "n_obj <= 1" in str(planned.value)
