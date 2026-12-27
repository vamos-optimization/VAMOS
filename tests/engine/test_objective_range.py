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
        *("ccmo", "cmaes", "cmoeams", "de", "ga", "gde3", "ibea", "ils", "lshade", "moead", "nsgaii"),
        *("paes", "pesa2", "pps", "pso", "sa", "shade", "smpso", "spea2", "tabu", "top", "vns"),
    }
    assert {name for name, limits in ranges.items() if limits.maximum is not None} == {
        "cmaes",
        "de",
        "ils",
        "ga",
        "lshade",
        "pso",
        "sa",
        "shade",
        "tabu",
        "vns",
    }
    assert ranges["de"] == ranges["ils"] == ObjectiveRange(1, 1)
    assert objective_range(" NSGAII ") == ranges["nsgaii"]


def test_an_unknown_algorithm_has_no_range() -> None:
    with pytest.raises(InvalidAlgorithmError):
        objective_range("my_plugin")


def test_a_maximum_is_checked_before_the_run() -> None:
    with pytest.raises(ConfigurationError, match="DE takes at most 1 objective; the problem has 2") as error:
        vamos.optimize("zdt1", algorithm="de", max_evaluations=100, pop_size=10)
    assert error.value.details["maximum"] == 1

    spec = vamos.StudySpec(problems=["zdt1"], algorithms=["de"], seeds=[1], max_evaluations=100, pop_size=10)
    with pytest.raises(UnresolvedStudyTaskError, match="UNSUPPORTED_OBJECTIVE_COUNT") as planned:
        vamos.plan_study(spec)
    assert "n_obj <= 1" in str(planned.value)


def test_what_the_catalogue_knows_about_a_problem() -> None:
    assert catalog.runs_on("nsgaii", n_obj=2, encoding="permutation") and not catalog.runs_on("nsgaiii", n_obj=1, encoding="real")
    assert catalog.runs_on("de", n_obj=1, encoding="real") and not catalog.runs_on("de", n_obj=2, encoding="real")
    assert not catalog.runs_on("de", n_obj=1, encoding="binary") and catalog.runs_on("ils", n_obj=1, encoding="binary")
    assert catalog.runs_on("smpso", n_obj=2, encoding="mixed") and not catalog.runs_on("smpso", n_obj=2, encoding="permutation")
    assert catalog.runs_on("my_plugin", n_obj=1, encoding="mixed")


@pytest.mark.parametrize("problem", ["zdt1", "bin_knapsack", "int_alloc", "mixed_design", "tsp6", "sphere", "tsp_kroa100"])
def test_every_built_in_algorithm_runs_on_the_problems_it_is_meant_for_and_on_no_other(problem: str) -> None:
    instance = vamos.make_problem_selection(problem).instantiate()
    for name in catalog.ENABLED_ALGORITHMS:
        sizes = {} if name in catalog.POPULATION_FREE_ALGORITHMS else {"pop_size": 10}
        if catalog.runs_on(name, n_obj=instance.n_obj, encoding=instance.encoding):
            assert vamos.optimize(problem, algorithm=name, max_evaluations=40, seed=1, engine="numpy", **sizes).data["evaluations"] == 40
        else:
            with pytest.raises(ValueError):
                vamos.optimize(problem, algorithm=name, max_evaluations=40, seed=1, engine="numpy", **sizes)
