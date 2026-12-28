"""The ``("any", {...})`` termination: a run stops at the first criterion met, on exact evaluation counts."""

from __future__ import annotations

import itertools
from typing import Any

import numpy as np
import pytest

import vamos
from vamos.engine.algorithm.catalog import ENABLED_ALGORITHMS, runs_on
from vamos.engine.algorithm.components.termination import parse_termination
from vamos.engine.hooks.live_viz import NoOpLiveVisualization
from vamos.exceptions import ConfigurationError

# ILS and SA, for permutations and binary variables, are tested in test_ils.py and test_sa.py.
SINGLE_OBJECTIVE = tuple(name for name in ENABLED_ALGORITHMS if runs_on(name, n_obj=1, encoding="real"))
BI_OBJECTIVE = tuple(name for name in ENABLED_ALGORITHMS if runs_on(name, n_obj=2, encoding="real"))


def _sphere(**kwargs: Any) -> Any:
    return vamos.make_problem(
        lambda X: np.sum((X - 0.3) ** 2, axis=1),
        **{"n_var": 4, "n_obj": 1, "xl": 0.0, "xu": 1.0, "vectorized": True, "encoding": "real", "name": "sphere", **kwargs},
    )


def _plateau() -> Any:
    """An objective that never improves on its first value."""
    return vamos.make_problem(
        lambda X: np.ones(X.shape[0]), n_var=4, n_obj=1, xl=0.0, xu=1.0, vectorized=True, encoding="real", name="plateau"
    )


def _run(problem: Any, criteria: Any, algorithm: str = "nsgaii", **kwargs: Any) -> vamos.OptimizationResult:
    return vamos.optimize(problem, algorithm=algorithm, termination=("any", criteria), pop_size=20, seed=1, engine="numpy", **kwargs)


@pytest.mark.parametrize("algorithm", SINGLE_OBJECTIVE)
def test_every_algorithm_stops_at_a_target(algorithm: str) -> None:
    result = _run(_sphere(), {"max_evaluations": 20000, "target": 0.05}, algorithm)

    assert result.meta["stopped_by"] == "target"
    assert result.incumbent is not None and result.incumbent["value"] <= 0.05
    # It stops at the end of the generation that reached the target (CCMO's has two populations).
    assert result.incumbent["evaluations"] <= result.data["evaluations"] < 20000


@pytest.mark.parametrize("algorithm", SINGLE_OBJECTIVE)
def test_every_algorithm_stops_when_it_stagnates(algorithm: str) -> None:
    result = _run(_plateau(), {"max_evaluations": 5000, "stagnation": 200}, algorithm)

    assert result.meta["stopped_by"] == "stagnation"
    assert result.incumbent is not None and result.incumbent["evaluations"] == 1
    # The first check after 200 evaluations without improvement: at most one generation of two populations later.
    assert 201 <= result.data["evaluations"] <= 241


def test_the_target_is_checked_after_each_generation() -> None:
    result = _run(_sphere(), {"max_evaluations": 4000, "target": 0.05}, trace=True)

    assert result.trace is not None
    reached = result.trace.evaluations_to(0.05)
    assert reached is not None and result.data["evaluations"] == 20 * int(np.ceil(reached / 20))


def test_a_target_needs_a_feasible_solution() -> None:
    # Every solution violates the constraint, and the objective alone is below the target from the start.
    problem = _sphere(constraints=lambda X: np.ones(X.shape[0]), n_constraints=1)
    result = _run(problem, {"max_evaluations": 200, "target": 100.0})

    assert result.meta["stopped_by"] == "max_evaluations" and result.data["evaluations"] == 200


def test_small_improvements_do_not_delay_stagnation() -> None:
    problem = _sphere()
    strict = _run(problem, {"max_evaluations": 20000, "stagnation": 400})
    tolerant = _run(problem, {"max_evaluations": 20000, "stagnation": {"evaluations": 400, "min_improvement": 0.01}})

    assert tolerant.meta["stopped_by"] == "stagnation"
    assert tolerant.data["evaluations"] < strict.data["evaluations"]


def test_the_first_criterion_met_stops_the_run() -> None:
    assert _run(_sphere(), {"max_evaluations": 100, "target": -1.0}).data["evaluations"] == 100
    by_generations = _run(_sphere(), {"max_evaluations": 1000, "n_gen": 3})
    assert by_generations.data["evaluations"] == 60 and by_generations.meta["stopped_by"] == "max_evaluations"
    only_generations = _run(_sphere(), {"n_gen": 3, "target": -1.0})
    assert only_generations.data["evaluations"] == 60 and only_generations.meta["stopped_by"] == "n_gen"


@pytest.mark.parametrize(("algorithm", "problem"), [*((name, "zdt1") for name in BI_OBJECTIVE), ("de", "sphere"), ("shade", "sphere")])
def test_budgets_combine_for_every_algorithm(algorithm: str, problem: str) -> None:
    alone = vamos.optimize(problem, algorithm=algorithm, max_evaluations=130, pop_size=20, seed=1, engine="numpy")
    combined = _run(problem, {"max_evaluations": 130, "n_gen": 50}, algorithm)

    np.testing.assert_array_equal(combined.F, alone.F)
    assert combined.data["evaluations"] == alone.data["evaluations"] == 130


def test_a_hypervolume_target_combines_with_a_budget() -> None:
    hv = {"target_value": 1.0, "reference_point": [11.0, 11.0]}
    reached = _run("zdt1", {"hv": hv, "max_evaluations": 400})
    missed = _run("zdt1", {"hv": {**hv, "target_value": 1000.0}, "n_gen": 4})

    assert reached.meta["stopped_by"] == "hv" and reached.data["evaluations"] == 20
    assert missed.meta["stopped_by"] == "n_gen" and missed.data["evaluations"] == 80


def test_a_time_limit_combines_and_makes_the_run_not_reproducible(monkeypatch: pytest.MonkeyPatch) -> None:
    from vamos.experiment import time_limit

    ticks = itertools.count()
    monkeypatch.setattr(time_limit, "_clock", lambda: float(next(ticks)))
    result = _run(_sphere(), {"max_time": 3, "target": -1.0})

    assert result.meta["stopped_by"] == "max_time" and result.meta["time_limit_reached"] is True
    assert result.data["evaluations"] == 60
    assert result.meta["run_artifact_resolved_spec"]["determinism"]["declared"] is False


def test_the_callback_of_the_user_can_stop_first() -> None:
    class Stopper(NoOpLiveVisualization):
        generations = 0

        def on_generation(self, generation: int, F: Any = None, X: Any = None, stats: Any = None) -> None:
            self.generations += 1

        def should_stop(self) -> bool:
            return self.generations >= 2

    result = _run(_sphere(), {"max_evaluations": 400, "target": -1.0}, live_viz=Stopper())

    assert result.meta["stopped_by"] == "callback" and result.data["evaluations"] == 40


@pytest.mark.parametrize("algorithm", SINGLE_OBJECTIVE)
@pytest.mark.parametrize(
    "termination",
    [
        ("max_evaluations", 80),
        ("any", {"max_evaluations": 80, "target": -1.0}),
        ("any", {"max_evaluations": 80, "max_time": 1000}),
        ("max_time", {"seconds": 1000, "max_evaluations": 80}),
    ],
    ids=["max_evaluations", "any", "any-with-time", "max_time"],
)
def test_a_callback_receives_only_the_arguments_that_the_algorithm_passes(algorithm: str, termination: Any) -> None:
    class Recorder:
        final: Any = None

        def on_start(self, ctx: Any) -> None:
            self.started = ctx is not None

        def on_generation(self, generation: int, F: Any = None, **others: Any) -> None:
            self.last = generation

        def on_end(self, final_F: Any) -> None:
            self.final = final_F

    callback = Recorder()
    vamos.optimize(_sphere(), algorithm=algorithm, termination=termination, pop_size=20, seed=1, engine="numpy", live_viz=callback)

    assert callback.started and callback.last >= 1 and callback.final is not None


@pytest.mark.parametrize(
    ("termination", "message"),
    [
        (("target", 0.1), "needs a budget"),
        (("stagnation", 100), "needs a budget"),
        (("any", {}), "mapping"),
        (("any", [("max_evaluations", 100)]), "mapping"),
        (("any", {"target": 0.1}), "so that the run ends"),
        (("any", {"max_evaluations": 100, "tolerance": 0.1}), "tolerance"),
        (("any", {"max_evaluations": 0, "target": 0.1}), "positive integer"),
        (("any", {"max_evaluations": 100, "target": float("nan")}), "finite"),
        (("any", {"max_evaluations": 100, "target": True}), "finite"),
        (("any", {"max_evaluations": 100, "stagnation": 0}), "positive integer"),
        (("any", {"max_evaluations": 100, "stagnation": {"min_improvement": 0.1}}), "takes evaluations"),
        (("any", {"max_evaluations": 100, "stagnation": {"evaluations": 10, "min_improvement": -1.0}}), "negative"),
        (("any", {"max_evaluations": 100, "hv": 0.5}), "mapping"),
        (("any", {"max_evaluations": 10, "target": 0.1}), "pop_size"),
    ],
)
def test_invalid_criteria_are_rejected_before_the_run(termination: Any, message: str) -> None:
    with pytest.raises(ConfigurationError, match=message):
        vamos.optimize(_sphere(), algorithm="nsgaii", termination=termination, pop_size=20, seed=1)


@pytest.mark.parametrize("criterion", [{"target": 0.1}, {"stagnation": 100}])
def test_the_best_solution_needs_one_objective(criterion: dict[str, Any]) -> None:
    with pytest.raises(ConfigurationError, match="one objective"):
        _run("zdt1", {"max_evaluations": 100, **criterion})


def test_an_algorithm_run_directly_names_the_criteria_of_optimize() -> None:
    assert parse_termination(("any", {"max_evaluations": 500, "n_gen": 10}), "NSGA-II", 20) == (200, None)
    with pytest.raises(ValueError, match="criteria of vamos.optimize"):
        parse_termination(("any", {"max_evaluations": 500, "target": 0.1}), "NSGA-II", 20)
