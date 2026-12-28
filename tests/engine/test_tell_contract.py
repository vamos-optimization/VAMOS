"""``tell`` takes the evaluation forms that the protocol documents, and rejects a malformed one without side effects."""

from __future__ import annotations

from collections.abc import Callable
from inspect import signature
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from vamos import algorithms
from vamos.engine.algorithm.catalog import ENABLED_ALGORITHMS
from vamos.engine.algorithm.registry import resolve_algorithm
from vamos.foundation.eval.backends import SerialEvalBackend
from vamos.foundation.kernel.registry import resolve_kernel
from vamos.foundation.problem.registry import make_problem_selection

from ._one_objective import ONE_OBJECTIVE, one_objective_problem

CONFIGS = {name.removesuffix("Config").lower(): getattr(algorithms, name) for name in dir(algorithms) if name.endswith("Config")}
BUDGET = 90
POP_SIZE = 20
SEED = 3
Form = Callable[[np.ndarray, np.ndarray | None], Any]

FORMS: dict[str, Form] = {
    "object": lambda F, G: SimpleNamespace(F=F, G=G),
    "mapping": lambda F, G: {"F": F, "G": G},
    "lists": lambda F, G: {"F": F.tolist(), "G": None if G is None else G.tolist()},
}
# Forms without constraint values, for a problem without them or an algorithm that ignores them.
FORMS_WITHOUT_G: dict[str, Form] = {
    "object": lambda F, G: SimpleNamespace(F=F),
    "mapping": lambda F, G: {"F": F},
    "array": lambda F, G: F,
}


def _problem(name: str, *, constrained: bool = False) -> Any:
    if name in ONE_OBJECTIVE:
        return one_objective_problem(name, 0.6 if constrained else None)
    return make_problem_selection("osyczka2" if constrained else "zdt1").instantiate()


def _algorithm(name: str, problem: Any, engine: str = "numpy", **fields: Any) -> Any:
    default = CONFIGS[name].default
    known = {"pop_size": POP_SIZE, "n_var": problem.n_var, "n_obj": problem.n_obj}
    config = default(**{key: known[key] for key in known if key in signature(default).parameters}).to_dict()
    return resolve_algorithm(name)({**config, **fields}, kernel=resolve_kernel(engine))


def _evaluate(problem: Any, X: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
    evaluated = SerialEvalBackend().evaluate(X, problem)
    return evaluated.F, evaluated.G


def _ask_tell(algorithm: Any, problem: Any, form: Form, malformed: list[Form] | None = None) -> dict[str, Any]:
    algorithm.initialize(problem, ("max_evaluations", BUDGET), SEED)
    while not algorithm.should_terminate():
        F, G = _evaluate(problem, np.array(algorithm.ask()))
        for wrong in malformed or []:
            with pytest.raises(ValueError):
                algorithm.tell(wrong(F, G))
        algorithm.tell(form(F, G))
    return algorithm.result()


def _assert_same(result: dict[str, Any], expected: dict[str, Any]) -> None:
    np.testing.assert_array_equal(result["X"], expected["X"])
    np.testing.assert_array_equal(result["F"], expected["F"])
    assert result["evaluations"] == expected["evaluations"]


def _run(name: str, problem: Any, engine: str = "numpy", **fields: Any) -> dict[str, Any]:
    return _algorithm(name, problem, engine, **fields).run(problem, ("max_evaluations", BUDGET), SEED)


@pytest.mark.parametrize("form", FORMS_WITHOUT_G.values(), ids=FORMS_WITHOUT_G.keys())
@pytest.mark.parametrize("name", ENABLED_ALGORITHMS)
def test_objectives_alone_are_enough_without_constraints(name: str, form: Form) -> None:
    problem = _problem(name)
    _assert_same(_ask_tell(_algorithm(name, problem), problem, form), _run(name, problem))


@pytest.mark.parametrize("form", FORMS.values(), ids=FORMS.keys())
@pytest.mark.parametrize("name", ENABLED_ALGORITHMS)
def test_constraints_reach_the_algorithm_in_every_form(name: str, form: Form) -> None:
    problem = _problem(name, constrained=True)
    _assert_same(_ask_tell(_algorithm(name, problem), problem, form), _run(name, problem))


@pytest.mark.parametrize("form", FORMS_WITHOUT_G.values(), ids=FORMS_WITHOUT_G.keys())
@pytest.mark.parametrize("name", ["moead", "nsgaiii", "smsemoa"])
def test_constraints_can_be_left_out_when_they_are_ignored(name: str, form: Form) -> None:
    problem = make_problem_selection("osyczka2").instantiate()
    algorithm = _algorithm(name, problem, constraint_mode="none")
    _assert_same(_ask_tell(algorithm, problem, form), _run(name, problem, constraint_mode="none"))


@pytest.mark.parametrize("name", ["moead", "smsemoa", "paes"])
def test_the_values_of_one_solution_can_be_flat(name: str) -> None:
    problem = make_problem_selection("osyczka2").instantiate()
    fields = {"batch_size": 1} if name == "moead" else {}
    flat = _ask_tell(_algorithm(name, problem, **fields), problem, lambda F, G: SimpleNamespace(F=F[0], G=G[0]))
    _assert_same(flat, _run(name, problem, **fields))


@pytest.mark.parametrize("name", ENABLED_ALGORITHMS)
def test_a_malformed_result_changes_nothing(name: str) -> None:
    """Each step rejects every malformed result and then takes the right one, as if they had not arrived."""
    problem = _problem(name, constrained=True)
    complete = FORMS["object"]
    malformed: list[Form] = [
        lambda F, G: complete(np.vstack([F, F[:1]]), np.vstack([G, G[:1]])),
        lambda F, G: complete(F[:-1], G[:-1]),
        lambda F, G: complete(np.hstack([F, F[:, :1]]), G),
        lambda F, G: complete(F[:, :-1], G),
        lambda F, G: complete(F, None),
        lambda F, G: complete(F, G[:, :-1]),
        lambda F, G: complete(F, np.vstack([G, G[:1]])),
        lambda F, G: {"G": G},
    ]
    _assert_same(_ask_tell(_algorithm(name, problem), problem, complete, malformed), _run(name, problem))


@pytest.mark.parametrize("name", ENABLED_ALGORITHMS)
def test_tell_needs_a_pending_ask(name: str) -> None:
    problem = _problem(name)
    algorithm = _algorithm(name, problem)
    with pytest.raises(RuntimeError):
        algorithm.tell(np.zeros((1, problem.n_obj)))
    algorithm.initialize(problem, ("max_evaluations", BUDGET), SEED)
    F, _ = _evaluate(problem, np.array(algorithm.ask()))
    algorithm.tell(F)
    with pytest.raises(RuntimeError):
        algorithm.tell(F)


@pytest.mark.parametrize("problem_name", ["zdt1", "osyczka2"])
@pytest.mark.parametrize("batch_size", [1, 7])
def test_moead_takes_the_same_forms_with_its_compiled_step(problem_name: str, batch_size: int) -> None:
    pytest.importorskip("numba")
    problem = make_problem_selection(problem_name).instantiate()
    expected = _run("moead", problem, "numba", batch_size=batch_size)
    for form in (FORMS if problem.n_constraints else FORMS_WITHOUT_G).values():
        _assert_same(_ask_tell(_algorithm("moead", problem, "numba", batch_size=batch_size), problem, form), expected)
