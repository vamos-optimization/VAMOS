"""The quadratic assignment problem: its cost, its moves and the instances of Taillard (1991)."""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from vamos.exceptions import ConfigurationError
from vamos.foundation.kernel.local_moves import neighborhoods
from vamos.foundation.problem.registry import make_problem_selection
from vamos.problems import QuadraticAssignmentProblem


def _costs(problem: QuadraticAssignmentProblem, X: np.ndarray) -> np.ndarray:
    out: dict[str, np.ndarray] = {}
    problem.evaluate(X, out)
    return out["F"][:, 0]


def test_the_cost_adds_every_ordered_pair_of_units() -> None:
    rng = np.random.default_rng(0)
    flows, distances = rng.integers(0, 9, (2, 6, 6))
    x = rng.permutation(6)

    expected = sum(flows[i, k] * distances[x[i], x[k]] for i in range(6) for k in range(6))
    assert _costs(QuadraticAssignmentProblem(flows, distances), x[None, :]).tolist() == [expected]


@pytest.mark.parametrize(("n_var", "cost"), [(5, 12902), (6, 29432), (7, 53976), (8, 77502)])
def test_the_optimal_costs_of_taillards_small_instances(n_var: int, cost: int) -> None:
    """Table 2 of the paper has them, so the generator and the cost are the paper's."""
    every = np.array(list(itertools.permutations(range(n_var))))
    assert _costs(QuadraticAssignmentProblem.taillard(n_var), every).min() == cost


@pytest.mark.parametrize(
    ("cost", "assignment"),
    [
        (224416, (8, 1, 6, 2, 11, 10, 3, 5, 9, 7, 12, 4)),
        (388214, (5, 10, 4, 13, 2, 9, 1, 11, 12, 14, 7, 15, 3, 8, 6)),
        (491812, (12, 2, 6, 7, 4, 8, 14, 5, 11, 3, 16, 13, 17, 9, 1, 10, 15)),
        (703482, (10, 9, 12, 20, 19, 3, 14, 6, 17, 11, 5, 7, 15, 16, 18, 2, 4, 8, 13, 1)),
        (1167256, (9, 4, 6, 11, 5, 1, 15, 10, 14, 3, 17, 12, 19, 18, 23, 8, 21, 2, 22, 7, 16, 20, 24, 25, 13)),
    ],
)
def test_the_optimal_assignments_that_qaplib_publishes(cost: int, assignment: tuple[int, ...]) -> None:
    problem = QuadraticAssignmentProblem.taillard(len(assignment))

    assert _costs(problem, np.array([assignment]) - 1).tolist() == [cost] == [problem.known_optimum.value]


@pytest.mark.parametrize("symmetric", [True, False])
def test_a_swap_is_evaluated_from_its_two_units(symmetric: bool) -> None:
    rng = np.random.default_rng(1)
    flows, distances = rng.integers(0, 50, (2, 9, 9)).astype(float)
    if symmetric:
        flows, distances = flows + flows.T, distances + distances.T
    problem, x = QuadraticAssignmentProblem(flows, distances), rng.permutation(9)
    moves, incremental = neighborhoods()["swap"], problem.incremental("swap")
    assert incremental is not None and problem.incremental("insertion") is None
    state = incremental.initial_state(x, _costs(problem, x[None, :])[0])

    for i, j in itertools.combinations(range(9), 2):
        y = x.copy()
        moves.apply(y, i, j)
        assert incremental.value(x, state, i, j, incremental.data) == _costs(problem, y[None, :])[0]


def test_the_registered_instances() -> None:
    problem = make_problem_selection("qap_tai20a").instantiate()
    assert (problem.n_var, problem.n_obj, problem.encoding) == (20, 1, "permutation")
    assert (problem.known_optimum.value, problem.known_optimum.proven) == (703482.0, True)
    assert not make_problem_selection("qap_tai30a").instantiate().known_optimum.proven
    assert getattr(QuadraticAssignmentProblem.taillard(11), "known_optimum", None) is None


def test_many_assignments_are_evaluated_in_parts(monkeypatch: pytest.MonkeyPatch) -> None:
    problem = QuadraticAssignmentProblem.taillard(12)
    X = np.array([np.random.default_rng(seed).permutation(12) for seed in range(7)])
    whole = _costs(problem, X)
    monkeypatch.setattr("vamos.foundation.problem.qap._CHUNK", 300)

    np.testing.assert_array_equal(_costs(problem, X), whole)


@pytest.mark.parametrize(
    ("flows", "distances", "message"),
    [
        ([[0, 1]], [[0, 1]], "flows must be a square matrix"),
        ([[0, 1], [1, 0]], [[0]], "both must have one row per unit"),
        ([[0, float("nan")], [1, 0]], [[0, 1], [1, 0]], "finite"),
        ([["a"]], [[0]], "matrix of numbers"),
    ],
)
def test_wrong_matrices_are_rejected(flows: list[list[float]], distances: list[list[float]], message: str) -> None:
    with pytest.raises(ConfigurationError, match=message):
        QuadraticAssignmentProblem(flows, distances)


def test_wrong_assignments_and_sizes_are_rejected() -> None:
    problem = QuadraticAssignmentProblem.taillard(5)
    with pytest.raises(ValueError, match="every location from 0 to 4 once"):
        _costs(problem, np.array([[0, 1, 2, 3, 3]]))
    with pytest.raises(ValueError, match="shape"):
        _costs(problem, np.array([[0, 1, 2]]))
    with pytest.raises(ConfigurationError, match="at least 2 units"):
        QuadraticAssignmentProblem.taillard(1)
