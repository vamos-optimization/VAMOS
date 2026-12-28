"""GA: its ranking, its selection, its replacements, the operators of every encoding and its runs."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

import vamos
from vamos.algorithms import GAConfig, NSGAIIConfig
from vamos.engine.algorithm.ga import GA
from vamos.engine.algorithm.ga.ga import fitness_ranks
from vamos.exceptions import ConfigurationError
from vamos.foundation.eval.backends import SerialEvalBackend
from vamos.foundation.kernel.numpy_backend import NumPyKernel

COPY = {"crossover": ("sbx", {"prob": 0.0}), "mutation": ("pm", {"prob": 0.0})}


def _problem(objective: Any = None, **kwargs: Any) -> Any:
    return vamos.make_problem(
        objective or (lambda X: np.sum((X - 0.3) ** 2, axis=1)),
        **{"n_var": 4, "n_obj": 1, "xl": -1.0, "xu": 1.0, "vectorized": True, "encoding": "real", "name": "sphere", **kwargs},
    )


def _config(problem: Any, **settings: Any) -> dict[str, Any]:
    default = GAConfig.default(n_var=problem.n_var, encoding=problem.encoding)
    return GAConfig(**{"pop_size": 10, "crossover": default.crossover, "mutation": default.mutation, **settings}).to_dict()


def _run(problem: Any, budget: int = 1000, seed: int = 1, **settings: Any) -> dict[str, Any]:
    return GA(_config(problem, **settings), NumPyKernel()).run(problem, ("max_evaluations", budget), seed=seed)


def _start(points: Any) -> dict[str, Any]:
    return {"type": "custom", "fn": lambda: np.array(points, dtype=float)}


def _constrained() -> Any:
    return _problem(constraints=lambda X: 0.6 - X[:, :1], n_constraints=1)


# The ranking and the selection of parents.


def test_the_ranking_puts_feasibility_first_and_ties_share_a_place() -> None:
    f, violation = np.array([5.0, 1.0, 5.0, 0.0, 9.0, 0.0]), np.array([0.0, 0.0, 0.0, 2.0, 0.0, 1.0])
    assert fitness_ranks(f, violation).tolist() == [1, 0, 1, 4, 2, 3]
    assert fitness_ranks(np.array([3.0]), np.zeros(1)).tolist() == [0]
    # The same objective with another violation is another place.
    assert fitness_ranks(np.ones(3), np.array([0.5, 0.0, 0.5])).tolist() == [1, 0, 1]


def _copies(problem: Any, **settings: Any) -> tuple[Any, Any]:
    """The population and the parents that a GA selects, seen in children that are copies of them."""
    algorithm = GA(_config(problem, **COPY, **settings), NumPyKernel())
    algorithm.initialize(problem, ("max_evaluations", 5000), seed=1)
    return algorithm.state, algorithm.ask()


def test_a_tournament_of_the_whole_population_always_takes_the_best() -> None:
    for problem in (_problem(), _constrained()):
        state, children = _copies(problem, selection=("tournament", {"size": 10}), offspring_size=40)
        best = np.lexsort((state.F[:, 0], state.V))[0]
        assert (children == state.X[best]).all()
        # The best objective is that of an infeasible solution in the second problem.
        assert (state.F[:, 0].argmin() == best) == (problem.n_constraints == 0)


@pytest.mark.parametrize(
    ("selection", "share"),
    [(("tournament", {"size": 2}), 0.2), (("tournament", {"size": 4}), 0.4), (("tournament", {}), 0.2), (("random", {}), 0.1)],
)
def test_the_best_solution_is_a_parent_as_often_as_its_selection_says(selection: Any, share: float) -> None:
    # A tournament draws different contenders, so the best of 10 solutions takes part in size/10 of them, and wins.
    state, children = _copies(_problem(), selection=selection, offspring_size=4000)
    taken = (children == state.X[state.F[:, 0].argmin()]).all(axis=1).mean()
    assert taken == pytest.approx(share, abs=0.03)


# The replacement.


def _survivors(parents: Any, children: Any, size: int, replacement: str, elites: int | None) -> Any:
    """The next population in plain Python, from rows of (violation, objective, name)."""
    if replacement == "plus":
        return sorted(parents + children, key=lambda row: row[:2])[:size]
    kept = max(min(1, size - 1) if elites is None else elites, size - len(children))
    old, new = sorted(parents, key=lambda row: row[:2]), sorted(children, key=lambda row: row[:2])
    return old[:kept] + new[: size - kept]


@pytest.mark.parametrize("offspring_size", [None, 1, 4, 25])
@pytest.mark.parametrize(("replacement", "elites"), [("plus", None), ("generational", None), ("generational", 0), ("generational", 7)])
def test_the_replacement_keeps_the_solutions_that_it_says(replacement: str, elites: int | None, offspring_size: int | None) -> None:
    problem = _constrained()
    algorithm = GA(_config(problem, replacement=replacement, elites=elites, offspring_size=offspring_size), NumPyKernel())
    algorithm.initialize(problem, ("max_evaluations", 5000), seed=2)
    made, rng = offspring_size or 10, np.random.default_rng(4)

    def rows(X: Any, F: Any, V: Any) -> Any:
        return [(v, f, tuple(x)) for x, f, v in zip(X.tolist(), F[:, 0].tolist(), V.tolist(), strict=True)]

    for _ in range(12):
        st = algorithm.state
        before, X = rows(st.X, st.F, st.V), algorithm.ask()
        assert X.shape == (made, 4)
        # Few different values, so that there are ties, and children that are not better than their parents.
        F, G = rng.integers(0, 6, size=(made, 1)).astype(float), rng.integers(-3, 3, size=(made, 1)).astype(float)
        algorithm.tell({"F": F, "G": G})
        expected = _survivors(before, rows(X, F, np.maximum(G[:, 0], 0.0)), 10, replacement, elites)
        assert rows(st.X, st.F, st.V) == expected
        np.testing.assert_array_equal(np.maximum(st.G[:, 0], 0.0), st.V)


@pytest.mark.parametrize("offspring_size", [None, 1, 30])
@pytest.mark.parametrize("constrained", [False, True])
def test_the_plus_replacement_is_nsgaii_with_one_objective(offspring_size: int | None, constrained: bool) -> None:
    limits = {"constraints": lambda X: 0.6 - X[:, :2], "n_constraints": 2} if constrained else {}
    problem = _problem(n_var=12, **limits)
    # No child is the copy of another solution, so there are no ties, which NSGA-II breaks by crowding.
    operators = {"crossover": ("sbx", {"prob": 0.9, "eta": 10.0}), "mutation": ("gaussian", {"prob": 1.0, "sigma": 0.1})}
    settings = {"pop_size": 20, "offspring_size": offspring_size, "result_mode": "population", "selection": ("tournament", {"size": 2})}
    ours, theirs = (
        vamos.optimize(
            problem, algorithm=name, algorithm_config=config(**settings, **operators), max_evaluations=800, seed=3, engine="numpy"
        )
        for name, config in (("ga", GAConfig), ("nsgaii", NSGAIIConfig))
    )
    np.testing.assert_array_equal(ours.X, theirs.X)
    np.testing.assert_array_equal(ours.F, theirs.F)


def test_the_generational_replacement_forgets_and_its_elites_do_not() -> None:
    def history(**settings: Any) -> Any:
        problem = _problem()
        algorithm = GA(_config(problem, **settings), NumPyKernel())
        algorithm.initialize(problem, ("max_evaluations", 400), seed=1)
        best = [algorithm.state.F.min()]
        while not algorithm.should_terminate():
            algorithm.tell(SerialEvalBackend().evaluate(algorithm.ask(), problem))
            best.append(algorithm.state.F.min())
        return np.diff(best)

    assert (history(replacement="generational", elites=0) > 0).any()
    assert (history(replacement="generational") <= 0).all() and (history() <= 0).all()


def test_a_population_of_one_is_a_one_plus_one_search_or_a_random_walk() -> None:
    alone = {"pop_size": 1, "selection": ("random", {}), "mutation": ("pm", {"prob": 1.0, "eta": 20.0})}
    assert _run(_problem(), 2000, **alone)["F"][0, 0] < 1e-3
    problem = _problem()
    walk = GA(_config(problem, replacement="generational", **alone), NumPyKernel())
    walk.initialize(problem, ("max_evaluations", 10), seed=1)
    for _ in range(3):
        X = walk.ask()
        walk.tell({"F": [[100.0]]})
        np.testing.assert_array_equal(walk.state.X, X)


# The operators.


def _tour(n: int) -> Any:
    angle = 2 * np.pi * np.random.default_rng(0).permutation(n) / n
    points = np.c_[np.cos(angle), np.sin(angle)]
    return lambda X: np.linalg.norm(points[X] - points[np.roll(X, 1, axis=1)], axis=2).sum(axis=1), 2 * n * np.sin(np.pi / n)


def _onemax(X: Any) -> Any:
    return X.shape[1] - X.sum(axis=1)


@pytest.mark.parametrize(
    ("encoding", "n_var", "objective", "optimum", "tolerance"),
    [
        ("real", 5, None, 0.0, 1e-4),
        ("integer", 6, lambda X: np.abs(X - 7).sum(axis=1), 0.0, 0.0),
        ("binary", 30, _onemax, 0.0, 0.0),
        ("permutation", 8, *_tour(8), 1e-9),
    ],
)
def test_every_encoding_has_its_operators(encoding: str, n_var: int, objective: Any, optimum: float, tolerance: float) -> None:
    limits = {"integer": (0, 20), "binary": (0, 1), "permutation": (0, n_var - 1)}.get(encoding, (-1.0, 1.0))
    problem = _problem(objective, n_var=n_var, encoding=encoding, xl=limits[0], xu=limits[1])
    result = vamos.optimize(problem, algorithm="ga", pop_size=40, max_evaluations=6000, seed=1)
    assert result.X.shape == (1, n_var) and result.F[0, 0] == pytest.approx(optimum, abs=tolerance)
    if encoding != "real":
        assert (result.X == np.round(result.X)).all()
    if encoding == "permutation":
        assert sorted(result.X[0].tolist()) == list(range(n_var))


class _Mixed(vamos.Problem):
    """Two real variables, an integer and a category; the best solution is (0.25, 0.25, 7, 2)."""

    mixed_spec = {
        "real_idx": np.array([0, 1]),
        "int_idx": np.array([2]),
        "cat_idx": np.array([3]),
        "real_lower": np.zeros(2),
        "real_upper": np.ones(2),
        "int_lower": np.array([0]),
        "int_upper": np.array([20]),
        "cat_cardinality": np.array([5]),
    }

    def __init__(self) -> None:
        self.n_var, self.n_obj, self.encoding = 4, 1, "mixed"
        self.xl, self.xu = np.zeros(4), np.array([1.0, 1.0, 20.0, 4.0])

    def objectives(self, X: Any) -> Any:
        return np.sum((X[:, :2] - 0.25) ** 2, axis=1) + np.abs(X[:, 2] - 7) + (X[:, 3] != 2)


def test_mixed_variables_have_their_operators() -> None:
    result = vamos.optimize(_Mixed(), algorithm="ga", pop_size=40, max_evaluations=6000, seed=1)
    assert result.X[0, 2:].tolist() == [7, 2]
    np.testing.assert_allclose(result.X[0, :2], 0.25, atol=0.01)


def test_the_repair_of_the_configuration_is_applied() -> None:
    problem = _problem(lambda X: np.sum((X - 3.0) ** 2, axis=1))
    far = {"mutation": ("gaussian", {"prob": 1.0, "sigma": 1.0}), "offspring_size": 200}

    def children(repair: Any) -> Any:
        algorithm = GA(_config(problem, repair=repair, **far), NumPyKernel())
        algorithm.initialize(problem, ("max_evaluations", 1000), seed=1)
        return algorithm.ask()

    clipped, reflected = children(("clip", {})), children(("reflect", {}))
    assert (np.abs(clipped) == 1).mean() > 0.3 and (np.abs(reflected) == 1).mean() < 0.05
    assert max(np.abs(clipped).max(), np.abs(reflected).max()) <= 1
    np.testing.assert_array_equal(children("auto"), clipped)


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        ({"crossover": ("ox", {})}, "ox"),
        ({"mutation": ("bitflip", {})}, "bitflip"),
        ({"repair": ("mirror", {})}, "mirror"),
    ],
)
def test_unknown_operators_are_rejected_before_any_evaluation(settings: dict[str, Any], message: str) -> None:
    evaluated = []
    problem = _problem(lambda X: evaluated.append(len(X)) or np.zeros(len(X)))
    with pytest.raises((ValueError, ConfigurationError), match=message):
        _run(problem, **settings)
    assert not evaluated


# Runs.


@pytest.mark.parametrize("budget", [10, 300])
def test_the_result_is_the_best_solution_and_the_last_population(budget: int) -> None:
    result = _run(_constrained(), budget)
    population = result["population"]
    row = int(np.lexsort((population["F"][:, 0], np.maximum(population["G"][:, 0], 0)))[0])
    assert population["X"].shape == (10, 4)
    for key in ("X", "F", "G"):
        np.testing.assert_array_equal(result[key], population[key][[row]])
        np.testing.assert_array_equal(_run(_constrained(), budget, result_mode="population")[key], population[key])
    np.testing.assert_allclose(population["F"][:, 0], np.sum((population["X"] - 0.3) ** 2, axis=1))
    np.testing.assert_allclose(population["G"][:, 0], 0.6 - population["X"][:, 0])


def test_constraints_put_feasibility_first() -> None:
    result = vamos.optimize(_constrained(), algorithm="ga", max_evaluations=20_000, seed=2)
    assert result.incumbent is not None and result.incumbent["feasible"]
    assert result.F[0, 0] == result.incumbent["value"] == pytest.approx(0.09, abs=1e-3)
    assert _run(_constrained(), 3000, constraint_mode="none")["F"][0, 0] < 0.01


@pytest.mark.parametrize(("budget", "generations"), [(10, 0), (11, 1), (20, 1), (333, 33)])
def test_a_run_spends_its_exact_budget(budget: int, generations: int) -> None:
    for replacement in ("plus", "generational"):
        result = _run(_problem(), budget, replacement=replacement)
        assert (result["evaluations"], result["generation"], len(result["population"]["F"])) == (budget, generations, 10)


def test_n_gen_counts_populations_whatever_the_offspring() -> None:
    for size, generations in ((None, 4), (1, 40), (20, 2)):
        problem = _problem()
        result = GA(_config(problem, offspring_size=size), NumPyKernel()).run(problem, ("n_gen", 5), seed=1)
        assert (result["evaluations"], result["generation"]) == (50, generations)


def test_the_budget_must_cover_the_population() -> None:
    with pytest.raises(ValueError, match="max_evaluations >= pop_size"):
        _run(_problem(), 9)


@pytest.mark.parametrize("offspring_size", [None, 3])
def test_ask_and_tell_repeat_the_run(offspring_size: int | None) -> None:
    problem = _constrained()
    expected = _run(problem, 777, offspring_size=offspring_size)

    algorithm = GA(_config(problem, offspring_size=offspring_size), NumPyKernel())
    algorithm.initialize(problem, ("max_evaluations", 777), seed=1)
    while not algorithm.should_terminate():
        algorithm.tell(SerialEvalBackend().evaluate(algorithm.ask(), problem))
    result = algorithm.result()
    for key in ("X", "F", "G"):
        np.testing.assert_array_equal(result["population"][key], expected["population"][key])


def test_the_rows_of_an_earlier_generation_do_not_change() -> None:
    problem = _problem()
    algorithm = GA(_config(problem), NumPyKernel())
    algorithm.initialize(problem, ("max_evaluations", 200), seed=1)
    kept = algorithm.state.X, algorithm.state.F
    before = [rows.copy() for rows in kept]
    while not algorithm.should_terminate():
        algorithm.tell(SerialEvalBackend().evaluate(algorithm.ask(), problem))
    assert all((rows == old).all() for rows, old in zip(kept, before, strict=True))


# The configuration.


def test_the_default_configuration_has_the_operators_of_the_encoding() -> None:
    config = GAConfig.default(n_var=20)
    assert (config.pop_size, config.offspring_size, config.replacement, config.elites) == (100, None, "plus", None)
    assert config.selection == ("tournament", {"size": 2})
    names = {}
    for encoding in ("real", "integer", "binary", "permutation", "mixed"):
        config = GAConfig.default(pop_size=30, n_var=20, encoding=encoding)
        names[encoding] = (config.crossover[0], config.mutation[0], config.crossover[1].get("prob"), config.mutation[1].get("prob"))
    assert names == {
        "real": ("sbx", "pm", 0.9, 0.05),
        "integer": ("sbx", "polynomial", 0.9, 0.05),
        "binary": ("uniform", "bitflip", 0.9, 0.05),
        "permutation": ("ox", "swap", None, 0.1),
        "mixed": ("mixed", "mixed", 0.9, 0.05),
    }


def test_the_builder_sets_every_field() -> None:
    config = (
        GAConfig.builder()
        .pop_size(30)
        .crossover("blx_alpha", prob=0.8, alpha=0.3)
        .mutation("pm", prob="1/n", eta=15.0)
        .selection("tournament", size=3)
        .offspring_size(5)
        .replacement("generational")
        .elites(2)
        .repair("reflect")
        .build()
    )
    assert (config.offspring_size, config.replacement, config.elites, config.repair) == (5, "generational", 2, ("reflect", {}))
    assert GAConfig.from_dict(config.to_dict()) == config
    assert len(_run(_problem(), 200, **{**config.to_dict(), "crossover": config.crossover})["population"]["F"]) == 30


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        ({"replacement": "pluss"}, "must be one of plus, generational.*plus"),
        ({"offspring_size": 0}, "offspring_size must be a positive integer"),
        ({"selection": ("ranking", {})}, "selection must be one of tournament, random; got 'ranking'"),
        ({"selection": ("tournament", {"sizes": 3})}, "options of GA's tournament selection: sizes"),
        ({"selection": ("random", {"size": 3})}, "options of GA's random selection: size"),
        ({"elites": 1}, "elites belong to the generational replacement"),
        ({"replacement": "generational", "elites": -1}, "elites must be an integer >= 0"),
        ({"replacement": "generational", "elites": True}, "elites must be an integer >= 0"),
        ({"replacement": "generational", "elites": 10}, "fewer than pop_size"),
    ],
)
def test_wrong_settings_are_rejected(settings: dict[str, Any], message: str) -> None:
    with pytest.raises(ConfigurationError, match=message):
        _config(_problem(), **settings)


def test_the_limits_of_the_population_come_from_the_tournament() -> None:
    config = GAConfig(**_config(_problem(), pop_size=4, selection=("tournament", {"size": 5})))
    with pytest.raises(ConfigurationError, match="GA needs pop_size >= 5"):
        vamos.optimize(_problem(), algorithm="ga", algorithm_config=config, max_evaluations=100)
    with pytest.raises(ConfigurationError, match="at most 1 objective"):
        vamos.optimize("zdt1", algorithm="ga", max_evaluations=100)
