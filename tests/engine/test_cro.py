"""CRO: the settlement of its larvae, its reproductions, the depredation, the operators of every encoding and its runs."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

import vamos
from vamos.algorithms import CROConfig
from vamos.engine.algorithm.config.cro import initial_corals
from vamos.engine.algorithm.cro import CRO
from vamos.engine.algorithm.cro.reef import Corals, Reef, share
from vamos.exceptions import ConfigurationError
from vamos.foundation.eval import EvaluationResult
from vamos.foundation.eval.backends import SerialEvalBackend
from vamos.foundation.kernel.numpy_backend import NumPyKernel
from vamos.foundation.kernel.registry import resolve_kernel
from vamos.foundation.kernel.settlement import settled

ENGINES = ["numpy", "numba"]
# A crossover that gives the middle of its two parents, and a mutation that changes nothing.
MIDDLE = {"crossover": ("whole_arithmetic", {"prob": 1.0, "alpha": 0.5}), "mutation": ("pm", {"prob": 0.0})}


def _kernel(engine: str) -> Any:
    if engine == "numba":
        pytest.importorskip("numba")
    return resolve_kernel(engine)


def _problem(objective: Any = None, **kwargs: Any) -> Any:
    return vamos.make_problem(
        objective or (lambda X: np.sum((X - 0.3) ** 2, axis=1)),
        **{"n_var": 4, "n_obj": 1, "xl": -1.0, "xu": 1.0, "vectorized": True, "encoding": "real", "name": "sphere", **kwargs},
    )


def _config(problem: Any, **settings: Any) -> dict[str, Any]:
    default = CROConfig.default(n_var=problem.n_var, encoding=problem.encoding)
    return CROConfig(**{"pop_size": 20, "crossover": default.crossover, "mutation": default.mutation, **settings}).to_dict()


def _run(problem: Any, budget: int = 1000, seed: int = 1, engine: str = "numpy", **settings: Any) -> dict[str, Any]:
    return CRO(_config(problem, **settings), _kernel(engine)).run(problem, ("max_evaluations", budget), seed=seed)


def _start(problem: Any, budget: int = 5000, seed: int = 1, **settings: Any) -> CRO:
    algorithm = CRO(_config(problem, **settings), NumPyKernel())
    algorithm.initialize(problem, ("max_evaluations", budget), seed=seed)
    return algorithm


def _constrained() -> Any:
    return _problem(constraints=lambda X: 0.6 - X[:, :1], n_constraints=1)


# The settlement of the larvae.


def _settle(engine: str, attempts: Any, larvae: Any, reef: Any) -> list[int]:
    """The larva that ends in each square, from rows of (violation, objective); ``None`` is an empty square."""
    violation, objective = np.array(larvae, dtype=float).T
    occupied = np.array([coral is not None for coral in reef])
    reef_v, reef_f = np.array([coral or (0.0, 0.0) for coral in reef], dtype=float).T
    before = [array.copy() for array in (violation, objective, reef_v, reef_f, occupied)]
    owner = settled(np.array(attempts), violation, objective, reef_v, reef_f, occupied, _kernel(engine).single_objective_kernels())
    for array, old in zip((violation, objective, reef_v, reef_f, occupied), before, strict=True):
        np.testing.assert_array_equal(array, old)
    return list(owner.tolist())


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize(
    ("attempts", "larvae", "reef", "expected"),
    [
        # An empty square takes any larva, however bad it is.
        ([[1, 0]], [(9.0, 9.0)], [(0.0, 1.0), None], [-1, 0]),
        # A better larva takes the square of a coral, and one that is as good does not.
        ([[0, 1]], [(0.0, 0.5)], [(0.0, 1.0), None], [0, -1]),
        ([[0, 0]], [(0.0, 1.0)], [(0.0, 1.0), None], [-1, -1]),
        # Less violation is better, whatever the objective.
        ([[0]], [(0.0, 5.0)], [(1.0, 0.0)], [0]),
        ([[0]], [(1.0, 0.0)], [(0.0, 5.0)], [-1]),
        # The first square that the larva can take is its square.
        ([[2, 1, 0]], [(0.0, 2.0)], [(0.0, 3.0), (0.0, 3.0), (0.0, 1.0)], [-1, 0, -1]),
        # Larvae settle one after another: the second finds the first in its square.
        ([[0], [0]], [(0.0, 2.0), (0.0, 1.0)], [None], [1]),
        ([[0], [0]], [(0.0, 1.0), (0.0, 2.0)], [None], [0]),
        ([[0, 1], [0, 1]], [(0.0, 2.0), (0.0, 2.0)], [None, None], [0, 1]),
    ],
)
def test_a_larva_settles_in_the_first_square_that_is_empty_or_worse(
    engine: str, attempts: Any, larvae: Any, reef: Any, expected: list[int]
) -> None:
    assert _settle(engine, attempts, larvae, reef) == expected


def _settle_in_words(attempts: Any, larvae: Any, reef: Any) -> list[int]:
    """The same rule over a dictionary of squares; tuples of (violation, objective) compare as the feasibility rule."""
    corals, owner = {square: coral for square, coral in enumerate(reef) if coral is not None}, {}
    for name, larva in enumerate(larvae):
        square = next((s for s in attempts[name] if s not in corals or larva < corals[s]), None)
        if square is not None:
            corals[square], owner[square] = larva, name
    return [owner.get(square, -1) for square in range(len(reef))]


@pytest.mark.parametrize("engine", ENGINES)
def test_the_settlement_of_many_larvae_follows_the_rule(engine: str) -> None:
    rng = np.random.default_rng(7)
    for _ in range(200):
        squares, count, attempts = (int(n) for n in rng.integers(1, (15, 30, 5)))
        # Few different values, so that there are ties.
        rows = [(float(v), float(f)) for v, f in rng.integers(0, (3, 5), size=(count + squares, 2))]
        reef = [None if rng.random() < 0.3 else row for row in rows[count:]]
        places = rng.integers(0, squares, size=(count, attempts)).tolist()
        assert _settle(engine, places, rows[:count], reef) == _settle_in_words(places, rows[:count], reef)


# The reef.


def _reef(objectives: Any, squares: int, seed: int = 0) -> Reef:
    """A reef whose corals have these objectives, which are also their only variable."""
    F = np.array(objectives, dtype=float)[:, None]
    return Reef(squares, Corals(F.copy(), F, None, np.zeros(len(F))), np.random.default_rng(seed), None)


def test_the_corals_start_in_random_squares() -> None:
    places = np.array([np.flatnonzero(_reef([1.0, 2.0], 5, seed).occupied) for seed in range(300)])
    assert places.shape == (300, 2)
    np.testing.assert_allclose(np.bincount(places.ravel(), minlength=5) / 300, 0.4, atol=0.1)
    # The first coral is not always in the first of the two squares.
    first = np.mean([_reef([1.0, 2.0], 5, seed).corals().F[0, 0] == 1.0 for seed in range(300)])
    assert first == pytest.approx(0.5, abs=0.1)


@pytest.mark.parametrize("attempts", [1, 3])
def test_a_larva_may_try_any_square_as_many_times_as_it_is_allowed(attempts: int) -> None:
    """How often a bad larva finds the only empty square of four."""
    found = 0
    for seed in range(2000):
        reef = _reef([1.0, 2.0, 3.0], 4)
        reef.settle(Corals(np.array([[9.0]]), np.array([[9.0]]), None, np.zeros(1)), attempts, np.random.default_rng(seed))
        found += bool(reef.occupied.all())
    assert found / 2000 == pytest.approx(1 - 0.75**attempts, abs=0.03)


def test_the_best_corals_bud_and_their_copies_take_empty_or_worse_squares() -> None:
    seen = set()
    for seed in range(100):
        reef = _reef(range(10), 12)
        reef.bud(0.2, 3, np.random.default_rng(seed))
        values = sorted(reef.corals().F[:, 0].tolist())
        lost = set(range(10)) - set(values)
        copies = [value for value in (0.0, 1.0) for _ in range(values.count(value) - 1)]
        # Only the two best ones have copies, one at most, and each takes a square, empty or of a worse coral.
        assert max(values.count(value) for value in set(values)) <= 2
        assert all(values.count(value) == 1 for value in values if value > 1)
        assert len(values) == 10 - len(lost) + len(copies) and 0.0 not in lost
        np.testing.assert_array_equal(reef.corals().X, reef.corals().F)
        seen.add((len(copies), len(lost)))
    assert {(2, 2), (2, 1), (1, 0)} <= seen


def test_the_worst_corals_die_and_the_best_one_never_does() -> None:
    def survivors(fraction: float, count: int = 10, **settings: Any) -> list[float]:
        reef = _reef(np.random.default_rng(1).permutation(count), 15)
        reef.depredate(fraction, **settings)
        return sorted(reef.corals().F[:, 0].tolist())

    assert survivors(0.3) == [0, 1, 2, 3, 4, 5, 6]
    assert survivors(0.0) == list(range(10))
    assert survivors(1.0) == [0] and survivors(1.0, survivors=4) == [0, 1, 2, 3]
    assert survivors(0.5, count=1) == [0]


def test_the_feasible_corals_are_the_best_ones() -> None:
    F, V = np.array([[1.0], [2.0], [3.0], [4.0]]), np.array([2.0, 0.0, 1.0, 0.0])
    reef = Reef(4, Corals(F.copy(), F, V[:, None], V), np.random.default_rng(0), None)
    reef.depredate(0.5)
    assert sorted(reef.corals().F[:, 0].tolist()) == [2.0, 4.0]
    np.testing.assert_array_equal(reef.corals().G, np.zeros((2, 1)))


@pytest.mark.parametrize(("fraction", "count", "expected"), [(0.1, 70, 7), (0.1, 5, 1), (0.1, 4, 0), (0.5, 5, 3), (1.0, 7, 7)])
def test_a_share_is_the_nearest_integer(fraction: float, count: int, expected: int) -> None:
    assert share(fraction, count) == expected


# A step.

# The variable of each coral is a power of two, so the middle of two of them says which ones they are.
CODES = 2.0 ** np.arange(14)


def _coded(seed: int = 1, **settings: Any) -> CRO:
    start = {"type": "custom", "fn": lambda: CODES[:, None]}
    return _start(_problem(n_var=1, xl=0.0, xu=2.0**14), seed=seed, initializer=start, **{**MIDDLE, **settings})


@pytest.mark.parametrize(("fraction", "couples"), [(0.9, 6), (0.5, 3), (1.0, 7), (0.0, 0)])
def test_every_coral_gives_a_larva_as_a_parent_once_or_on_its_own(fraction: float, couples: int) -> None:
    larvae = _coded(spawning_fraction=fraction).ask()[:, 0]
    assert larvae.shape[0] == couples + (14 - 2 * couples)
    assert np.isin(larvae[couples:], CODES).all() and not np.isin(larvae[:couples], CODES).any()
    # The two parents of each couple and the corals on their own are all the corals, once each.
    assert 2 * larvae[:couples].sum() + larvae[couples:].sum() == CODES.sum()
    assert np.unique(larvae).shape == larvae.shape


def test_the_corals_that_give_a_larva_on_their_own_are_drawn_at_random() -> None:
    alone = np.zeros(14)
    for seed in range(300):
        alone[np.isin(CODES, _coded(seed).ask()[6:, 0])] += 1
    np.testing.assert_allclose(alone / 300, 2 / 14, atol=0.08)


def _full_reef_after_useless_larvae(**settings: Any) -> tuple[Any, CRO]:
    """The first larvae of a full reef, and the reef when none of them settles."""
    algorithm = _coded(pop_size=14, occupancy=1.0, depredation_probability=0.0, **settings)
    larvae = algorithm.ask()
    algorithm.tell(EvaluationResult(np.full((larvae.shape[0], 1), 1e9), None))
    return larvae, algorithm


def test_the_couples_change_from_step_to_step() -> None:
    larvae, algorithm = _full_reef_after_useless_larvae(budding_fraction=0.0)
    again = algorithm.ask()
    assert larvae.shape == again.shape and np.intersect1d(larvae[:6, 0], again[:6, 0]).size < 6


def test_a_step_copies_the_best_corals() -> None:
    for fraction in (0.0, 0.1):
        _, algorithm = _full_reef_after_useless_larvae(budding_fraction=fraction)
        best = (algorithm.state.F[:, 0] == algorithm.state.F.min()).sum()
        assert best == (1 if fraction == 0.0 else 2)


def test_a_crossover_of_three_parents_takes_groups_of_three() -> None:
    algorithm = _start(_problem(), crossover=("pcx", {"prob": 1.0}))
    # Of 14 corals, 13 spawn: four groups of three, and the other two corals give a larva on their own.
    assert (len(algorithm.state.X), len(algorithm.ask())) == (14, 4 + 2)


def _corals_after_each_step(schedule: str, probability: float) -> Any:
    """The corals of a reef of eight after each step, with a depredation that leaves only the best one."""
    problem = _problem()
    algorithm = _start(
        problem,
        4000,
        pop_size=8,
        depredation_fraction=1.0,
        budding_fraction=0.0,
        depredation_probability=probability,
        depredation_schedule=schedule,
    )
    corals = []
    while not algorithm.should_terminate():
        algorithm.tell(SerialEvalBackend().evaluate(algorithm.ask(), problem))
        corals.append((algorithm.state.n_eval / 4000, algorithm.state.X.shape[0]))
    return np.array(corals)


def test_the_probability_of_a_depredation_grows_or_stays() -> None:
    assert (_corals_after_each_step("constant", 1.0)[:, 1] == 1).all()
    never = _corals_after_each_step("constant", 0.0)[:, 1]
    assert (np.diff(never) >= 0).all() and never[-1] == 8
    # From one coral, a step without a depredation can add another: the reef empties more often as the budget goes.
    share_spent, corals = _corals_after_each_step("linear", 1.0).T
    alone = [np.mean(corals[(share_spent > low) & (share_spent <= low + 0.25)] == 1) for low in (0.0, 0.25, 0.5, 0.75)]
    assert alone == sorted(alone) and alone[0] < 0.5 and alone[-1] > 0.85


def test_the_copies_and_the_deaths_take_no_evaluation() -> None:
    evaluated: list[int] = []
    problem = _problem(lambda X: evaluated.append(len(X)) or np.sum(X**2, axis=1))
    result = _run(problem, 500, budding_fraction=0.5, depredation_fraction=0.5, depredation_probability=1.0)
    assert sum(evaluated) == result["evaluations"] == 500
    # The first step evaluates the larvae of 14 corals: those of 6 couples and those of 2 corals.
    assert evaluated[:2] == [14, 8]


def test_the_best_coral_never_leaves() -> None:
    problem = _constrained()
    algorithm = _start(problem, 3000, depredation_fraction=0.9, depredation_probability=1.0, depredation_schedule="constant")
    best = []
    while not algorithm.should_terminate():
        best.append(min(zip(algorithm.state.V.tolist(), algorithm.state.F[:, 0].tolist(), strict=True)))
        algorithm.tell(SerialEvalBackend().evaluate(algorithm.ask(), problem))
    assert best == sorted(best, reverse=True) and best[-1] < best[0]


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
        ("real", 5, None, 0.0, 1e-3),
        ("integer", 6, lambda X: np.abs(X - 7).sum(axis=1), 0.0, 0.0),
        ("binary", 30, _onemax, 0.0, 0.0),
        ("permutation", 8, *_tour(8), 1e-9),
    ],
)
def test_every_encoding_has_its_operators_and_both_engines_the_same_run(
    encoding: str, n_var: int, objective: Any, optimum: float, tolerance: float
) -> None:
    pytest.importorskip("numba")
    limits = {"integer": (0, 20), "binary": (0, 1), "permutation": (0, n_var - 1)}.get(encoding, (-1.0, 1.0))
    problem = _problem(objective, n_var=n_var, encoding=encoding, xl=limits[0], xu=limits[1])
    result, compiled = (_run(problem, 8000, engine=engine, pop_size=50, result_mode="population") for engine in ENGINES)
    np.testing.assert_array_equal(result["X"], compiled["X"])
    np.testing.assert_array_equal(result["F"], compiled["F"])
    assert result["F"].min() == pytest.approx(optimum, abs=tolerance)
    if encoding != "real":
        assert (result["X"] == np.round(result["X"])).all()
    if encoding == "permutation":
        assert all(sorted(row) == list(range(n_var)) for row in result["X"].tolist())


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
    pytest.importorskip("numba")
    results = [vamos.optimize(_Mixed(), algorithm="cro", pop_size=50, max_evaluations=8000, seed=1, engine=engine) for engine in ENGINES]
    np.testing.assert_array_equal(results[0].X, results[1].X)
    assert results[0].X[0, 2:].tolist() == [7, 2]
    np.testing.assert_allclose(results[0].X[0, :2], 0.25, atol=0.02)


def test_the_repair_of_the_configuration_is_applied() -> None:
    far = {"mutation": ("gaussian", {"prob": 1.0, "sigma": 1.0}), "spawning_fraction": 0.0, "pop_size": 200}

    def larvae(repair: Any) -> Any:
        return _start(_problem(), repair=repair, **far).ask()

    clipped, reflected = larvae(("clip", {})), larvae(("reflect", {}))
    assert (np.abs(clipped) == 1).mean() > 0.3 and (np.abs(reflected) == 1).mean() < 0.05
    assert max(np.abs(clipped).max(), np.abs(reflected).max()) <= 1
    np.testing.assert_array_equal(larvae("auto"), clipped)


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        ({"crossover": ("ox", {})}, "ox"),
        ({"mutation": ("bitflip", {})}, "bitflip"),
        ({"repair": ("mirror", {})}, "mirror"),
    ],
)
def test_unknown_operators_are_rejected_before_any_evaluation(settings: dict[str, Any], message: str) -> None:
    evaluated: list[int] = []
    problem = _problem(lambda X: evaluated.append(len(X)) or np.zeros(len(X)))
    with pytest.raises((ValueError, ConfigurationError), match=message):
        _run(problem, **settings)
    assert not evaluated


# Runs.


def test_both_engines_give_the_same_constrained_run() -> None:
    pytest.importorskip("numba")
    result, expected = (_run(_constrained(), 1500, engine=engine)["population"] for engine in ENGINES)
    for key in ("X", "F", "G"):
        np.testing.assert_array_equal(result[key], expected[key])


@pytest.mark.parametrize("budget", [14, 300])
def test_the_result_is_the_best_coral_and_the_reef(budget: int) -> None:
    result = _run(_constrained(), budget)
    population = result["population"]
    row = int(np.lexsort((population["F"][:, 0], np.maximum(population["G"][:, 0], 0)))[0])
    assert 1 <= population["X"].shape[0] <= 20
    for key in ("X", "F", "G"):
        np.testing.assert_array_equal(result[key], population[key][[row]])
        np.testing.assert_array_equal(_run(_constrained(), budget, result_mode="population")[key], population[key])
    np.testing.assert_allclose(population["F"][:, 0], np.sum((population["X"] - 0.3) ** 2, axis=1))
    np.testing.assert_allclose(population["G"][:, 0], 0.6 - population["X"][:, 0])


def test_constraints_put_feasibility_first() -> None:
    result = vamos.optimize(_constrained(), algorithm="cro", max_evaluations=20_000, seed=2)
    assert result.incumbent is not None and result.incumbent["feasible"]
    assert result.F[0, 0] == result.incumbent["value"] == pytest.approx(0.09, abs=1e-2)
    assert _run(_constrained(), 3000, constraint_mode="none")["F"][0, 0] < 0.01


@pytest.mark.parametrize(("budget", "steps"), [(14, 0), (15, 1), (333, None)])
def test_a_run_spends_its_exact_budget(budget: int, steps: int | None) -> None:
    result = _run(_problem(), budget)
    assert result["evaluations"] == budget and (steps is None or result["generation"] == steps)


def test_the_budget_must_cover_the_first_corals_and_not_the_empty_squares() -> None:
    config = CROConfig(**_config(_problem()))
    assert vamos.optimize(_problem(), algorithm="cro", algorithm_config=config, max_evaluations=14).F.shape == (1, 1)
    with pytest.raises(ValueError, match="CRO needs max_evaluations >= 14"):
        _run(_problem(), 13)
    with pytest.raises(ConfigurationError, match="max_evaluations must be >= 14"):
        vamos.optimize(_problem(), algorithm="cro", algorithm_config=config, max_evaluations=13)
    full = CROConfig(**_config(_problem(), occupancy=1.0))
    with pytest.raises(ConfigurationError, match="max_evaluations must be >= pop_size"):
        vamos.optimize(_problem(), algorithm="cro", algorithm_config=full, max_evaluations=19)


def test_n_gen_gives_no_budget() -> None:
    with pytest.raises(ConfigurationError, match="generations of CRO take different numbers of evaluations"):
        CRO(_config(_problem()), NumPyKernel()).run(_problem(), ("n_gen", 5), seed=1)


def test_a_reef_of_one_square_is_a_one_plus_one_search() -> None:
    alone = {"pop_size": 1, "mutation": ("pm", {"prob": 1.0, "eta": 20.0})}
    assert _start(_problem(), 2000, **alone).ask().shape == (1, 4)
    assert _run(_problem(), 2000, **alone)["F"][0, 0] < 1e-3


def test_ask_and_tell_repeat_the_run() -> None:
    problem = _constrained()
    expected = _run(problem, 777)
    algorithm = _start(problem, 777)
    while not algorithm.should_terminate():
        algorithm.tell(SerialEvalBackend().evaluate(algorithm.ask(), problem))
    result = algorithm.result()
    for key in ("X", "F", "G"):
        np.testing.assert_array_equal(result["population"][key], expected["population"][key])


def test_the_rows_of_an_earlier_step_do_not_change() -> None:
    problem = _problem()
    algorithm = _start(problem, 400)
    kept = algorithm.state.X, algorithm.state.F, algorithm.state.V
    before = [rows.copy() for rows in kept]
    while not algorithm.should_terminate():
        algorithm.tell(SerialEvalBackend().evaluate(algorithm.ask(), problem))
    assert all((rows == old).all() for rows, old in zip(kept, before, strict=True))


# The configuration.


def test_the_defaults_are_those_of_the_paper() -> None:
    config = CROConfig.default(n_var=20)
    assert (config.pop_size, config.occupancy, config.spawning_fraction, config.attempts) == (100, 0.7, 0.9, 3)
    assert (config.budding_fraction, config.depredation_fraction) == (0.1, 0.1)
    assert (config.depredation_probability, config.depredation_schedule) == (0.1, "linear")
    # A rate of 0.4 free squares for each occupied one, which the paper also proposes, is the same share.
    assert round(1 / 1.4, 1) == 0.7
    assert (initial_corals(0.7, 100), initial_corals(0.01, 10)) == (70, 1)


def test_the_default_operators_are_applied_to_every_larva() -> None:
    names = {}
    for encoding in ("real", "integer", "binary", "permutation", "mixed"):
        config = CROConfig.default(pop_size=30, n_var=20, encoding=encoding)
        names[encoding] = (config.crossover[0], config.mutation[0], config.crossover[1].get("prob"), config.mutation[1].get("prob"))
    assert names == {
        "real": ("laplace", "pm", 1.0, 0.05),
        "integer": ("sbx", "pm", 1.0, 0.05),
        "binary": ("uniform", "bitflip", 1.0, 0.05),
        "permutation": ("ox", "swap", 1.0, 1.0),
        "mixed": ("mixed", "mixed", 1.0, 0.05),
    }


def test_the_builder_sets_every_field() -> None:
    config = (
        CROConfig.builder()
        .pop_size(30)
        .crossover("blx_alpha", prob=0.8, alpha=0.3)
        .mutation("gaussian", prob=1.0, sigma=0.01)
        .occupancy(0.5)
        .spawning_fraction(0.8)
        .attempts(4)
        .budding_fraction(0.2)
        .depredation_fraction(0.3)
        .depredation_probability(0.05)
        .depredation_schedule("constant")
        .repair("reflect")
        .build()
    )
    assert (config.occupancy, config.spawning_fraction, config.attempts, config.repair) == (0.5, 0.8, 4, ("reflect", {}))
    assert (config.budding_fraction, config.depredation_fraction) == (0.2, 0.3)
    assert (config.depredation_probability, config.depredation_schedule) == (0.05, "constant")
    assert CROConfig.from_dict(config.to_dict()) == config


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        ({"occupancy": 0.0}, r"occupancy must be in \(0, 1\]; got 0.0, which leaves the reef empty"),
        ({"occupancy": 1.5}, r"occupancy must be a number in \[0, 1\]"),
        ({"spawning_fraction": -0.1}, "spawning_fraction must be a number"),
        ({"spawning_fraction": True}, "spawning_fraction must be a number"),
        ({"budding_fraction": float("nan")}, "budding_fraction must be a number"),
        ({"depredation_probability": "0.1"}, "depredation_probability must be a number"),
        ({"attempts": 0}, "attempts must be an integer >= 1"),
        ({"attempts": 2.5}, "attempts must be an integer >= 1"),
        ({"budding_fraction": 0.6, "depredation_fraction": 0.5}, "cannot add up to more than 1"),
        ({"depredation_schedule": "lineal"}, "must be one of linear, constant.*linear"),
    ],
)
def test_wrong_settings_are_rejected(settings: dict[str, Any], message: str) -> None:
    with pytest.raises(ConfigurationError, match=message):
        _config(_problem(), **settings)


def test_cro_takes_one_objective() -> None:
    with pytest.raises(ConfigurationError, match="at most 1 objective"):
        vamos.optimize("zdt1", algorithm="cro", max_evaluations=100)
