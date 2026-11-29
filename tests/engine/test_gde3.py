"""GDE3 (Kukkonen and Lampinen, 2005): DE/rand/1/bin, constraint-domination, the selection and pruning of Eq. 3, its runs and its configuration."""

from __future__ import annotations

import itertools
import math
from typing import Any

import numpy as np
import pytest

import vamos
from vamos.algorithms import GDE3Config
from vamos.engine.algorithm.catalog import initial_evaluations, minimum_violation
from vamos.engine.algorithm.gde3 import (
    GDE3,
    GDE3State,
    constrained_fronts,
    constraint_dominates,
    constraint_violations,
    crowding_truncation,
    de_rand_1_bin,
    draw_donors,
    first_front,
    gde3_selection,
    next_generation,
    prune,
    weakly_constraint_dominates,
)
from vamos.engine.algorithm.registry import get_builtin_algorithm_names, resolve_algorithm
from vamos.foundation.exceptions import BackendNotAvailableError, ConfigurationError
from vamos.foundation.kernel.numpy_backend import NumPyKernel
from vamos.foundation.kernel.registry import resolve_kernel
from vamos.foundation.problem.registry import make_problem_selection
from vamos.foundation.problem.zdt1 import ZDT1Problem


def _run(problem: Any, budget: int, *, seed: int = 1, pop_size: int = 10, kernel: Any = None, **fields: Any) -> dict[str, Any]:
    config = {**GDE3Config.default(pop_size=pop_size).to_dict(), **fields}
    return GDE3(config, kernel=kernel or NumPyKernel()).run(problem, ("max_evaluations", budget), seed=seed)


def _kernel(name: str) -> Any:
    try:
        return resolve_kernel(name)
    except BackendNotAvailableError:
        pytest.skip(f"the {name} engine is not installed")


def _assert_mutually_non_dominated(F: np.ndarray) -> None:
    for i in range(F.shape[0]):
        others = np.delete(F, i, axis=0)
        dominated = np.all(others <= F[i], axis=1) & np.any(others < F[i], axis=1)
        assert not dominated.any(), f"row {i} is dominated"


# ---------------------------------------------------------------------------
# DE/rand/1/bin (Eq. 2)
# ---------------------------------------------------------------------------


def test_the_three_vectors_differ_from_each_other_and_from_the_target_and_every_triple_is_equally_likely() -> None:
    rng = np.random.default_rng(0)
    n, draws = 5, 24_000
    counts: dict[tuple[int, int, int], int] = {}
    for _ in range(draws // n):
        r1, r2, r3 = draw_donors(n, rng)
        for i in range(n):
            triple = (int(r1[i]), int(r2[i]), int(r3[i]))
            assert len({i, *triple}) == 4
            if i == 0:
                counts[triple] = counts.get(triple, 0) + 1
    # The target 0 has 4 * 3 * 2 = 24 ordered triples of the other indices, each drawn about 1/24 of the time.
    assert set(counts) == set(itertools.permutations(range(1, n), 3))
    expected = (draws // n) / 24
    assert all(abs(count - expected) < 5 * math.sqrt(expected) for count in counts.values())


def test_de_rand_1_bin_is_equation_2_with_the_base_vector_r3() -> None:
    X = np.random.default_rng(3).random((8, 6))
    cr, f = 0.4, 0.7
    trial = de_rand_1_bin(X, cr, f, np.random.default_rng(11))

    # The same draws, in the documented order: r1, r2, r3, j_rand, then rand_j.
    rng = np.random.default_rng(11)
    r1, r2, r3 = draw_donors(8, rng)
    j_rand = rng.integers(0, 6, size=8)
    rand = rng.random((8, 6))
    for i in range(8):
        for j in range(6):
            if rand[i, j] < cr or j == j_rand[i]:
                assert trial[i, j] == X[r3[i], j] + f * (X[r1[i], j] - X[r2[i], j])
            else:
                assert trial[i, j] == X[i, j]


@pytest.mark.parametrize(("cr", "crossed"), [(0.0, 1), (1.0, 6)])
def test_cr_zero_takes_only_j_rand_and_cr_one_takes_every_variable_from_the_mutant(cr: float, crossed: int) -> None:
    # Rows far apart in every variable, so that a trial variable equals the target's only when it was not crossed.
    X = np.arange(48, dtype=float).reshape(8, 6) ** 2
    trial = de_rand_1_bin(X, cr, 0.5, np.random.default_rng(5))
    assert np.all(np.sum(trial != X, axis=1) == crossed)


def test_the_trial_vectors_are_repaired_into_the_bounds() -> None:
    problem = ZDT1Problem(n_var=6)
    config = GDE3Config.builder().pop_size(10).f(2.0).build().to_dict()
    algorithm = GDE3(config, kernel=NumPyKernel())
    algorithm.initialize(problem, ("max_evaluations", 100), seed=4)
    X = algorithm.ask()
    assert X.shape == (10, 6) and np.all((X >= 0.0) & (X <= 1.0))


# ---------------------------------------------------------------------------
# Constraint-domination (Section 2) and the selection of Eq. 3
# ---------------------------------------------------------------------------


def _rows(*values: list[float]) -> np.ndarray:
    return np.asarray(values, dtype=float)


def test_constraint_domination_puts_feasibility_first_then_pareto_dominance_in_its_space() -> None:
    F_a, F_b = _rows([1.0, 5.0], [1.0, 5.0], [1.0, 1.0]), _rows([0.0, 0.0], [0.0, 0.0], [2.0, 2.0])
    # Feasible beats infeasible whatever the objectives; two infeasible compare their violations of each constraint;
    # two feasible compare their objectives.
    C_a = _rows([0.0, 0.0], [0.1, 0.2], [0.0, 0.0])
    C_b = _rows([0.5, 0.0], [0.3, 0.2], [0.0, 0.0])
    assert constraint_dominates(F_a, C_a, F_b, C_b).tolist() == [True, True, True]
    assert constraint_dominates(F_b, C_b, F_a, C_a).tolist() == [False, False, False]


def test_two_infeasible_vectors_are_compared_per_constraint_not_by_their_total_violation() -> None:
    F = _rows([0.0, 0.0])
    # a violates the first constraint less and the second more: by Deb's total violation (0.6 < 0.9) a would win.
    C_a, C_b = _rows([0.1, 0.5]), _rows([0.9, 0.0])
    assert not constraint_dominates(F, C_a, F, C_b)[0]
    assert not constraint_dominates(F, C_b, F, C_a)[0]
    assert not weakly_constraint_dominates(F, C_a, F, C_b)[0]


def test_weak_constraint_domination_accepts_equal_values_and_a_nan_constraint_is_an_infinite_violation() -> None:
    F, C = _rows([1.0, 2.0]), _rows([0.0, 0.3])
    assert weakly_constraint_dominates(F, C, F, C)[0] and not constraint_dominates(F, C, F, C)[0]
    C_nan = constraint_violations(np.array([[np.nan, -1.0]]), 1, "feasibility")
    assert C_nan.tolist() == [[math.inf, 0.0]]
    assert constraint_dominates(F, _rows([5.0, 0.0]), F, C_nan)[0]
    # Without constraint handling every row is feasible.
    assert constraint_violations(np.array([[3.0]]), 1, "none").shape == (1, 0)


@pytest.mark.parametrize(
    ("old_f", "old_c", "trial_f", "trial_c", "replaced", "added"),
    [
        ([1.0, 1.0], [0.0], [1.0, 1.0], [0.0], True, False),  # equal objectives: the trial replaces the old vector
        ([1.0, 1.0], [0.0], [0.5, 1.0], [0.0], True, False),  # the trial dominates
        ([1.0, 1.0], [0.0], [2.0, 1.0], [0.0], False, False),  # the old vector dominates: the trial is discarded
        ([1.0, 1.0], [0.0], [0.5, 2.0], [0.0], False, True),  # mutually non-dominated feasible vectors: both stay
        ([1.0, 1.0], [0.4], [9.0, 9.0], [0.0], True, False),  # a feasible trial replaces an infeasible vector
        ([9.0, 9.0], [0.0], [0.1, 0.1], [0.4], False, False),  # an infeasible trial never replaces a feasible vector
        ([1.0, 1.0], [0.4], [0.1, 0.1], [0.5], False, False),  # more violated: discarded, whatever the objectives
        ([1.0, 1.0], [0.4], [9.0, 9.0], [0.4], True, False),  # as violated: it weakly dominates in violation space
    ],
)
def test_the_selection_of_equation_3(old_f, old_c, trial_f, trial_c, replaced, added) -> None:
    result = gde3_selection(_rows(old_f), _rows(old_c), _rows(trial_f), _rows(trial_c))
    assert (bool(result[0][0]), bool(result[1][0])) == (replaced, added)


# ---------------------------------------------------------------------------
# The pruning of Eq. 3
# ---------------------------------------------------------------------------


def _reference_crowding(F: np.ndarray) -> np.ndarray:
    """NSGA-II's crowding distance of one front, written out: an objective without spread is skipped."""
    n, m = F.shape
    if n <= 2:
        return np.full(n, math.inf)
    distance = np.zeros(n)
    for k in range(m):
        order = sorted(range(n), key=lambda row: (F[row, k], row))
        span = F[order[-1], k] - F[order[0], k]
        if span <= 0:
            continue
        distance[order[0]] = distance[order[-1]] = math.inf
        for position in range(1, n - 1):
            distance[order[position]] += (F[order[position + 1], k] - F[order[position - 1], k]) / span
    return distance


def _reference_removal(F: np.ndarray, size: int) -> list[int]:
    """Eq. 3's loop on one front: remove the first vector with the smallest crowding distance, then measure again."""
    kept = list(range(F.shape[0]))
    while len(kept) > size:
        crowding = _reference_crowding(F[kept])
        kept.pop(int(np.argmin(crowding)))
    return kept


@pytest.mark.parametrize("seed", range(20))
def test_the_crowding_truncation_removes_one_vector_at_a_time_and_measures_again(seed: int) -> None:
    rng = np.random.default_rng(seed)
    n_obj = 2 + seed % 2
    F = rng.random((30, n_obj))
    if seed % 4 == 0:
        F[5] = F[6]  # duplicates
    size = int(rng.integers(3, 25))
    expected = _reference_removal(F, size)
    assert crowding_truncation(F, size).tolist() == expected
    try:
        kernels = resolve_kernel("numba").selection_kernels()
    except BackendNotAvailableError:
        return
    assert crowding_truncation(F, size, kernels).tolist() == expected


def test_the_fronts_follow_constraint_domination() -> None:
    F = _rows([0.0, 1.0], [1.0, 0.0], [1.0, 1.0], [0.0, 0.0], [5.0, 5.0], [0.1, 0.1])
    C = _rows([0.0], [0.0], [0.0], [0.2], [0.0], [0.1])
    fronts = [front.tolist() for front in constrained_fronts(F, C)]
    # The feasible vectors come first (0 and 1 non-dominated, then 2, then 4); the infeasible ones after, by violation.
    assert fronts == [[0, 1], [2], [4], [5], [3]]
    assert first_front(F, C).tolist() == [0, 1]
    assert first_front(F[3:4], C[3:4]).tolist() == [0]


def test_pruning_keeps_the_fronts_that_fit_and_truncates_the_one_that_overflows() -> None:
    # Front 1: four points on a line; front 2: two points; front 3: one point.
    F = _rows([0.0, 3.0], [1.0, 2.0], [1.1, 1.9], [3.0, 0.0], [2.0, 3.5], [3.5, 2.0], [4.0, 4.0])
    C = np.zeros((7, 0))
    assert prune(F, C, 7).tolist() == list(range(7))
    assert prune(F, C, 6).tolist() == [0, 1, 2, 3, 4, 5]
    # Size 5: front 1 whole and one of front 2, whose two members both have an infinite crowding distance: the tie
    # removes the first, so the second stays.
    assert prune(F, C, 5).tolist() == [0, 1, 2, 3, 5]
    # Size 3: front 1 loses the most crowded of its interior points, 1 or 2; 2 is the closer to its neighbours.
    kept = prune(F, C, 3).tolist()
    assert kept == [0, 2, 3] or kept == [0, 1, 3]
    assert kept == _reference_removal(F[:4], 3)


def test_a_generation_adds_the_non_dominated_feasible_trials_after_the_targets_and_prunes_back() -> None:
    X = np.arange(8, dtype=float).reshape(4, 2)
    st = GDE3State(X=X.copy(), F=_rows([0.0, 3.0], [1.0, 2.0], [2.0, 1.0], [3.0, 0.0]), G=None, rng=np.random.default_rng(0), pop_size=4)
    st.C = np.zeros((4, 0))
    # Trial 0 is dominated, trial 1 dominates its target, trials 2 and 3 are non-dominated with theirs.
    X_trial = X + 100.0
    F_trial = _rows([1.0, 4.0], [0.5, 1.5], [2.5, 0.6], [2.9, 0.05])
    next_generation(st, X_trial, F_trial, None)
    assert st.added == 2 and st.growth == 2
    assert st.X.shape == (4, 2) and st.F.shape == (4, 2)
    # The population of 6 is one front ([0, 3], [0.5, 1.5], [2, 1], [3, 0], [2.5, 0.6], [2.9, 0.05]) cut to 4.
    _assert_mutually_non_dominated(st.F)
    assert [0.5, 1.5] in st.F.tolist() and [0.0, 3.0] in st.F.tolist() and [3.0, 0.0] in st.F.tolist()


# ---------------------------------------------------------------------------
# Runs
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("budget", [10, 15, 37, 600])
def test_a_run_spends_its_exact_budget(budget: int) -> None:
    result = _run(ZDT1Problem(n_var=6), budget)
    assert result["evaluations"] == budget
    assert result["generation"] == math.ceil((budget - 10) / 10)
    _assert_mutually_non_dominated(result["F"])


def test_a_budget_that_ends_inside_a_generation_evaluates_the_trials_of_the_first_targets() -> None:
    problem = ZDT1Problem(n_var=6)
    algorithm = GDE3(GDE3Config.default(pop_size=10).to_dict(), kernel=NumPyKernel())
    algorithm.initialize(problem, ("max_evaluations", 24), seed=2)
    assert algorithm.state is not None
    first = algorithm.ask()
    assert first.shape == (10, 6)
    algorithm.tell(_evaluate(problem, first))
    # Four evaluations remain: the trials of targets 0 to 3, from a full generation's draws.
    state_rng = np.random.default_rng()
    state_rng.bit_generator.state = algorithm.state.rng.bit_generator.state
    assert algorithm.state.variation is not None
    full = algorithm.state.variation.trials(algorithm.state.X, state_rng)
    last = algorithm.ask()
    np.testing.assert_array_equal(last, full[:4])
    algorithm.tell(_evaluate(problem, last))
    assert algorithm.should_terminate() and algorithm.state.n_eval == 24
    with pytest.raises(RuntimeError, match="no remaining evaluation budget"):
        algorithm.ask()


def test_the_targets_without_a_trial_stay_as_they_are() -> None:
    F = _rows([0.0, 5.0], [1.0, 4.0], [2.0, 3.0], [3.0, 2.0], [4.0, 1.0], [5.0, 0.0])
    st = GDE3State(X=np.arange(12, dtype=float).reshape(6, 2), F=F.copy(), G=None, rng=np.random.default_rng(0), pop_size=6)
    st.C = np.zeros((6, 0))
    # Trials for targets 0 and 1 only: the first dominates its target, the second is dominated.
    next_generation(st, np.full((2, 2), -1.0), _rows([-1.0, 4.0], [2.0, 5.0]), None)
    assert st.added == 0
    np.testing.assert_array_equal(st.F, np.vstack([[-1.0, 4.0], F[1:]]))
    np.testing.assert_array_equal(st.X[1:], np.arange(12, dtype=float).reshape(6, 2)[1:])


def _evaluate(problem: Any, X: np.ndarray) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {"F": np.empty((X.shape[0], problem.n_obj))}
    problem.evaluate(X, out)
    return out


def test_n_gen_counts_generations_of_pop_size_evaluations_and_an_hv_target_ends_the_run() -> None:
    problem = ZDT1Problem(n_var=6)
    config = GDE3Config.default(pop_size=10).to_dict()
    result = GDE3(config, kernel=NumPyKernel()).run(problem, ("n_gen", 12), seed=1)
    assert (result["evaluations"], result["generation"]) == (120, 11)

    target = {"target_value": 0.5, "reference_point": [1.1, 1.1], "max_evaluations": 5000}
    reached = GDE3(config, kernel=NumPyKernel()).run(problem, ("hv", target), seed=1)
    assert reached["hv_reached"] is True
    assert reached["evaluations"] < 5000 and reached["evaluations"] % 10 == 0


def test_the_same_seed_repeats_a_run_and_ask_tell_matches_run() -> None:
    problem = make_problem_selection("cec2009_cf6").instantiate()
    config = GDE3Config.default(pop_size=12).to_dict()
    first = GDE3(config, kernel=NumPyKernel()).run(problem, ("max_evaluations", 400), seed=9)
    second = GDE3(config, kernel=NumPyKernel()).run(problem, ("max_evaluations", 400), seed=9)
    np.testing.assert_array_equal(first["X"], second["X"])

    algorithm = GDE3(config, kernel=NumPyKernel())
    algorithm.initialize(problem, ("max_evaluations", 400), seed=9)
    while not algorithm.should_terminate():
        X = algorithm.ask()
        out: dict[str, np.ndarray] = {}
        problem.evaluate(X, out)
        algorithm.tell(out)
    stepped = algorithm.result()
    for key in ("X", "F", "G"):
        np.testing.assert_array_equal(first[key], stepped[key])
    np.testing.assert_array_equal(first["population"]["X"], stepped["population"]["X"])


@pytest.mark.parametrize("problem_name", ["zdt1", "cec2009_cf6", "c1dtlz1"])
def test_the_engines_give_the_same_run(problem_name: str) -> None:
    problem = make_problem_selection(problem_name).instantiate()
    runs = {engine: _run(problem, 1500, seed=3, pop_size=30, kernel=_kernel(engine)) for engine in ("numpy", "numba", "moocore")}
    reference = runs["numpy"]
    for engine, result in runs.items():
        np.testing.assert_array_equal(result["population"]["X"], reference["population"]["X"], err_msg=engine)
        np.testing.assert_array_equal(result["F"], reference["F"], err_msg=engine)


def test_the_population_stays_at_pop_size_between_generations_and_grows_within_them() -> None:
    problem = ZDT1Problem(n_var=10)
    algorithm = GDE3(GDE3Config.default(pop_size=20).to_dict(), kernel=NumPyKernel())
    algorithm.initialize(problem, ("max_evaluations", 2000), seed=5)
    st = algorithm.state
    assert st is not None
    while not algorithm.should_terminate():
        algorithm.tell(_evaluate(problem, algorithm.ask()))
        assert st.X.shape[0] == 20 and 0 <= st.added <= 20
    assert st.growth > 0


def test_with_one_objective_the_population_never_grows() -> None:
    class Sphere:
        n_var, n_obj, n_constraints, encoding = 4, 1, 0, "real"
        xl, xu = -5.0, 5.0

        def evaluate(self, X: np.ndarray, out: dict[str, Any]) -> None:
            out["F"] = np.sum(np.asarray(X) ** 2, axis=1, keepdims=True)

    algorithm = GDE3(GDE3Config.default(pop_size=10).to_dict(), kernel=NumPyKernel())
    algorithm.initialize(Sphere(), ("max_evaluations", 1000), seed=1)
    best = []
    while not algorithm.should_terminate():
        X = algorithm.ask()
        algorithm.tell(_evaluate(Sphere(), X))
        assert algorithm.state is not None and algorithm.state.added == 0
        best.append(float(algorithm.state.F.min()))
    # Eq. 4: a trial replaces its target when it is no worse, so the best value never increases.
    assert all(b <= a for a, b in zip(best, best[1:], strict=False)) and best[-1] < best[0]


def test_a_constrained_run_returns_feasible_non_dominated_solutions() -> None:
    problem = make_problem_selection("cec2009_cf6").instantiate()
    result = _run(problem, 3000, pop_size=40)
    assert result["G"] is not None and np.all(result["G"] <= 0.0)
    _assert_mutually_non_dominated(result["F"])
    population = _run(problem, 3000, pop_size=40, result_mode="population")
    assert population["F"].shape == (40, 2)
    np.testing.assert_array_equal(population["F"], population["population"]["F"])


def test_without_a_feasible_vector_the_result_is_the_first_front_in_violation_space() -> None:
    problem = make_problem_selection("cec2009_cf6").instantiate()
    algorithm = GDE3(GDE3Config.default(pop_size=6).to_dict(), kernel=NumPyKernel())
    algorithm.initialize(problem, ("max_evaluations", 6), seed=1)
    st = algorithm.state
    assert st is not None
    st.G = np.array([[0.5, 0.0], [0.1, 0.2], [0.3, 0.3], [0.0, 0.4], [0.6, 0.6], [0.1, 0.2]])
    st.C = constraint_violations(st.G, 6, "feasibility")
    result = algorithm.result()
    # Rows 0, 1, 3 and 5 are non-dominated in violation space; 2 is dominated by 1 and 4 by every other.
    np.testing.assert_array_equal(result["G"], st.G[[0, 1, 3, 5]])


class _Recorder:
    def __init__(self) -> None:
        self.generations: list[tuple[int, int, int]] = []

    def on_start(self, ctx: Any = None) -> None:
        pass

    def on_generation(self, generation: int, F: Any = None, X: Any = None, stats: Any = None) -> None:
        self.generations.append((generation, int(stats["evals"]), int(np.asarray(F).shape[0])))

    def on_end(self, final_F: Any = None, final_stats: Any = None) -> None:
        pass


def test_the_live_callback_gets_a_generation_per_pop_size_evaluations() -> None:
    recorder = _Recorder()
    config = GDE3Config.default(pop_size=10).to_dict()
    GDE3(config, kernel=NumPyKernel()).run(ZDT1Problem(n_var=6), ("max_evaluations", 45), seed=1, live_viz=recorder)
    assert recorder.generations == [(0, 10, 10), (1, 20, 10), (2, 30, 10), (3, 40, 10), (4, 45, 10)]


def test_the_external_archive_receives_every_evaluated_trial_vector() -> None:
    problem = ZDT1Problem(n_var=6)
    archived = GDE3Config.builder().pop_size(10).external_archive(capacity=None).build().to_dict()
    result = GDE3(archived, kernel=NumPyKernel()).run(problem, ("max_evaluations", 200), seed=2)
    assert "archive" in result
    _assert_mutually_non_dominated(result["F"])
    # The archive holds the non-dominated vectors of every evaluation, so the population's front is inside it.
    population_front = result["population"]["F"][first_front(result["population"]["F"], np.zeros((10, 0)))]
    archive = {tuple(row) for row in result["archive"]["F"].tolist()}
    assert all(tuple(row) in archive or np.any(np.all(result["F"] <= row, axis=1)) for row in population_front.tolist())


def test_gde3_needs_real_variables() -> None:
    knapsack = make_problem_selection("bin_knapsack").instantiate()
    with pytest.raises(ValueError, match="needs real variables"):
        _run(knapsack, 50)


# ---------------------------------------------------------------------------
# Configuration and registry
# ---------------------------------------------------------------------------


def test_the_default_configuration_is_jmetals_gde3_runner() -> None:
    config = GDE3Config.default()
    assert (config.pop_size, config.cr, config.f, config.repair) == (100, 0.5, 0.5, "auto")
    assert GDE3Config.from_dict(config.to_dict()) == config
    built = GDE3Config.builder().pop_size(40).cr(0.2).f(0.2).repair("reflect").build()
    assert (built.pop_size, built.cr, built.f, built.repair) == (40, 0.2, 0.2, ("reflect", {}))


@pytest.mark.parametrize(
    ("field", "value"),
    [("pop_size", 3), ("cr", -0.1), ("cr", 1.5), ("cr", True), ("f", 0.0), ("f", -0.5), ("f", math.inf), ("f", math.nan), ("f", "0.5")],
)
def test_invalid_settings_are_rejected(field: str, value: object) -> None:
    with pytest.raises(ConfigurationError):
        GDE3Config.from_dict({**GDE3Config.default().to_dict(), field: value})
    with pytest.raises(ConfigurationError):
        GDE3({**GDE3Config.default().to_dict(), field: value}).run(ZDT1Problem(n_var=6), ("max_evaluations", 100), seed=1)


def test_gde3_is_a_registered_built_in() -> None:
    assert "gde3" in get_builtin_algorithm_names()
    assert isinstance(resolve_algorithm("gde3")(GDE3Config.default().to_dict(), NumPyKernel()), GDE3)
    assert initial_evaluations("gde3", 100) == 100
    violation = minimum_violation("gde3", pop_size=3)
    assert violation is not None and violation.minimum == 4
    result = vamos.optimize(ZDT1Problem(n_var=6), algorithm="gde3", max_evaluations=300, seed=1, engine="numpy")
    assert result.data["evaluations"] == 300
    assert result.F.shape[1] == 2
