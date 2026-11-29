"""PESA-II (Corne, Jerram, Knowles and Oates, 2001) in PESA (Corne, Knowles and Oates, 2000).

Region-based selection, PESA's archive incorporation, the candidates of an internal population, the
runs and the configuration.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

import vamos
from vamos.algorithms import PESA2Config
from vamos.engine.algorithm.catalog import initial_evaluations, minimum_violation
from vamos.engine.algorithm.components.grid_archive import cell_groups, grid_cells, most_crowded, violations
from vamos.engine.algorithm.pesa2 import (
    PESA2,
    REFERENCE_KERNELS,
    PESA2State,
    incorporate,
    make_candidates,
    non_dominated_within,
    occupied_hyperboxes,
    offer,
    region_based_selection,
)
from vamos.engine.algorithm.pesa2.setup import build_pesa2_variation
from vamos.engine.algorithm.registry import get_builtin_algorithm_names, resolve_algorithm
from vamos.foundation.exceptions import BackendNotAvailableError, ConfigurationError
from vamos.foundation.kernel.numpy_backend import NumPyKernel
from vamos.foundation.kernel.registry import resolve_kernel
from vamos.foundation.problem.binary import BinaryKnapsackProblem
from vamos.foundation.problem.classic_constrained import ClassicConstrainedProblem
from vamos.foundation.problem.integer import IntegerResourceAllocationProblem
from vamos.foundation.problem.mixed import MixedDesignProblem
from vamos.foundation.problem.tsp import TSPProblem
from vamos.foundation.problem.zdt1 import ZDT1Problem


def _config(pop_size: int = 20, n_var: int = 10, **fields: Any) -> dict[str, Any]:
    return {**PESA2Config.default(pop_size=pop_size, n_var=n_var).to_dict(), **fields}


def _run(problem: Any, budget: int, *, seed: int = 1, pop_size: int = 20, **fields: Any) -> dict[str, Any]:
    config = PESA2Config.default(pop_size=pop_size, n_var=problem.n_var, encoding=getattr(problem, "encoding", "real")).to_dict()
    return PESA2({**config, **fields}, kernel=NumPyKernel()).run(problem, ("max_evaluations", budget), seed=seed)


def _assert_mutually_non_dominated(F: np.ndarray) -> None:
    for i in range(F.shape[0]):
        others = np.delete(F, i, axis=0)
        dominated = np.all(others <= F[i], axis=1) & np.any(others < F[i], axis=1)
        assert not dominated.any(), f"row {i} is dominated"


# ---------------------------------------------------------------------------
# Region-based selection (Corne et al., 2001, section 2.2)
# ---------------------------------------------------------------------------


def test_the_hyperboxes_are_the_occupied_cells_of_the_grid_over_the_archive() -> None:
    F = np.array([[0.0, 1.0], [0.1, 0.9], [1.0, 0.0], [0.05, 0.95]])
    box, counts = occupied_hyperboxes(F, 1)
    # Cell (0, 1) holds three members and cell (1, 0) one.
    assert counts[box].tolist() == [3, 3, 1, 3]
    assert sorted(counts.tolist()) == [1, 3]


def test_cell_groups_number_the_cells_alike_with_keys_and_with_rows() -> None:
    cells = np.random.default_rng(2).integers(0, 32, (300, 3))
    keyed, keyed_counts = cell_groups(cells, 5)
    rows, row_counts = cell_groups(cells)
    np.testing.assert_array_equal(keyed, rows)
    np.testing.assert_array_equal(keyed_counts, row_counts)


def test_with_two_occupied_hyperboxes_the_less_crowded_one_wins_three_times_in_four() -> None:
    """The paper's analysis: "The chance of choosing the least-occupied box ... is 1 - (1/2)^2 = 0.75"."""
    F = np.array([[0.0, 1.0], [0.05, 0.95], [0.1, 0.9], [0.02, 0.97], [1.0, 0.0]])
    rows = region_based_selection(F, 1, 40_000, np.random.default_rng(5))
    alone = float(np.mean(rows == 4))
    assert abs(alone - 0.75) < 0.01
    # A member of the crowded hyperbox is drawn uniformly at random.
    crowded = np.bincount(rows[rows != 4], minlength=4)
    assert np.all(np.abs(crowded / crowded.sum() - 0.25) < 0.02)


def test_two_hyperboxes_with_as_many_members_win_as_often() -> None:
    F = np.array([[0.0, 1.0], [0.1, 0.9], [0.9, 0.1], [1.0, 0.0]])
    rows = region_based_selection(F, 1, 20_000, np.random.default_rng(6))
    assert abs(float(np.mean(rows < 2)) - 0.5) < 0.015


def test_a_single_hyperbox_gives_its_members_uniformly() -> None:
    rows = region_based_selection(np.array([[0.5, 0.5], [0.5, 0.5], [0.5, 0.5]]), 5, 9_000, np.random.default_rng(7))
    assert np.all(np.abs(np.bincount(rows, minlength=3) / 9_000 - 1 / 3) < 0.02)


# ---------------------------------------------------------------------------
# PESA's archive incorporation (Corne et al., 2000, section 2)
# ---------------------------------------------------------------------------


def _state(archive_F: list[list[float]], *, capacity: int = 10, seed: int = 0, bisections: int = 1) -> PESA2State:
    """A state whose archive rows have ``X`` 0, 1, ..."""
    F = np.asarray(archive_F, dtype=float)
    n = F.shape[0]
    return PESA2State(
        X=np.arange(n, dtype=float).reshape(n, 1),
        F=F,
        G=None,
        rng=np.random.default_rng(seed),
        pop_size=capacity,
        constraint_mode="feasibility",
        V=np.zeros(n),
        bisections=bisections,
        kernels=REFERENCE_KERNELS,
    )


def _offer(st: PESA2State, f: list[float], v: float = 0.0) -> bool:
    return offer(st, np.array([9.0]), np.asarray(f, dtype=float), None, v)


def test_a_dominated_candidate_does_not_enter() -> None:
    st = _state([[0.2, 0.8], [0.5, 0.3]])
    assert not _offer(st, [0.6, 0.4])
    assert st.F.tolist() == [[0.2, 0.8], [0.5, 0.3]]
    # A smaller violation dominates whatever the objectives.
    st.V = np.array([0.0, 0.0])
    assert not _offer(st, [0.0, 0.0], v=0.5)


def test_a_candidate_that_repeats_a_member_is_not_dominated_and_enters() -> None:
    """ "A candidate may enter the archive if ... is not dominated by any current member": a repeat is not dominated."""
    st = _state([[0.2, 0.8], [0.5, 0.3]])
    assert _offer(st, [0.5, 0.3])
    assert st.F.tolist() == [[0.2, 0.8], [0.5, 0.3], [0.5, 0.3]]
    assert st.X.ravel().tolist() == [0.0, 1.0, 9.0]
    # It does not dominate the member it repeats, and a member with a smaller violation still rejects it.
    assert not _offer(st, [0.5, 0.3], v=0.1)


def test_a_full_archive_takes_a_repeat_by_the_squeeze_factor() -> None:
    """A repeat joins its member's hyperbox: in an over-full archive, the members of the most crowded hyperboxes may leave."""
    leavers = set()
    for seed in range(30):
        st = _state([[0.0, 1.0], [0.1, 0.9], [1.0, 0.0]], capacity=3, seed=seed)
        _offer(st, [0.1, 0.9])
        rows = [tuple(row) for row in st.F.tolist()]
        assert len(rows) == 3 and (1.0, 0.0) in rows
        leavers.add(int(({0.0, 1.0, 9.0} - set(st.X.ravel().tolist())).pop()))
    # The three members of cell (0, 1), the repeat (X 9) included, leave in turn.
    assert leavers == {0, 1, 9}


def test_a_candidate_enters_and_removes_the_members_it_dominates() -> None:
    st = _state([[0.2, 0.8], [0.5, 0.3], [0.6, 0.25]], capacity=3)
    assert _offer(st, [0.4, 0.2])
    assert st.F.tolist() == [[0.2, 0.8], [0.4, 0.2]]
    assert st.X.ravel().tolist() == [0.0, 9.0]


def test_an_over_full_archive_loses_an_arbitrary_member_of_maximal_squeeze_factor_perhaps_the_candidate() -> None:
    """ "removing an arbitrary chromosome which has this squeeze factor", the candidate counted in the population."""
    archive = [[0.0, 1.0], [0.1, 0.9], [1.0, 0.0]]
    leavers = set()
    for seed in range(40):
        st = _state(archive, capacity=3, seed=seed)
        # The candidate joins the crowded cell (0, 1) of the over-full archive: three members there.
        stayed = _offer(st, [0.05, 0.95])
        rows = {tuple(row) for row in st.F.tolist()}
        assert len(rows) == 3 and (1.0, 0.0) in rows
        (left,) = {(0.0, 1.0), (0.1, 0.9), (0.05, 0.95)} - rows
        assert stayed is (left != (0.05, 0.95))
        leavers.add(left)
    assert leavers == {(0.0, 1.0), (0.1, 0.9), (0.05, 0.95)}


def test_a_candidate_in_a_less_crowded_hyperbox_of_an_over_full_archive_stays() -> None:
    for seed in range(10):
        st = _state([[0.0, 1.0], [0.1, 0.9], [1.0, 0.0]], capacity=3, seed=seed)
        # The candidate's cell (1, 1) holds it alone; a member of the crowded cell (0, 1) leaves.
        assert _offer(st, [0.6, 0.6])
        assert {tuple(row) for row in st.F.tolist()} & {(0.0, 1.0), (0.1, 0.9)} != {(0.0, 1.0), (0.1, 0.9)}
        assert (0.6, 0.6) in {tuple(row) for row in st.F.tolist()}


def test_the_most_crowded_members_are_those_of_maximal_squeeze_factor() -> None:
    F = np.array([[0.0, 1.0], [0.1, 0.9], [1.0, 0.0], [0.05, 0.95]])
    assert most_crowded(F, 1).tolist() == [0, 1, 3]
    cells, _ = grid_cells(F, F.min(axis=0), F.max(axis=0), 1)
    assert cells.tolist() == [[0, 1], [0, 1], [1, 0], [0, 1]]


def test_a_candidate_another_candidate_dominates_does_not_enter() -> None:
    """ "A candidate may enter the archive if it is non-dominated within IP"."""
    F = np.array([[0.5, 0.5], [0.4, 0.4], [0.5, 0.5], [0.1, 0.9]])
    assert non_dominated_within(F, np.zeros(4)).tolist() == [False, True, False, True]
    # Under constrained dominance, a smaller violation dominates; equal rows do not dominate each other.
    assert non_dominated_within(F[[0, 2]], np.array([0.0, 0.0])).tolist() == [True, True]
    assert non_dominated_within(F[[0, 1]], np.array([0.0, 1.0])).tolist() == [True, False]

    st = _state([[0.0, 1.0], [1.0, 0.0]])
    entered = incorporate(st, np.array([[5.0], [6.0]]), np.array([[0.6, 0.6], [0.5, 0.5]]), None)
    # The archive would take the first candidate, but the second dominates it.
    assert entered == 1 and st.F.tolist() == [[0.0, 1.0], [1.0, 0.0], [0.5, 0.5]]


def test_a_feasible_candidate_removes_infeasible_members() -> None:
    st = _state([[0.0, 0.0]])
    st.G, st.V = np.array([[1.0]]), np.array([1.0])
    incorporate(st, np.array([[5.0]]), np.array([[3.0, 3.0]]), np.array([[-1.0]]))
    assert st.F.tolist() == [[3.0, 3.0]] and st.G is not None and st.G.tolist() == [[-1.0]]
    assert violations(np.array([[np.nan]]), 1, "feasibility").tolist() == [np.inf]


# ---------------------------------------------------------------------------
# The candidates of an internal population (PESA's step 3)
# ---------------------------------------------------------------------------


def _variation_state(crossover_prob: float, mutation_prob: float) -> PESA2State:
    problem = ZDT1Problem(n_var=6)
    config = PESA2Config.builder().pop_size(8).crossover("sbx", prob=crossover_prob, eta=20.0).mutation("pm", prob=mutation_prob, eta=20.0)
    variation = build_pesa2_variation(config.build().to_dict(), "real", np.zeros(6), np.ones(6), problem)
    rng = np.random.default_rng(3)
    X = rng.random((8, 6))
    st = _state(rng.random((8, 2)).tolist(), capacity=8, seed=4, bisections=2)
    st.X, st.variation = X, variation
    return st


def test_without_crossover_a_candidate_is_a_mutated_archive_member() -> None:
    """ "With probability (1 - p_C), select one parent and mutate it to produce a child"."""
    st = _variation_state(crossover_prob=0.0, mutation_prob=0.0)
    candidates = make_candidates(st, 30)
    assert candidates.shape == (30, 6)
    assert all(np.any(np.all(st.X == row, axis=1)) for row in candidates)


def test_with_crossover_a_candidate_is_one_child_of_two_parents() -> None:
    st = _variation_state(crossover_prob=1.0, mutation_prob=0.0)
    candidates = make_candidates(st, 30)
    assert candidates.shape == (30, 6)
    # Each candidate has its own child: most are no archive member.
    assert sum(np.any(np.all(st.X == row, axis=1)) for row in candidates) < 15
    assert np.all((candidates >= 0.0) & (candidates <= 1.0))


# ---------------------------------------------------------------------------
# Runs
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("budget", [10, 11, 37, 600])
def test_a_run_spends_its_exact_budget_and_keeps_a_non_dominated_archive(budget: int) -> None:
    result = _run(ZDT1Problem(n_var=10), budget, seed=4)
    F = result["F"]
    assert result["evaluations"] == budget
    assert 1 <= F.shape[0] <= 20
    _assert_mutually_non_dominated(F)
    np.testing.assert_array_equal(result["population"]["F"], F)
    # The last internal population is the budget's remainder, or a full one.
    assert result["internal_population"]["X"].shape == ((budget - 10) % 10 or 10, 10)


def test_the_archive_fills_and_converges_on_zdt1() -> None:
    result = _run(ZDT1Problem(n_var=30), 20_000, seed=1, pop_size=50)
    F = result["F"]
    assert F.shape[0] == 50
    assert float(np.max(F[:, 1] - (1.0 - np.sqrt(F[:, 0])))) < 0.05
    assert F[:, 0].max() - F[:, 0].min() > 0.9


def test_a_budget_below_the_internal_population_is_rejected() -> None:
    with pytest.raises(ValueError, match="internal_population_size"):
        _run(ZDT1Problem(n_var=10), 9)
    assert _run(ZDT1Problem(n_var=10), 4, internal_population_size=4)["evaluations"] == 4


def test_n_gen_counts_generations_of_pop_size_evaluations_and_an_hv_target_ends_a_generation() -> None:
    problem = ZDT1Problem(n_var=10)
    config = _config(pop_size=20)
    result = PESA2(config, kernel=NumPyKernel()).run(problem, ("n_gen", 3), seed=1)
    # Three generations of 20 evaluations each make six internal populations of 10.
    assert (result["evaluations"], result["generation"]) == (60, 5)
    reachable = {"target_value": 0.1, "reference_point": [11.0, 11.0], "max_evaluations": 2000}
    early = PESA2(config, kernel=NumPyKernel()).run(problem, ("hv", reachable), seed=1)
    # The target is measured after each internal population: the initial one reaches it.
    assert early["hv_reached"] and early["evaluations"] == 10


def test_the_same_seed_repeats_a_run_and_ask_tell_matches_run() -> None:
    problem = ZDT1Problem(n_var=10)
    config = _config(pop_size=15)
    first = PESA2(config, kernel=NumPyKernel()).run(problem, ("max_evaluations", 405), seed=7)
    second = PESA2(config, kernel=NumPyKernel()).run(problem, ("max_evaluations", 405), seed=7)
    np.testing.assert_array_equal(first["F"], second["F"])

    algorithm = PESA2(config, kernel=NumPyKernel())
    algorithm.initialize(problem, ("max_evaluations", 405), seed=7)
    while not algorithm.should_terminate():
        X = algorithm.ask()
        out = {"F": np.empty((X.shape[0], 2))}
        problem.evaluate(X, out)
        algorithm.tell(out["F"])
    told = algorithm.result()
    np.testing.assert_array_equal(told["X"], first["X"])
    np.testing.assert_array_equal(told["F"], first["F"])
    assert told["evaluations"] == 405


def test_tell_checks_the_rows_it_receives() -> None:
    algorithm = PESA2(_config(), kernel=NumPyKernel())
    algorithm.initialize(ZDT1Problem(n_var=10), ("max_evaluations", 100), seed=1)
    with pytest.raises(RuntimeError, match="ask"):
        algorithm.tell(np.zeros((10, 2)))
    X = algorithm.ask()
    with pytest.raises(RuntimeError, match="not yet consumed"):
        algorithm.ask()
    with pytest.raises(ValueError, match="objective rows"):
        algorithm.tell(np.zeros((X.shape[0] - 1, 2)))


def test_engines_give_the_same_run() -> None:
    """The engine changes the speed of the archive's decisions, not the run."""
    problem = ZDT1Problem(n_var=12)
    config = _config(pop_size=20, n_var=12)
    results = {}
    for engine in ("numpy", "numba", "moocore"):
        pytest.importorskip(engine)
        results[engine] = PESA2(config, kernel=resolve_kernel(engine)).run(problem, ("max_evaluations", 1500), seed=5)
    for result in results.values():
        np.testing.assert_array_equal(result["X"], results["numpy"]["X"])
        np.testing.assert_array_equal(result["F"], results["numpy"]["F"])


def test_only_the_numba_backend_compiles_the_archive_decisions() -> None:
    assert NumPyKernel().pesa2_kernels() is None
    for engine in ("moocore", "numba"):
        try:
            kernel = resolve_kernel(engine)
        except BackendNotAvailableError:
            continue
        assert (kernel.pesa2_kernels() is not None) == (engine == "numba")


def _candidate(rng: np.random.Generator, F: np.ndarray, kind: int) -> np.ndarray:
    """A member, a member moved a little, a random point or a point outside the archive's bounds."""
    member = F[int(rng.integers(F.shape[0]))].copy()
    if kind == 0:
        return member
    if kind == 1:
        return member + rng.choice([-0.05, 0.0, 0.05], member.size)
    if kind == 2:
        return rng.random(member.size)
    return member + 2.0


@pytest.mark.parametrize("seed", range(40))
def test_the_compiled_decisions_are_the_references(seed: int) -> None:
    """Archive comparisons and the most crowded members, on ties, boundaries, NaN and constant objectives."""
    pytest.importorskip("numba")
    kernels = resolve_kernel("numba").pesa2_kernels()
    assert kernels is not None
    rng = np.random.default_rng(seed)
    n_obj = (2, 3, 5, 13)[seed % 4]
    bisections = (1, 3, 5, 30)[seed % 4]
    F = rng.random((int(rng.integers(1, 40)), n_obj))
    if seed % 5 == 0:
        F = np.round(F * 4.0) / 4.0  # values on interval boundaries and repeated rows
    if seed % 7 == 0:
        F[:, 0] = 0.5  # a constant objective
    F = np.ascontiguousarray(F)
    V = np.where(rng.random(F.shape[0]) < 0.3, rng.choice([0.0, 0.5, np.inf], F.shape[0]), 0.0)
    for trial in range(30):
        f = np.ascontiguousarray(_candidate(rng, F, trial % 4))
        if seed % 11 == 0 and trial == 5:
            f[0] = np.nan
        v = float(rng.choice([0.0, 0.0, 0.5, np.inf]))
        dominated, beaten = REFERENCE_KERNELS.dominated_by_archive(F, V, f, v)
        got = kernels.dominated_by_archive(F, V, f, v)
        assert dominated == bool(got[0])
        np.testing.assert_array_equal(beaten, got[1])
        over_full = np.ascontiguousarray(np.vstack([F, f]))
        np.testing.assert_array_equal(REFERENCE_KERNELS.most_crowded(over_full, bisections), kernels.most_crowded(over_full, bisections))


class _Recorder:
    def __init__(self) -> None:
        self.generations: list[int] = []
        self.evals: list[int] = []

    def on_start(self, ctx: Any = None) -> None:
        pass

    def on_generation(self, generation: int, F: Any = None, X: Any = None, stats: Any = None) -> None:
        self.generations.append(generation)
        self.evals.append(int(stats["evals"]))

    def on_end(self, final_F: Any = None, final_stats: Any = None) -> None:
        pass

    def should_stop(self) -> bool:
        return False


def test_a_generation_is_one_internal_population() -> None:
    recorder = _Recorder()
    PESA2(_config(pop_size=10, n_var=5), kernel=NumPyKernel()).run(ZDT1Problem(n_var=5), ("max_evaluations", 36), seed=1, live_viz=recorder)
    assert recorder.generations == [0, 1, 2, 3]
    assert recorder.evals == [10, 20, 30, 36]


def test_the_external_archive_receives_every_evaluated_candidate() -> None:
    problem = ZDT1Problem(n_var=10)
    config = PESA2Config.builder().pop_size(5).crossover("sbx", prob=0.7, eta=20.0).mutation("pm", prob="1/n", eta=20.0)
    result = PESA2(config.external_archive(capacity=None).build().to_dict(), kernel=NumPyKernel()).run(
        problem, ("max_evaluations", 800), seed=3
    )
    archive_F = result["archive"]["F"]
    _assert_mutually_non_dominated(archive_F)
    # Each solution PESA-II archived was evaluated, so the unbounded archive holds it or a solution that dominates it.
    for f in result["population"]["F"]:
        assert np.any(np.all(archive_F <= f, axis=1))


class _Line:
    """``(x, 1 - x)`` on [0, 1]: every point is non-dominated."""

    n_var, n_obj, n_constraints, encoding = 1, 2, 0, "real"
    xl, xu = np.zeros(1), np.ones(1)

    def evaluate(self, X: np.ndarray, out: dict[str, Any]) -> None:
        out["F"] = np.column_stack([X[:, 0], 1.0 - X[:, 0]])


def test_the_external_archive_receives_the_candidates_the_opposition_initializer_drops() -> None:
    """The opposition-based initializer evaluates a point and its opposite and keeps one; the archive gets both."""
    config = PESA2Config.builder().pop_size(5).internal_population_size(1).crossover("sbx", prob=0.7, eta=20.0)
    config = config.mutation("pm", prob=1.0, eta=20.0).initializer("obl").external_archive(capacity=None)
    result = PESA2(config.build().to_dict(), kernel=NumPyKernel()).run(_Line(), ("max_evaluations", 2), seed=1)
    assert result["evaluations"] == 2
    assert result["population"]["F"].shape[0] == 1
    assert result["archive"]["F"].shape[0] == 2


@pytest.mark.parametrize(
    ("problem", "check"),
    [
        (BinaryKnapsackProblem(n_var=20), lambda X: set(np.unique(X)) <= {0, 1}),
        (IntegerResourceAllocationProblem(n_var=8), lambda X: np.all(X == np.round(X))),
        (TSPProblem(n_cities=8), lambda X: all(sorted(row) == list(range(8)) for row in X.astype(int))),
        (MixedDesignProblem(), lambda X: X.shape[1] == 9),
    ],
    ids=["binary", "integer", "permutation", "mixed"],
)
def test_pesa2_runs_every_encoding_with_its_variation(problem: Any, check: Any) -> None:
    result = vamos.optimize(problem, algorithm="pesa2", pop_size=10, max_evaluations=300, seed=1, engine="numpy")
    assert 1 <= result.F.shape[0] <= 10
    assert check(np.asarray(result.X))


def test_pesa2_keeps_the_feasible_solutions_of_a_constrained_problem() -> None:
    result = vamos.optimize(
        ClassicConstrainedProblem("binh2"), algorithm="pesa2", pop_size=20, max_evaluations=2000, seed=1, engine="numpy"
    )
    G = result.data["G"]
    assert G is not None and np.all(np.asarray(G) <= 0.0)


# ---------------------------------------------------------------------------
# Configuration and registry
# ---------------------------------------------------------------------------


def test_the_default_configuration_is_the_papers() -> None:
    config = PESA2Config.default(n_var=30)
    assert (config.pop_size, config.internal_population_size, config.bisections) == (100, 10, 5)
    assert config.crossover == ("sbx", {"prob": 0.7, "eta": 20.0})
    assert config.mutation == ("pm", {"prob": 1.0 / 30, "eta": 20.0})
    # Table 1: uniform crossover with rate 0.7 and bit-flip mutation 1/L.
    binary = PESA2Config.default(n_var=20, encoding="binary")
    assert (binary.crossover, binary.mutation) == (("uniform", {"prob": 0.7}), ("bitflip", {"prob": 1.0 / 20}))
    for encoding in ("integer", "permutation", "mixed"):
        assert PESA2Config.default(n_var=8, encoding=encoding).crossover[1]["prob"] == 0.7
    assert PESA2Config.from_dict(config.to_dict()) == config


@pytest.mark.parametrize(
    ("field", "value"),
    [("pop_size", 0), ("internal_population_size", 0), ("internal_population_size", 2.5), ("bisections", 0), ("bisections", 31)],
)
def test_invalid_settings_are_rejected(field: str, value: object) -> None:
    with pytest.raises(ConfigurationError, match=field):
        PESA2Config.from_dict({**_config(n_var=4), field: value})


def test_pesa2_is_a_registered_built_in_that_starts_from_its_internal_population() -> None:
    assert "pesa2" in get_builtin_algorithm_names()
    assert isinstance(resolve_algorithm("pesa2")(_config(n_var=4), NumPyKernel()), PESA2)
    assert initial_evaluations("pesa2", 100) == 10
    assert initial_evaluations("pesa2", 100, internal_population_size=25) == 25
    assert minimum_violation("pesa2", pop_size=1, n_obj=1) is None
    result = vamos.optimize(ZDT1Problem(n_var=8), algorithm="pesa2", pop_size=12, max_evaluations=500, seed=1, engine="numpy")
    assert 1 <= result.F.shape[0] <= 12
    assert result.data["internal_population"]["F"].shape == (10, 2)
    with pytest.raises(ConfigurationError, match="internal population"):
        vamos.optimize(ZDT1Problem(n_var=8), algorithm="pesa2", max_evaluations=9, seed=1, engine="numpy")
