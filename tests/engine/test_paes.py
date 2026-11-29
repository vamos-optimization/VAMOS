"""PAES (Knowles and Corne, 1999 and 2000): its grid, its acceptance logic, its runs and its configuration."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest

import vamos
from vamos.algorithms import PAESConfig
from vamos.engine.algorithm.catalog import initial_evaluations, minimum_violation
from vamos.engine.algorithm.components.grid_archive import crowding_of, grid_cells, member_crowding, violations
from vamos.engine.algorithm.paes import PAES, PAESState, paes_step
from vamos.engine.algorithm.paes.acceptance import REFERENCE_KERNELS, dominance
from vamos.engine.algorithm.paes.mutation import PolynomialClipMutation, build_paes_mutation
from vamos.engine.algorithm.registry import get_builtin_algorithm_names, resolve_algorithm
from vamos.engine.variation.pipeline import VariationPipeline
from vamos.foundation.exceptions import BackendNotAvailableError, ConfigurationError
from vamos.foundation.kernel.numpy_backend import NumPyKernel
from vamos.foundation.kernel.registry import resolve_kernel
from vamos.foundation.problem.binary import BinaryKnapsackProblem
from vamos.foundation.problem.classic_constrained import ClassicConstrainedProblem
from vamos.foundation.problem.integer import IntegerResourceAllocationProblem
from vamos.foundation.problem.mixed import MixedDesignProblem
from vamos.foundation.problem.tsp import TSPProblem
from vamos.foundation.problem.zdt1 import ZDT1Problem


def _run(problem: Any, budget: int, *, seed: int = 1, pop_size: int = 20, **fields: Any) -> dict[str, Any]:
    config = PAESConfig.default(pop_size=pop_size, n_var=problem.n_var, encoding=getattr(problem, "encoding", "real")).to_dict()
    return PAES({**config, **fields}, kernel=NumPyKernel()).run(problem, ("max_evaluations", budget), seed=seed)


def _assert_mutually_non_dominated(F: np.ndarray) -> None:
    for i in range(F.shape[0]):
        others = np.delete(F, i, axis=0)
        dominated = np.all(others <= F[i], axis=1) & np.any(others < F[i], axis=1)
        assert not dominated.any(), f"row {i} is dominated"


# ---------------------------------------------------------------------------
# The adaptive grid
# ---------------------------------------------------------------------------


def _jmetal_position(value: float, lower: float, upper: float, bisections: int) -> int:
    """The position on one objective of jMetal's ``AdaptiveGrid.location``: recursive bisection."""
    if value == lower:
        return 0
    if value == upper:
        return 2**bisections - 1
    size, account, ranges, position = upper - lower, lower, 2**bisections, 0
    for _ in range(bisections):
        size /= 2.0
        ranges //= 2
        if value > account + size:
            position += ranges
            account += size
    return position


def test_the_grid_bisects_each_objective_as_jmetals_adaptive_grid() -> None:
    """A value on the boundary between two intervals belongs to the lower one, as in jMetal."""
    rng = np.random.default_rng(3)
    lower, upper = np.array([0.0, -2.0, 10.0]), np.array([1.0, 3.0, 10.5])
    edges = lower + np.outer(np.arange(33) / 32.0, upper - lower)
    F = np.vstack([lower + rng.random((500, 3)) * (upper - lower), edges])
    cells, inside = grid_cells(F, lower, upper, 5)
    expected = [[_jmetal_position(row[j], lower[j], upper[j], 5) for j in range(3)] for row in F]
    assert inside.all()
    np.testing.assert_array_equal(cells, expected)


def test_points_outside_the_bounds_lie_outside_the_grid_and_a_constant_objective_has_one_interval() -> None:
    cells, inside = grid_cells(np.array([[1.5, 0.5], [0.5, 0.5], [0.2, 0.7]]), np.array([0.0, 0.5]), np.array([1.0, 0.5]), 3)
    assert inside.tolist() == [False, True, False]
    assert cells[1].tolist() == [3, 0]


def test_crowding_is_the_number_of_archive_members_in_a_cell() -> None:
    archive = np.array([[0.0, 1.0], [0.1, 0.9], [1.0, 0.0]])
    members, points = crowding_of(archive, np.array([[0.05, 0.95], [2.0, 2.0]]), 1)
    assert members.tolist() == [2, 2, 1]
    # A point outside the archive's bounds lies in no member's cell.
    assert points.tolist() == [2, 0]


# ---------------------------------------------------------------------------
# Constrained dominance and the acceptance logic (Figures 1 and 2)
# ---------------------------------------------------------------------------


def test_constrained_dominance_compares_the_violation_first_and_a_nan_constraint_is_infinite() -> None:
    assert dominance(np.array([5.0, 5.0]), 0.0, np.array([0.0, 0.0]), 0.1) == 1
    assert dominance(np.array([0.0, 1.0]), 0.0, np.array([0.0, 2.0]), 0.0) == 1
    assert dominance(np.array([1.0, 1.0]), 0.0, np.array([0.0, 2.0]), 0.0) == 0
    assert dominance(np.array([1.0, 1.0]), 0.3, np.array([1.0, 1.0]), 0.3) == 0
    assert violations(np.array([[0.5, -1.0], [np.nan, 0.0], [-1.0, -2.0]]), 3, "feasibility").tolist() == [0.5, math.inf, 0.0]
    assert violations(np.array([[0.5]]), 1, "none").tolist() == [0.0]


def _state(
    archive_F: list[list[float]],
    current_F: list[float],
    *,
    capacity: int = 10,
    seed: int = 0,
    G: np.ndarray | None = None,
    current_G: np.ndarray | None = None,
) -> PAESState:
    """A state whose archive rows have ``X`` 0, 1, ... and whose current solution has ``X`` -1; one bisection."""
    F = np.asarray(archive_F, dtype=float)
    n = F.shape[0]
    return PAESState(
        X=np.arange(n, dtype=float).reshape(n, 1),
        F=F,
        G=G,
        rng=np.random.default_rng(seed),
        pop_size=capacity,
        constraint_mode="feasibility",
        V=violations(G, n, "feasibility"),
        current_X=np.array([[-1.0]]),
        current_F=np.asarray(current_F, dtype=float).reshape(1, -1),
        current_G=current_G,
        current_V=float(violations(current_G, 1, "feasibility")[0]),
        bisections=1,
        kernels=REFERENCE_KERNELS,
    )


def _step(st: PAESState, f: list[float], g: list[float] | None = None) -> str:
    return paes_step(st, np.array([9.0]), np.asarray(f, dtype=float), None if g is None else np.asarray(g, dtype=float))


def test_a_mutant_the_current_solution_dominates_is_discarded() -> None:
    st = _state([[0.2, 0.8], [0.8, 0.2]], [0.2, 0.8])
    assert _step(st, [0.3, 0.9]) == "discarded"
    assert st.F.tolist() == [[0.2, 0.8], [0.8, 0.2]]
    assert st.current_X.tolist() == [[-1.0]]


def test_a_mutant_that_dominates_the_current_solution_replaces_it_and_is_archived() -> None:
    st = _state([[0.2, 0.8], [0.8, 0.2]], [0.2, 0.8])
    assert _step(st, [0.1, 0.7]) == "accepted"
    # The archived current solution is dominated, so it leaves the archive.
    assert st.F.tolist() == [[0.8, 0.2], [0.1, 0.7]]
    assert st.current_X.tolist() == [[9.0]] and st.current_F.tolist() == [[0.1, 0.7]]


@pytest.mark.parametrize("mutant", [[0.6, 0.4], [0.5, 0.3]], ids=["dominated", "repeated"])
def test_a_mutant_an_archive_member_dominates_or_repeats_is_rejected(mutant: list[float]) -> None:
    st = _state([[0.2, 0.8], [0.5, 0.3]], [0.2, 0.8])
    assert _step(st, mutant) == "rejected"
    assert st.F.tolist() == [[0.2, 0.8], [0.5, 0.3]]
    assert st.current_X.tolist() == [[-1.0]]


def test_a_mutant_that_dominates_archive_members_removes_them_and_is_accepted() -> None:
    """Figure 2: "Remove all dominated members of the archive", "Add candidate", "Accept candidate"."""
    st = _state([[0.0, 1.0], [0.1, 0.9], [0.5, 0.3], [0.7, 0.2]], [0.1, 0.9])
    # The mutant's cell then holds as many members as the current solution's, two, yet it is
    # accepted because it dominated a member.
    assert _step(st, [0.4, 0.25]) == "accepted"
    assert st.F.tolist() == [[0.0, 1.0], [0.1, 0.9], [0.7, 0.2], [0.4, 0.25]]
    assert st.current_X.tolist() == [[9.0]]


def test_an_archived_mutant_is_accepted_only_in_a_less_crowded_cell_than_the_current_solution() -> None:
    archive = [[0.0, 1.0], [0.1, 0.9], [1.0, 0.0]]
    alone = _state(archive, [0.1, 0.9])
    # Cell (1, 1) holds the mutant alone; the current solution's cell (0, 1) holds two members.
    assert _step(alone, [0.6, 0.6]) == "accepted"
    assert alone.F.shape[0] == 4 and alone.current_X.tolist() == [[9.0]]

    crowded = _state(archive, [0.1, 0.9])
    # The mutant joins the current solution's cell: three members each, not fewer.
    assert _step(crowded, [0.05, 0.95]) == "archived"
    assert crowded.F.shape[0] == 4 and crowded.current_X.tolist() == [[-1.0]]


def test_a_full_archive_takes_a_mutant_from_a_less_crowded_cell_in_place_of_a_member_of_the_most_crowded() -> None:
    archive = [[0.0, 1.0], [0.1, 0.9], [1.0, 0.0]]
    leavers = set()
    for seed in range(20):
        st = _state(archive, [1.0, 0.0], capacity=3, seed=seed)
        assert _step(st, [0.6, 0.6]) == "archived"
        rows = [tuple(row) for row in st.F.tolist()]
        assert len(rows) == 3 and (1.0, 0.0) in rows and (0.6, 0.6) in rows
        # One member of the crowded cell (0, 1) leaves, drawn at random.
        (left,) = {(0.0, 1.0), (0.1, 0.9)} - set(rows)
        leavers.add(left)
    assert leavers == {(0.0, 1.0), (0.1, 0.9)}


def test_a_full_archive_rejects_a_mutant_in_its_most_crowded_cell() -> None:
    st = _state([[0.0, 1.0], [0.1, 0.9], [1.0, 0.0]], [1.0, 0.0], capacity=3)
    assert _step(st, [0.05, 0.95]) == "rejected"
    assert st.F.tolist() == [[0.0, 1.0], [0.1, 0.9], [1.0, 0.0]]
    assert st.current_X.tolist() == [[-1.0]]


def test_a_feasible_mutant_dominates_an_infeasible_current_solution() -> None:
    st = _state([[0.0, 0.0]], [0.0, 0.0], G=np.array([[1.0]]), current_G=np.array([[1.0]]))
    assert _step(st, [3.0, 3.0], [-1.0]) == "accepted"
    assert st.F.tolist() == [[3.0, 3.0]]
    assert st.G is not None and st.G.tolist() == [[-1.0]]
    assert st.current_V == 0.0


# ---------------------------------------------------------------------------
# Runs
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("budget", [1, 2, 37, 600])
def test_a_run_spends_its_exact_budget_and_keeps_a_non_dominated_archive(budget: int) -> None:
    result = _run(ZDT1Problem(n_var=10), budget, seed=4)
    F = result["F"]
    assert result["evaluations"] == budget
    assert 1 <= F.shape[0] <= 20
    assert np.unique(F, axis=0).shape[0] == F.shape[0]
    _assert_mutually_non_dominated(F)
    np.testing.assert_array_equal(result["population"]["F"], F)
    assert result["current"]["X"].shape == (1, 10)


def test_the_archive_fills_and_converges_on_zdt1() -> None:
    result = _run(ZDT1Problem(n_var=30), 10_000, seed=2, pop_size=50)
    F = result["F"]
    assert F.shape[0] == 50
    assert float(np.max(F[:, 1] - (1.0 - np.sqrt(F[:, 0])))) < 0.1
    assert F[:, 0].max() - F[:, 0].min() > 0.8


def test_n_gen_counts_generations_of_pop_size_evaluations_and_an_hv_target_ends_the_run() -> None:
    problem = ZDT1Problem(n_var=10)
    config = PAESConfig.default(pop_size=20, n_var=10).to_dict()
    assert PAES(config, kernel=NumPyKernel()).run(problem, ("n_gen", 3), seed=1)["evaluations"] == 60
    reachable = {"target_value": 0.1, "reference_point": [11.0, 11.0], "max_evaluations": 2000}
    early = PAES(config, kernel=NumPyKernel()).run(problem, ("hv", reachable), seed=1)
    # The target is measured at the end of the first generation: the initial solution and 20 mutants.
    assert early["hv_reached"] and early["evaluations"] == 21


def test_the_same_seed_repeats_a_run_and_ask_tell_matches_run() -> None:
    problem = ZDT1Problem(n_var=10)
    config = PAESConfig.default(pop_size=15, n_var=10).to_dict()
    first = PAES(config, kernel=NumPyKernel()).run(problem, ("max_evaluations", 400), seed=7)
    second = PAES(config, kernel=NumPyKernel()).run(problem, ("max_evaluations", 400), seed=7)
    np.testing.assert_array_equal(first["F"], second["F"])

    algorithm = PAES(config, kernel=NumPyKernel())
    algorithm.initialize(problem, ("max_evaluations", 400), seed=7)
    while not algorithm.should_terminate():
        X = algorithm.ask()
        out = {"F": np.empty((1, 2))}
        problem.evaluate(X, out)
        algorithm.tell(out["F"])
    told = algorithm.result()
    np.testing.assert_array_equal(told["X"], first["X"])
    np.testing.assert_array_equal(told["F"], first["F"])
    assert told["evaluations"] == 400


def test_engines_give_the_same_run() -> None:
    """The engine changes the speed of the mutation, not the run."""
    problem = ZDT1Problem(n_var=12)
    config = PAESConfig.default(pop_size=20, n_var=12).to_dict()
    results = {}
    for engine in ("numpy", "numba", "moocore"):
        pytest.importorskip(engine)
        results[engine] = PAES(config, kernel=resolve_kernel(engine)).run(problem, ("max_evaluations", 1500), seed=5)
    for result in results.values():
        np.testing.assert_array_equal(result["X"], results["numpy"]["X"])
        np.testing.assert_array_equal(result["F"], results["numpy"]["F"])


def _numba_paes_kernels() -> Any:
    pytest.importorskip("numba")
    kernels = resolve_kernel("numba").paes_kernels()
    if kernels is None:
        pytest.skip("Numba's compiled pow does not reproduce NumPy's on this platform.")
    return kernels


def test_only_the_numba_backend_compiles_the_paes_step() -> None:
    assert NumPyKernel().paes_kernels() is None
    for engine in ("moocore", "numba"):
        try:
            kernel = resolve_kernel(engine)
        except BackendNotAvailableError:
            continue
        # Numba compiles the step exactly when its polynomial mutation reproduces NumPy's.
        expected = engine == "numba" and kernel.variation_kernels() is not None
        assert (kernel.paes_kernels() is not None) == expected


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
    """Relations, archive comparisons, crowded members and crowding, on ties, boundaries and constant objectives."""
    kernels = _numba_paes_kernels()
    rng = np.random.default_rng(seed)
    n_obj = (2, 3, 5)[seed % 3]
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
        cur_f = np.ascontiguousarray(_candidate(rng, F, (trial + 1) % 4))
        if seed % 11 == 0 and trial == 5:
            f[0] = np.nan
        v, cur_v = (float(value) for value in rng.choice([0.0, 0.0, 0.5, np.inf], 2))
        relation, rejected, beaten = REFERENCE_KERNELS.assess(F, V, cur_f, cur_v, f, v)
        got = kernels.assess(F, V, cur_f, cur_v, f, v)
        assert (relation, rejected) == (int(got[0]), bool(got[1]))
        np.testing.assert_array_equal(beaten, got[2])
        np.testing.assert_array_equal(REFERENCE_KERNELS.crowded_members(F, f, bisections), kernels.crowded_members(F, f, bisections))
        assert REFERENCE_KERNELS.less_crowded(F, f, cur_f, bisections) == kernels.less_crowded(F, f, cur_f, bisections)


@pytest.mark.parametrize("eta", [20.0, 1.0])
def test_the_fast_mutation_is_the_pipelines_with_or_without_compiled_kernels(eta: float) -> None:
    """The default mutation without the pipeline: the same draws, arithmetic and clipping; ``eta = 1`` squares in np.power."""
    xl = np.array([0.0, -1.0, 2.0, 0.0, -5.0])
    xu = np.array([1.0, 1.0, 2.0, 10.0, 5.0])  # the third variable has an empty range
    pipeline = VariationPipeline(
        encoding="real",
        cross_method=None,
        cross_params={},
        mut_method="polynomial",
        mut_params={"prob": 0.4, "eta": eta},
        xl=xl,
        xu=xu,
        workspace=None,
    )
    current = np.array([[0.0, 0.3, 2.0, 10.0, -1.2]])  # values on the bounds too
    for kernels in (None, "numba"):
        compiled = None if kernels is None else _numba_paes_kernels()
        fast = build_paes_mutation(pipeline, compiled)
        assert isinstance(fast, PolynomialClipMutation)
        rng_reference, rng_fast = np.random.default_rng(3), np.random.default_rng(3)
        for _ in range(300):
            np.testing.assert_array_equal(pipeline.mutate(current.copy(), rng_reference), fast(current, rng_fast))


def test_cell_keys_count_members_as_rows_do() -> None:
    cells = np.random.default_rng(2).integers(0, 32, (300, 3))
    np.testing.assert_array_equal(member_crowding(cells, 5), member_crowding(cells))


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


def test_a_generation_is_pop_size_mutants_and_the_last_shorter_one_is_reported_once() -> None:
    recorder = _Recorder()
    config = PAESConfig.default(pop_size=10, n_var=5).to_dict()
    PAES(config, kernel=NumPyKernel()).run(ZDT1Problem(n_var=5), ("max_evaluations", 36), seed=1, live_viz=recorder)
    assert recorder.generations == [0, 1, 2, 3, 4]
    assert recorder.evals == [1, 11, 21, 31, 36]


def test_the_external_archive_receives_every_evaluated_mutant() -> None:
    problem = ZDT1Problem(n_var=10)
    config = PAESConfig.builder().pop_size(5).mutation("pm", prob="1/n", eta=20.0).external_archive(capacity=None).build()
    result = PAES(config.to_dict(), kernel=NumPyKernel()).run(problem, ("max_evaluations", 800), seed=3)
    archive_F = result["archive"]["F"]
    _assert_mutually_non_dominated(archive_F)
    # Each solution PAES archived was evaluated, so the unbounded archive holds it or a solution that dominates it.
    for f in result["population"]["F"]:
        assert np.any(np.all(archive_F <= f, axis=1))


def test_an_hv_target_is_measured_on_the_result_the_run_reports() -> None:
    """With ``result_mode="population"`` the result is PAES's archive, not the external one, and so is the target's front.

    One solution on ZDT1 has a hypervolume of at most 0.52 for the reference point (1.1, 1.1), while the external
    archive passes 0.7 within the budget: the target 0.7 must not stop the run.
    """
    config = (
        PAESConfig.builder()
        .pop_size(1)
        .mutation("pm", prob="1/n", eta=20.0)
        .external_archive(capacity=None)
        .result_mode("population")
        .build()
    )
    target = {"target_value": 0.7, "reference_point": [1.1, 1.1], "max_evaluations": 3000}
    result = PAES(config.to_dict(), kernel=NumPyKernel()).run(ZDT1Problem(n_var=5), ("hv", target), seed=1)
    assert not result["hv_reached"]
    assert result["evaluations"] == 3000
    assert NumPyKernel().hypervolume(result["archive"]["F"], np.array([1.1, 1.1])) > 0.7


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
def test_paes_runs_every_encoding_with_its_mutation(problem: Any, check: Any) -> None:
    result = vamos.optimize(problem, algorithm="paes", pop_size=10, max_evaluations=300, seed=1, engine="numpy")
    assert 1 <= result.F.shape[0] <= 10
    assert check(np.asarray(result.X))


def test_paes_keeps_the_feasible_solutions_of_a_constrained_problem() -> None:
    result = vamos.optimize(ClassicConstrainedProblem("binh2"), algorithm="paes", pop_size=20, max_evaluations=2000, seed=1, engine="numpy")
    G = result.data["G"]
    assert G is not None and np.all(np.asarray(G) <= 0.0)


# ---------------------------------------------------------------------------
# Configuration, registry and the mutation-only variation
# ---------------------------------------------------------------------------


def test_the_default_configuration_is_the_papers_and_jmetals() -> None:
    config = PAESConfig.default(n_var=30)
    assert config.pop_size == 100 and config.bisections == 5
    assert config.mutation == ("pm", {"prob": 1.0 / 30, "eta": 20.0})
    assert PAESConfig.default(n_var=8, encoding="permutation").mutation == ("swap", {"prob": 1.0})
    assert PAESConfig.from_dict(config.to_dict()) == config


@pytest.mark.parametrize(("field", "value"), [("pop_size", 0), ("bisections", 0), ("bisections", 31), ("bisections", 2.5)])
def test_invalid_settings_are_rejected(field: str, value: object) -> None:
    config = PAESConfig.default(n_var=4).to_dict()
    with pytest.raises(ConfigurationError, match=field):
        PAESConfig.from_dict({**config, field: value})


def test_paes_is_a_registered_built_in_that_starts_from_one_solution() -> None:
    assert "paes" in get_builtin_algorithm_names()
    assert isinstance(resolve_algorithm("paes")(PAESConfig.default(n_var=4).to_dict(), NumPyKernel()), PAES)
    assert initial_evaluations("paes", 100) == 1
    assert minimum_violation("paes", pop_size=1, n_obj=1) is None
    result = vamos.optimize(ZDT1Problem(n_var=8), algorithm="paes", pop_size=12, max_evaluations=500, seed=1, engine="numpy")
    assert 1 <= result.F.shape[0] <= 12
    assert result.data["current"]["F"].shape == (1, 2)


def test_a_variation_pipeline_without_crossover_only_mutates() -> None:
    pipeline = VariationPipeline(
        encoding="real",
        cross_method=None,
        cross_params={},
        mut_method="polynomial",
        mut_params={"prob": 1.0, "eta": 20.0},
        xl=np.zeros(3),
        xu=np.ones(3),
        workspace=None,
    )
    rng = np.random.default_rng(0)
    child = pipeline.mutate(np.full((1, 3), 0.5), rng)
    assert child.shape == (1, 3) and np.all((child >= 0.0) & (child <= 1.0))
    with pytest.raises(RuntimeError, match="only mutates"):
        pipeline.recombine(np.full((2, 3), 0.5), rng)
