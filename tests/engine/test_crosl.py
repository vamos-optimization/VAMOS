"""CRO-SL: its substrates, its local search, its restarts, its agreement with CRO and its runs."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pytest

import vamos
from vamos.algorithms import CROConfig, CROSLConfig
from vamos.engine.algorithm._block_config import configure_algorithm
from vamos.engine.algorithm.cro import CRO
from vamos.engine.algorithm.cro.reef import Corals, Reef
from vamos.engine.algorithm.crosl import CROSL
from vamos.engine.algorithm.crosl.substrates import Layer, build_layer, cut_points, differential, harmony
from vamos.engine.operators.impl.registry import get_operator_registry
from vamos.exceptions import ConfigurationError
from vamos.foundation.eval import EvaluationResult
from vamos.foundation.eval.backends import SerialEvalBackend
from vamos.foundation.kernel.numpy_backend import NumPyKernel
from vamos.foundation.kernel.registry import resolve_kernel

ONLY_SUBSTRATES = {"local_search_interval": None, "restart_steps": None}
# A substrate whose larvae are copies of the corals that make them.
COPY = ("gaussian", {"start": 0.0, "end": 0.0})


def _problem(objective: Any = None, **kwargs: Any) -> Any:
    return vamos.make_problem(
        objective or (lambda X: np.sum((X - 0.3) ** 2, axis=1)),
        **{"n_var": 4, "n_obj": 1, "xl": -1.0, "xu": 1.0, "vectorized": True, "encoding": "real", "name": "sphere", **kwargs},
    )


def _constrained() -> Any:
    return _problem(constraints=lambda X: 0.6 - X[:, :1], n_constraints=1)


def _config(**settings: Any) -> dict[str, Any]:
    return CROSLConfig(**{**CROSLConfig.default(pop_size=30, n_var=4).to_dict(), **settings}).to_dict()


def _run(problem: Any, budget: int = 2000, seed: int = 1, engine: str = "numpy", **settings: Any) -> dict[str, Any]:
    if engine == "numba":
        pytest.importorskip("numba")
    return CROSL(_config(**settings), resolve_kernel(engine)).run(problem, ("max_evaluations", budget), seed=seed)


def _start(problem: Any, budget: int = 5000, seed: int = 1, **settings: Any) -> Any:
    algorithm: Any = CROSL(_config(**settings), NumPyKernel())
    algorithm.initialize(problem, ("max_evaluations", budget), seed=seed)
    return algorithm


def _same(a: dict[str, Any], b: dict[str, Any]) -> bool:
    return all(np.array_equal(a["population"][key], b["population"][key]) for key in ("X", "F")) and a["evaluations"] == b["evaluations"]


# The substrates.

CORALS = np.arange(40.0).reshape(10, 4)
EVERY = np.arange(10)
LOW, HIGH = np.zeros(4), np.full(4, 100.0)


def test_harmony_takes_each_variable_from_a_random_coral() -> None:
    larvae = harmony(CORALS, np.zeros(4000, dtype=int), LOW, HIGH, np.random.default_rng(1), memory_rate=1.0, adjust_rate=0.0, width=0.5)
    for j in range(4):
        values, counts = np.unique(larvae[:, j], return_counts=True)
        np.testing.assert_array_equal(values, CORALS[:, j])
        assert counts.min() > 300
    assert len({tuple(row) for row in larvae}) > 3000


def test_harmony_adjusts_some_values_and_draws_others() -> None:
    zeros = np.zeros((10, 4))
    larvae = harmony(zeros, np.zeros(10000, dtype=int), LOW, HIGH, np.random.default_rng(1), memory_rate=0.8, adjust_rate=0.25, width=0.01)
    # A value of the memory stays or moves up to 1% of the range; the others go anywhere in it.
    kept, near = larvae == 0.0, (larvae != 0.0) & (np.abs(larvae) <= 1.0)
    assert abs(kept.mean() - 0.6) < 0.01 and abs(near.mean() - (0.2 + 0.2 * 0.01)) < 0.01
    others = larvae[~kept & ~near]
    assert others.min() > 1.0 and abs(others.mean() - 50.5) < 1.0
    assert larvae.min() < -0.95


def test_differential_adds_a_difference_to_a_coral_that_is_not_the_parent() -> None:
    codes = 2.0 ** np.arange(8).reshape(-1, 1)
    spawners = np.repeat([2, 5], 3000)
    larvae = differential(codes, spawners, np.random.default_rng(1), f=0.25)[:, 0]
    expected = {(b, p, m): codes[b, 0] + 0.25 * (codes[p, 0] - codes[m, 0]) for b in range(8) for p in range(8) for m in range(8)}
    for parent in (2, 5):
        allowed = {v for (b, p, m), v in expected.items() if len({b, p, m, parent}) == 4}
        assert set(larvae[spawners == parent]) == allowed
    # Three corals are too few to leave the parent out.
    assert differential(codes[:3], np.array([0, 1, 2]), np.random.default_rng(1), f=0.5).shape == (3, 1)


@pytest.mark.parametrize(("points", "n_var", "changes"), [(2, 12, 2), (4, 12, 4), (4, 3, 2), (2, 2, 1), (3, 1, 0)])
def test_the_cuts_take_the_variables_of_each_parent_in_turn(points: int, n_var: int, changes: int) -> None:
    parents = np.repeat([[0.0], [1.0]], n_var, axis=1)
    larvae = cut_points(parents, np.tile([0, 1], 5000), np.random.default_rng(1), points=points)
    assert larvae.shape == (5000, n_var)
    # A larva starts with its first parent and changes to the other one at each cut, always inside.
    assert (larvae[:, 0] == 0.0).all() and (np.abs(np.diff(larvae, axis=1)).sum(axis=1) == changes).all()
    if n_var == 12:
        cuts = np.abs(np.diff(larvae, axis=1)).mean(axis=0)
        np.testing.assert_allclose(cuts, points / 11, atol=0.03)


def test_the_deviation_of_the_gaussian_substrate_changes_along_the_run() -> None:
    problem = _problem(n_var=2, xl=-1000.0, xu=1000.0)
    layer = build_layer(*_substrates(("gaussian", {"start": 0.02, "end": 0.01})), _config(), problem, None)
    corals = np.zeros((10, 2))
    for progress, deviation in ((0.0, 40.0), (0.5, 30.0), (1.0, 20.0)):
        larvae = layer.larvae(corals, np.zeros(20000, dtype=int), progress, np.random.default_rng(1))
        assert abs(larvae.std() - deviation) < 0.5 and abs(larvae.mean()) < 0.6


def test_a_substrate_knows_the_share_of_the_budget_already_spent() -> None:
    seen: list[float] = []
    problem = _problem()
    algorithm = _start(problem, 500, **ONLY_SUBSTRATES)
    algorithm.state.layers = (Layer(1, lambda corals, spawners, progress, _: seen.append(progress) or corals[spawners]),)
    spent = []
    while not algorithm.should_terminate():
        spent.append(algorithm.state.n_eval / 500)
        algorithm.tell(SerialEvalBackend().evaluate(algorithm.ask(), problem))
    assert seen == spent and spent[0] == 21 / 500 and len(spent) > 10


@pytest.mark.parametrize(("prob", "share"), [(1.0, 1.0), (0.3, 0.3), ("1/n", 0.25)])
def test_the_gaussian_substrate_changes_each_variable_with_its_probability(prob: Any, share: float) -> None:
    layer = build_layer(*_substrates(("gaussian", {"prob": prob})), _config(), _problem(), None)
    larvae = layer.larvae(np.zeros((10, 4)), np.zeros(5000, dtype=int), 0.0, np.random.default_rng(1))
    assert abs((larvae != 0.0).mean() - share) < 0.02


def _substrates(*values: Any) -> Any:
    return CROSLConfig(**{**CROSLConfig.default().to_dict(), "substrates": values}).substrates


def test_every_larva_is_inside_the_bounds() -> None:
    seen = []
    problem = _problem(lambda X: seen.append(X.copy()) or -np.sum(X, axis=1))
    _run(problem, 3000)
    X = np.concatenate(seen)
    assert X.min() >= -1.0 and X.max() <= 1.0 and (X == 1.0).any()


# The reef and its substrates.


def test_a_coral_makes_its_larva_in_the_way_of_its_square() -> None:
    algorithm = _start(_problem(), substrates=("differential", "two_point", COPY), spawning_fraction=0.8, mutation=("pm", {"prob": 0.0}))
    st = algorithm.state
    larvae, home = algorithm.ask(), np.flatnonzero(st.reef.occupied) % 3
    corals = {tuple(x): layer for x, layer in zip(st.X, home, strict=True)}
    parents = [corals.get(tuple(x)) for x in larvae]
    kinds = {layer: [parent for parent, origin in zip(parents, st.origins, strict=True) if origin == layer] for layer in (-1, 0, 1, 2)}
    # The copies come from the corals of the substrate that copies; the others are no copies of any coral.
    assert set(kinds[2]) == {2} and set(kinds[0]) == set(kinds[1]) == {None} and None not in kinds[-1]
    # Of 21 corals, 17 spawn. A couple takes two of them, and a coral without a partner gives a larva on its own.
    assert st.X.shape[0] == 21 == len(kinds[0]) + 2 * len(kinds[1]) + len(kinds[2]) + len(kinds[-1])
    assert len(kinds[-1]) in (4, 5)


@pytest.mark.parametrize("engine", ["numpy", "numba"])
def test_a_crossover_of_a_program_is_a_substrate_with_its_own_options(monkeypatch: pytest.MonkeyPatch, engine: str) -> None:
    pytest.importorskip("numba")
    seen: list[dict[str, Any]] = []

    class Halfway:
        def __init__(self, **options: Any) -> None:
            seen.append(options)

        def __call__(self, parents: np.ndarray, rng: np.random.Generator) -> np.ndarray:
            return np.repeat(parents.mean(axis=1, keepdims=True), 2, axis=1)

    monkeypatch.setitem(get_operator_registry()._items, "sbx", Halfway)
    config = CROSLConfig(pop_size=20, substrates=("harmony", ("sbx", {"weight": 0.5})), mutation=("pm", {"prob": 0.1}))
    vamos.optimize("sphere", algorithm="crosl", algorithm_config=config, max_evaluations=200, seed=1, engine=engine)
    assert seen and all(options["weight"] == 0.5 for options in seen)


@pytest.mark.parametrize("engine", ["numpy", "numba"])
@pytest.mark.parametrize("crossover", [("laplace", {"prob": 1.0}), ("sbx", {"prob": 0.9, "eta": 10.0}), ("pcx", {"prob": 1.0})])
def test_with_one_crossover_as_its_only_substrate_it_is_cro(crossover: Any, engine: str) -> None:
    shared = {"mutation": ("pm", {"prob": 0.25, "eta": 20.0}), "spawning_fraction": 0.9, "repair": ("random", {})}
    problem = _constrained()
    result = _run(problem, engine=engine, substrates=[crossover], **ONLY_SUBSTRATES, **shared)
    cro = CRO(CROConfig(pop_size=30, crossover=crossover, **shared).to_dict(), resolve_kernel(engine))
    assert _same(result, cro.run(problem, ("max_evaluations", 2000), seed=1))


# The local search.


def _batches(problem: Any, algorithm: Any, steps: int) -> list[list[int]]:
    """The sizes of the batches of each step."""
    sizes: list[list[int]] = [[]]
    while len(sizes) <= steps:
        X = algorithm.ask()
        generation = algorithm.state.generation
        algorithm.tell(SerialEvalBackend().evaluate(X, problem))
        sizes[-1].append(X.shape[0])
        if algorithm.state.generation > generation:
            sizes.append([])
    return sizes[:-1]


def test_the_local_search_of_every_substrate_advances_in_the_same_batches() -> None:
    problem = _problem()
    algorithm = _start(problem, substrates=("differential", "two_point"), restart_steps=None, local_search_interval=3)
    sizes = _batches(problem, algorithm, 6)
    assert [len(step) for step in sizes] == [1, 1, 9, 1, 1, 9]
    # Two evaluations for each of the four variables.
    assert sizes[2][1:] == [2] * 8
    algorithm = _start(problem, substrates=("differential",), restart_steps=None, local_search_interval=1, local_search_evaluations=3)
    assert [step[1:] for step in _batches(problem, algorithm, 3)] == [[1] * 3] * 3


@pytest.mark.parametrize("levels", [(1.0, 0.5, 2.0, 3.0), (0.5, 1.0, 3.0, 2.0)])
def test_the_search_starts_from_the_best_larva_of_each_substrate(levels: tuple[float, ...]) -> None:
    algorithm = _start(
        _problem(lambda X: 10.0 + X[:, 0]), substrates=("differential", COPY), local_search_interval=2, local_search_evaluations=1
    )
    st = algorithm.state
    best: dict[int, Any] = {}
    for step, level in enumerate(levels):
        larvae, origins = algorithm.ask(), st.origins.copy()
        objective = level + np.random.default_rng(step).uniform(0.0, 0.1, larvae.shape[0])
        for layer in (0, 1):
            row = np.flatnonzero(origins == layer)[np.argmin(objective[origins == layer])]
            best[layer] = min(best.get(layer, (np.inf, ())), (float(objective[row]), tuple(larvae[row])))
        algorithm.tell(EvaluationResult(objective[:, None], None))
        if step % 2:
            assert {layer: tuple(larva.X[0]) for layer, larva in st.searched.items()} == {layer: x for layer, (_, x) in best.items()}
            # The searches end, and the next ones start from other larvae.
            algorithm.tell(EvaluationResult(np.full((algorithm.ask().shape[0], 1), 1e9), None))
            best.clear()


def test_a_larva_that_is_not_better_than_the_worst_coral_gets_no_search() -> None:
    algorithm = _start(_problem(), substrates=("differential",), local_search_interval=1)
    larvae = algorithm.ask()
    algorithm.tell(EvaluationResult(np.full((larvae.shape[0], 1), 100.0), None))
    assert not algorithm.state.searched and algorithm.state.generation == 1


def _reef(objectives: Any, squares: int) -> Reef:
    F = np.array(objectives, dtype=float)[:, None]
    return Reef(squares, Corals(F.copy(), F, None, np.zeros(len(F))), np.random.default_rng(0), None)


def _row(x: float, objective: float) -> Corals:
    return Corals(np.array([[x]]), np.array([[objective]]), None, np.zeros(1))


def test_the_solution_of_a_search_takes_the_square_of_its_larva_or_of_the_worst_coral() -> None:
    reef = _reef([3.0, 1.0, 2.0], 5)
    square = np.flatnonzero(reef.occupied)[reef.corals().X[:, 0] == 2.0]
    reef.replace(np.array([2.0]), _row(1.5, 1.5))
    assert sorted(reef.corals().F[:, 0]) == [1.0, 1.5, 3.0]
    assert np.flatnonzero(reef.occupied)[reef.corals().X[:, 0] == 1.5] == square
    reef.replace(np.array([9.0]), _row(2.5, 2.5))
    assert sorted(reef.corals().F[:, 0]) == [1.0, 1.5, 2.5]
    reef.replace(np.array([9.0]), _row(2.5, 2.5))
    reef.replace(np.array([9.0]), _row(7.0, 7.0))
    assert sorted(reef.corals().F[:, 0]) == [1.0, 1.5, 2.5]


# The restart.


def _after_steps(objective: Any, steps: int, **settings: Any) -> Any:
    problem = _problem(objective)
    algorithm = _start(problem, local_search_interval=None, **settings)
    _batches(problem, algorithm, steps)
    return algorithm


def test_a_reef_that_does_not_improve_and_is_alike_starts_again_with_its_best_coral() -> None:
    problem = _problem(lambda X: 100.0 + X[:, 0] * 1e-4)
    algorithm = _start(problem, local_search_interval=None, restart_steps=3)
    for search in algorithm.state.searches:
        search.step = 1e-9
    sizes = _batches(problem, algorithm, 3)
    # The third step ends with 20 random corals, which join the best one.
    assert [len(step) for step in sizes] == [1, 1, 2] and sizes[2][1] == 20
    st = algorithm.state
    assert st.X.shape[0] == 21 and not st.restarting
    # The local searches start with their first step too.
    assert {search.step for search in st.searches} == {0.1}
    assert [len(step) for step in _batches(problem, algorithm, 3)] == [1, 1, 2]


@pytest.mark.parametrize(
    ("objective", "settings", "restarts"),
    [
        (lambda X: 100.0 + 0.001 * X[:, 0], {}, True),
        (lambda X: 100.0 + 0.001 * X[:, 0], {"restart_steps": None}, False),
        # The corals differ in up to 10% of the largest objective.
        (lambda X: 100.0 + 5.0 * X[:, 0], {"restart_improvement": 1e9}, False),
        (lambda X: 100.0 + 5.0 * X[:, 0], {"restart_improvement": 1e9, "restart_diversity": 0.5}, True),
        # With negative objectives too, the difference is measured against a size.
        (lambda X: -100.0 + 5.0 * X[:, 0], {"restart_improvement": 1e9}, False),
        (lambda X: -100.0 + 0.001 * X[:, 0], {}, True),
        (lambda X: np.zeros(len(X)), {}, True),
        # The best coral has improved more than the limit.
        (lambda X: 1e6 + np.sum(X**2, axis=1), {}, False),
        # One coral has nothing to start again with.
        (lambda X: np.zeros(len(X)), {"occupancy": 0.01}, False),
    ],
)
def test_the_restart_needs_no_improvement_and_no_diversity(objective: Any, settings: dict[str, Any], restarts: bool) -> None:
    algorithm = _start(problem := _problem(objective), local_search_interval=None, **{"restart_steps": 2, **settings})
    if settings.get("occupancy"):
        algorithm.state.bests.extend([(0.0, 0.0)] * 2)
        assert algorithm._must_restart(algorithm.state) is restarts
        return
    assert (len(_batches(problem, algorithm, 2)[1]) == 2) is restarts


@pytest.mark.parametrize(("steps", "kept"), [(None, 1), (3, 4)])
def test_the_history_of_the_best_solutions_is_as_long_as_the_restart_needs(steps: int | None, kept: int) -> None:
    algorithm = _after_steps(None, 40, restart_steps=steps, restart_improvement=0.0)
    assert len(algorithm.state.bests) == kept


def test_a_restart_never_loses_the_best_solution() -> None:
    problem = _problem(lambda X: 100.0 + 0.01 * np.sum(X**2, axis=1))
    algorithm = _start(problem, 3000, restart_steps=2)
    best, restarts = [], 0
    while not algorithm.should_terminate():
        restarting = algorithm.state.restarting
        algorithm.tell(SerialEvalBackend().evaluate(algorithm.ask(), problem))
        if restarting:
            restarts += 1
            assert {search.step for search in algorithm.state.searches} == {0.1}
        best.append(float(algorithm.result()["F"].min()))
    assert restarts > 5 and best == sorted(best, reverse=True)


def test_without_feasible_corals_the_restart_looks_at_the_violation() -> None:
    def start(violation: Any, **settings: Any) -> int:
        problem = _problem(lambda X: 1e3 * X[:, 0], constraints=lambda X: violation(X)[:, None], n_constraints=1)
        return len(_batches(problem, _start(problem, local_search_interval=None, restart_steps=2, **settings), 2)[1])

    assert start(lambda X: 10.0 + 1e-5 * X[:, 0]) == 2
    assert start(lambda X: 10.0 + 9.0 * X[:, 0], restart_improvement=1e9) == 1


def test_a_reef_with_feasible_and_infeasible_corals_does_not_restart() -> None:
    algorithm = _start(_constrained(), restart_steps=2)
    st = algorithm.state
    st.F[:], st.V[:] = 1.0, 0.0
    st.bests.extend([(0.0, 1.0)] * 3)
    assert algorithm._must_restart(st)
    st.V[3] = 1e-6
    assert not algorithm._must_restart(st)


# The runs.


@pytest.mark.parametrize("problem", [_problem(), _constrained()])
def test_both_engines_give_the_same_run(problem: Any) -> None:
    assert _same(_run(problem, 4000), _run(problem, 4000, engine="numba"))


def test_a_run_spends_its_exact_budget_and_returns_its_best_solution() -> None:
    for budget in range(21, 700, 7):
        seen: list[Any] = []
        problem = _problem(lambda X, seen=seen: seen.append(np.sum((X - 0.3) ** 2, axis=1)) or seen[-1])
        result = _run(problem, budget, local_search_interval=2)
        values = np.concatenate(seen)
        assert result["evaluations"] == values.shape[0] == budget
        assert result["F"].tolist() == [[values.min()]] == [[result["population"]["F"].min()]]


@pytest.mark.parametrize("spawning", [0.97, 0.2])
def test_the_result_in_the_middle_of_a_step_is_the_best_solution_so_far(spawning: float) -> None:
    """Also when it is a larva that waits: with few corals that spawn, the best one often comes from a mutation, which starts no search."""
    problem = _problem()
    algorithm = _start(problem, 1500, local_search_interval=1, spawning_fraction=spawning)
    best = float(algorithm.state.F.min())
    while not algorithm.should_terminate():
        evaluated = SerialEvalBackend().evaluate(algorithm.ask(), problem)
        algorithm.tell(evaluated)
        best = min(best, float(evaluated.F.min()))
        assert algorithm.result()["F"].tolist() == [[best]]


def test_ask_and_tell_repeat_the_run() -> None:
    problem = _constrained()
    algorithm = _start(problem, 2000)
    while not algorithm.should_terminate():
        algorithm.tell(SerialEvalBackend().evaluate(algorithm.ask(), problem))
    assert _same(algorithm.result(), _run(problem, 2000))


def test_constraints_put_feasibility_first() -> None:
    result = _run(_constrained(), 4000)
    np.testing.assert_allclose(result["X"], [[0.6, 0.3, 0.3, 0.3]], atol=5e-3)
    assert result["G"].max() <= 0.0
    ignored = _run(_constrained(), 4000, constraint_mode="none")
    np.testing.assert_allclose(ignored["X"], [[0.3, 0.3, 0.3, 0.3]], atol=5e-3)


# The configuration.


def test_the_defaults_are_those_of_the_paper_but_for_the_reef() -> None:
    config = CROSLConfig.default(n_var=10)
    assert (config.pop_size, config.spawning_fraction, config.attempts, config.depredation_probability) == (100, 0.97, 3, 0.1)
    assert (config.local_search_interval, config.local_search_evaluations, config.local_search_step) == (5, None, 0.1)
    assert (config.restart_steps, config.restart_improvement, config.restart_diversity) == (5, 1e-3, 0.02)
    assert [name for name, _ in config.substrates] == ["harmony", "differential", "two_point", "gaussian", "multi_point", "gaussian"]
    assert config.substrates[1] == ("differential", {"f": 0.6}) and config.mutation == ("pm", {"prob": 0.1, "eta": 20.0})
    assert [(params["start"], params["end"]) for name, params in config.substrates if name == "gaussian"] == [(0.2, 0.02), (0.02, 0.2)]


def test_the_builder_sets_every_field_and_the_configuration_survives_json() -> None:
    config = (
        CROSLConfig.builder()
        .pop_size(50)
        .substrate("differential", f=0.5)
        .substrate("laplace", prob=1.0)
        .mutation("pm", prob="1/n", eta=15.0)
        .local_search(interval=3, evaluations=40, step=0.2)
        .restart(steps=8, improvement=0.1, diversity=0.05)
        .spawning_fraction(0.8)
        .build()
    )
    assert config.substrates == (("differential", {"f": 0.5}), ("laplace", {"prob": 1.0}))
    assert (config.local_search_interval, config.local_search_evaluations, config.local_search_step) == (3, 40, 0.2)
    assert (config.restart_steps, config.restart_improvement, config.restart_diversity) == (8, 0.1, 0.05)
    assert CROSLConfig.from_dict(json.loads(config.to_json())) == config
    off = CROSLConfig.builder().pop_size(50).substrates(["two_point"]).mutation("pm").local_search(None).restart(None).build()
    assert off.local_search_interval is None and off.restart_steps is None and off.substrates == (("two_point", {}),)


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        ({"substrates": ()}, "at least one substrate"),
        ({"substrates": ("two_point",) * 31}, "a square for each one"),
        ({"substrates": "harmony"}, "sequence of"),
        ({"substrates": (3,)}, "pair; got 3"),
        ({"substrates": ({"f": 0.5},)}, "pair; got {'f': 0.5}"),
        ({"substrates": ("harmoni",)}, "Did you mean 'harmony'"),
        ({"substrates": (("harmony", {"rate": 1.0}),)}, "it takes memory_rate, adjust_rate, width"),
        ({"substrates": (("harmony", {"memory_rate": 1.5}),)}, "memory_rate .* must be in"),
        ({"substrates": (("differential", {"f": 0.0}),)}, "The f of"),
        ({"substrates": (("multi_point", {"points": 0}),)}, "points .* must be a positive integer"),
        ({"substrates": (("gaussian", {"prob": "2/x"}),)}, "prob"),
        ({"substrates": (("two_point", {"points": 2}),)}, "Unsupported substrate 'two_point' options: points; it takes none"),
        ({"substrates": (("laplace", {"prb": 1.0}),)}, "Unsupported laplace crossover options: prb; it takes prob"),
        ({"substrates": (("sbx", {"etaa": 3.0}),)}, "Unsupported sbx crossover options: etaa; it takes prob, eta"),
        ({"substrates": (("sbx", {"prob": 2.0}),)}, "substrate 'sbx' parameter prob"),
        ({"substrates": (("sbx", {"eta": -1.0}),)}, "substrate 'sbx' parameter eta"),
        ({"local_search_interval": -1}, "local_search_interval"),
        ({"local_search_evaluations": 0}, "local_search_evaluations"),
        ({"local_search_evaluations": 2.5}, "local_search_evaluations"),
        ({"local_search_step": 0.0}, "local_search_step"),
        ({"local_search_step": float("inf")}, "local_search_step"),
        ({"restart_steps": -1}, "restart_steps"),
        ({"restart_improvement": -1.0}, "restart_improvement"),
        ({"restart_diversity": 1.5}, "restart_diversity"),
        ({"spawning_fraction": 1.5}, "CRO-SL's spawning_fraction"),
    ],
)
def test_wrong_settings_are_rejected(settings: dict[str, Any], message: str) -> None:
    with pytest.raises(ConfigurationError, match=message):
        _config(**settings)


def test_a_configuration_file_sets_the_substrates_and_leaves_out_the_search_and_the_restart() -> None:
    # In a file, null keeps the default, so 0 is what leaves them out.
    substrates_of_the_file = ["harmony", {"method": "differential", "f": 0.5}, ["sbx", {"prob": 0.9, "eta": 20.0}]]
    block = {"substrates": substrates_of_the_file, "local_search_interval": 0, "restart_steps": 0}
    config: Any = configure_algorithm("crosl", _problem(), pop_size=50, block=block)
    substrates = (
        ("harmony", {"memory_rate": 0.95, "adjust_rate": 0.1, "width": 0.01}),
        ("differential", {"f": 0.5}),
        ("sbx", {"prob": 0.9, "eta": 20.0}),
    )
    assert config.substrates == substrates
    assert (config.pop_size, config.local_search_interval, config.restart_steps) == (50, None, None)
    assert _config(local_search_interval=0)["local_search_interval"] is None and _config(restart_steps=0)["restart_steps"] is None


def test_it_takes_one_objective_of_real_variables() -> None:
    with pytest.raises(ConfigurationError, match="CRO-SL's local search needs real variables") as error:
        vamos.optimize("tsp_kroa100", algorithm="crosl", max_evaluations=300)
    assert error.value.suggestion == "Use cro, whose reef takes every encoding."
    with pytest.raises(ConfigurationError, match="one objective"):
        CROSL(_config(), NumPyKernel()).run(_problem(lambda X: X[:, :2], n_obj=2), ("max_evaluations", 100), seed=1)
