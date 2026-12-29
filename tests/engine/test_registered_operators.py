"""The crossovers and the mutations that a program registers, as docs/topics/plugin_guide.md says."""

from __future__ import annotations

import json
import sys
from collections.abc import Callable, Iterator
from dataclasses import fields, replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import vamos.algorithms as algorithms
from vamos import optimize
from vamos.algorithms import MOEADConfig, NSGAIIConfig
from vamos.engine.operators.impl.real import PolynomialMutation, SBXCrossover
from vamos.engine.operators.impl.registry import get_operator_registry
from vamos.exceptions import ConfigurationError
from vamos.experiment.artifacts.errors import UnsupportedReplayProviderError
from vamos.experiment.cli.main import main
from vamos.foundation.kernel.registry import KERNELS
from vamos.run_artifacts import load_result, reproduce, save_result, verify_run


@pytest.fixture(autouse=True)
def _registry_as_it_was() -> Iterator[None]:
    """A program registers for the whole process; the test leaves the registry as it was."""
    registry = get_operator_registry()
    items, encodings = dict(registry._items), dict(registry._encodings)
    yield
    registry._items, registry._encodings = items, encodings


class SwapHalves:
    """The simplest crossover: it takes no option, and each child has the first half of one parent and the rest of the other."""

    def __call__(self, parents: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        children = parents.copy()
        half = parents.shape[-1] // 2
        children[:, 0, half:], children[:, 1, half:] = parents[:, 1, half:], parents[:, 0, half:]
        return children


class Exchange:
    """A mutation for any encoding: it exchanges two variables of a solution, in place, with probability ``prob``."""

    seen: list[dict[str, Any]] = []

    def __init__(self, prob: float = 0.5, times: int = 1) -> None:
        self.prob, self.times = prob, times
        Exchange.seen.append({"prob": prob, "times": times})

    def __call__(self, solutions: np.ndarray, rng: np.random.Generator) -> None:
        for row in solutions:
            for _ in range(self.times):
                if rng.random() < self.prob:
                    first, second = rng.integers(0, row.size, size=2)
                    row[[first, second]] = row[[second, first]]


class SameParents:
    """A crossover that is valid for any encoding: the children are the parents, in the other order."""

    def __call__(self, parents: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        return parents[:, ::-1]


PROBLEMS = {"real": "zdt1", "binary": "bin_feat", "integer": "int_alloc", "permutation": "tsp6", "mixed": "mixed_design"}


def _with(config: type, **operators: object) -> Any:
    return replace(config.default(), **operators)


def _run(problem: str, algorithm: str, config: Any, *, engine: str = "numpy", evaluations: int = 300) -> Any:
    return optimize(problem, algorithm=algorithm, algorithm_config=config, max_evaluations=evaluations, engine=engine, seed=3)


def _message(call: Callable[[], object]) -> str:
    with pytest.raises((ConfigurationError, ValueError)) as caught:
        call()
    return str(caught.value)


def _algorithms_with(*names: str) -> list[tuple[str, type]]:
    found = []
    for name in dir(algorithms):
        config = getattr(algorithms, name)
        if name.endswith("Config") and hasattr(config, "default") and set(names) <= {field.name for field in fields(config)}:
            found.append((name.removesuffix("Config").lower(), config))
    return found


def test_an_operator_registered_as_the_guide_says_runs() -> None:
    get_operator_registry().register("swap_halves", SwapHalves)
    get_operator_registry().register("exchange", Exchange)
    built = NSGAIIConfig.builder().pop_size(20).crossover("swap_halves").mutation("exchange", times=2).selection("tournament").build()
    result = _run("zdt1", "nsgaii", built)
    assert np.isfinite(result.F).all()
    np.testing.assert_array_equal(_run("zdt1", "nsgaii", NSGAIIConfig.from_dict(built.to_dict())).F, result.F)


@pytest.mark.parametrize("engine", sorted(KERNELS))
def test_an_operator_of_vamos_with_another_name_gives_the_same_run(engine: str) -> None:
    """In every algorithm that reads a crossover and a mutation, whatever the way in which it builds its operators."""
    get_operator_registry().register("their_sbx", SBXCrossover)
    get_operator_registry().register("their_pm", PolynomialMutation)
    checked = []
    for name, config in _algorithms_with("crossover", "mutation"):
        if name in ("pps", "top"):  # Their crossover is differential evolution.
            continue
        problem = "dtlz2" if algorithms.objective_range(name).maximum != 1 else "sphere"
        sbx, pm = {"prob": 0.9, "eta": 20.0}, {"prob": "1/n", "eta": 20.0}
        ours = _run(problem, name, _with(config, crossover=("sbx", sbx), mutation=("polynomial", pm)), engine=engine)
        theirs = _run(problem, name, _with(config, crossover=("their_sbx", sbx), mutation=("their_pm", pm)), engine=engine)
        np.testing.assert_array_equal(theirs.F, ours.F, err_msg=name)
        np.testing.assert_array_equal(theirs.X, ours.X, err_msg=name)
        checked.append(name)
    assert {"nsgaii", "nsgaiii", "moead", "spea2", "smsemoa", "ibea", "agemoea", "rvea", "ccmo", "ctaea", "pesa2", "ga", "cro"} <= set(
        checked
    )


@pytest.mark.parametrize("engine", ["numpy", "numba"])
@pytest.mark.parametrize("encoding", ["binary", "integer", "permutation", "mixed"])
def test_an_operator_runs_in_every_encoding(encoding: str, engine: str) -> None:
    """The mutation of the program receives the options and the probability of the configuration, and its result is used."""
    get_operator_registry().register("same_parents", SameParents)
    get_operator_registry().register("exchange", Exchange)
    ran = []
    for name, config in _algorithms_with("crossover", "mutation"):
        if name in ("pps", "top") or algorithms.objective_range(name).maximum == 1 or not _supports(name, encoding):
            continue
        # An exchange of two variables is not valid for every mixed or integer problem, so there it does nothing.
        prob = 1.0 if encoding in ("binary", "permutation") else 0.0
        Exchange.seen.clear()
        built = replace(
            _for_two_objectives(config, name), crossover=("same_parents", {}), mutation=("exchange", {"prob": prob, "times": 3})
        )
        result = _run(PROBLEMS[encoding], name, built, engine=engine)
        assert Exchange.seen and all(call == {"prob": prob, "times": 3} for call in Exchange.seen), name
        if encoding == "permutation":
            assert (np.sort(result.X, axis=1) == np.arange(result.X.shape[1])).all(), name
        ran.append(name)
    assert {"nsgaii", "nsgaiii", "moead", "spea2", "smsemoa", "ibea"} <= set(ran)


def _supports(algorithm: str, encoding: str) -> bool:
    from vamos.engine.algorithm.catalog import encoding_violation
    from vamos.foundation.problem.registry import make_problem_selection

    problem = make_problem_selection(PROBLEMS[encoding]).instantiate()
    return encoding_violation(algorithm, encoding, getattr(problem, "mixed_spec", None)) is None


def _for_two_objectives(config: type, name: str) -> Any:
    try:
        return config.default(n_obj=2)  # type: ignore[attr-defined]
    except TypeError:
        return config.default()  # type: ignore[attr-defined]


def test_a_configuration_file_names_a_registered_operator(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The command line in the program that registered it: the run is that of the builder."""
    get_operator_registry().register("their_sbx", SBXCrossover)
    text = (
        "version: '1'\ndefaults:\n  problem: zdt1\n  algorithm: nsgaii\n  engine: numpy\n  population_size: 20\n  max_evaluations: 100\n  seed: 3\n"
        "  output_root: {root}\n  nsgaii:\n    crossover: {{method: {name}, prob: 0.8, eta: 5.0}}\n"
    )
    found = []
    for name in ("sbx", "their_sbx"):
        root = tmp_path / name
        path = tmp_path / f"{name}.yaml"
        path.write_text(text.format(root=root.as_posix(), name=name), encoding="utf-8")
        monkeypatch.setattr(sys, "argv", ["vamos", "--config", str(path)])
        main()
        found.append(load_result(next(root.rglob("result.npz")).parent).F)
    np.testing.assert_array_equal(found[1], found[0])


class Needs:
    """A crossover that takes the bounds, its probability by its other name and an option of its own."""

    seen: dict[str, Any] = {}

    def __init__(self, prob_crossover: float, strength: float = 1.0, *, lower: np.ndarray, upper: np.ndarray) -> None:
        Needs.seen = {"prob": prob_crossover, "strength": strength, "bounds": (lower.size, upper.size)}

    def __call__(self, parents: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        return parents.reshape(-1, parents.shape[-1])  # The children one after another, without the pairs.


@pytest.mark.parametrize(("algorithm", "config"), [("nsgaii", NSGAIIConfig), ("moead", MOEADConfig)])
def test_the_constructor_receives_what_it_asks_for(algorithm: str, config: Any) -> None:
    get_operator_registry().register("needs", Needs)
    default = _for_two_objectives(config, algorithm)
    _run("zdt1", algorithm, replace(default, crossover=("needs", {"strength": 3.0})))
    assert Needs.seen == {"prob": 0.9, "strength": 3.0, "bounds": (30, 30)}
    _run("zdt1", algorithm, replace(default, crossover=("needs", {"prob": 0.25})))
    assert Needs.seen == {"prob": 0.25, "strength": 1.0, "bounds": (30, 30)}
    message = _message(lambda: replace(default, crossover=("needs", {"strengh": 3.0})))
    assert message == "Unsupported needs crossover options: strengh; it takes prob, strength. Did you mean 'strength'?"


def test_the_encodings_of_an_operator_are_the_ones_it_is_for() -> None:
    get_operator_registry().register("exchange", Exchange, encodings=("binary", "perm"))
    config = _with(NSGAIIConfig, mutation=("exchange", {}))
    for problem in ("tsp6", "bin_feat"):
        crossover = ("ox", {}) if problem == "tsp6" else ("uniform", {})
        _run(problem, "nsgaii", replace(config, crossover=crossover))
    message = _message(lambda: _run("zdt1", "nsgaii", config))
    assert message.startswith("Unsupported mutation 'exchange' for real encoding: it is for binary and permutation encoding.")
    with pytest.raises(ValueError, match="Unknown encoding 'reel'"):
        get_operator_registry().register("other", Exchange, encodings="reel")
    with pytest.raises(ValueError, match="at least one encoding"):
        get_operator_registry().register("other", Exchange, encodings=())
    assert "other" not in get_operator_registry()


def test_the_name_of_a_registered_operator_can_have_any_case() -> None:
    get_operator_registry().register("My_Exchange", Exchange)
    runs = [_run("zdt1", "nsgaii", _with(NSGAIIConfig, mutation=(name, {}))).F for name in ("My_Exchange", "my_exchange", "MY_EXCHANGE")]
    np.testing.assert_array_equal(runs[1], runs[0])
    np.testing.assert_array_equal(runs[2], runs[0])
    with pytest.raises(ValueError, match="already exists"):
        get_operator_registry().register("SBX", SwapHalves)


def test_an_operator_can_replace_one_of_vamos_where_vamos_has_it() -> None:
    binary, real, integer = (_with(NSGAIIConfig, crossover=(name, {})) for name in ("one_point", "sbx", "sbx"))
    binary, integer = replace(binary, mutation=("bitflip", {})), replace(integer, mutation=("reset", {}))
    before = [_run(problem, "nsgaii", config).F for problem, config in (("bin_feat", binary), ("zdt1", real), ("int_alloc", integer))]
    get_operator_registry().register("one_point", SameParents, override=True)
    get_operator_registry().register("sbx", SwapHalves, override=True)
    after = [_run(problem, "nsgaii", config).F for problem, config in (("bin_feat", binary), ("zdt1", real), ("int_alloc", integer))]
    assert not np.array_equal(after[0], before[0]) and not np.array_equal(after[1], before[1])
    np.testing.assert_array_equal(after[2], before[2])  # That sbx is another operator.
    # And it is still a crossover.
    assert "it is a crossover" in _message(lambda: _with(NSGAIIConfig, mutation=("one_point", {})))


class Broken:
    """An operator with a wrong result: a child of each pair, or real numbers for other variables."""

    def __init__(self, what: str) -> None:
        self.what = what

    def __call__(self, solutions: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        return solutions[:, 0] if self.what == "shape" else solutions + 0.5


@pytest.mark.parametrize("algorithm", ["nsgaii", "spea2"])
def test_a_wrong_operator_says_what_is_wrong(algorithm: str) -> None:
    config = NSGAIIConfig if algorithm == "nsgaii" else algorithms.SPEA2Config
    register = get_operator_registry().register
    register("broken", Broken)
    message = _message(lambda: _run("zdt1", algorithm, _with(config, crossover=("broken", {"what": "shape"}))))
    assert message.startswith("The crossover 'broken' returned shape (") and ", 30) for solutions of shape (" in message
    changes = {"crossover": ("uniform", {}), "mutation": ("broken", {"what": "dtype"})}
    message = _message(lambda: _run("int_alloc", algorithm, _with(config, **changes)))
    assert message.startswith("The mutation 'broken' returned float64 values for int")

    def called_at_once(parents: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        return parents

    register("function", called_at_once)
    message = _message(lambda: _run("zdt1", algorithm, _with(config, crossover=("function", {}))))
    assert message.endswith("Register its class, or a function that returns the operator.")
    register("number", 3)
    assert "which is not a class or a function" in _message(lambda: _run("zdt1", algorithm, _with(config, crossover=("number", {}))))


@pytest.mark.parametrize(("role", "name"), [("crossover", "same_parents"), ("mutation", "exchange"), ("crossover", "sbx")])
def test_only_the_program_that_registered_the_operator_repeats_the_run(role: str, name: str, tmp_path: Path) -> None:
    """A replay in another program, even of an operator that replaced one of VAMOS, stops and says why."""
    registry = get_operator_registry()
    registry.register("same_parents", SameParents)
    registry.register("exchange", Exchange)
    registry.register("sbx", SwapHalves, override=True)
    config = _with(NSGAIIConfig, **{"crossover": ("blx_alpha", {}), role: (name, {})})
    save_result(_run("zdt1", "nsgaii", config), tmp_path / "run")
    recorded = json.loads((tmp_path / "run" / "manifest.json").read_text(encoding="utf-8"))["resolved_spec"]["operators"][role]
    assert recorded["component_id"] == f"vamos.operator:{name}@1" and recorded["provider"]["type"] == "unavailable"
    assert load_result(tmp_path / "run").F.shape[1] == 2
    assert verify_run(tmp_path / "run").artifact_integrity == "valid"
    with pytest.raises(UnsupportedReplayProviderError) as caught:
        reproduce(tmp_path / "run")
    assert f"$.resolved_spec.operators.{role}.provider" in str(caught.value)
    if name != "sbx":
        assert f"Register the {role} '{name}' in a program and call optimize()" in str(caught.value)


def test_the_example_of_the_guide_runs() -> None:
    guide = (Path(__file__).parents[2] / "docs" / "topics" / "plugin_guide.md").read_text(encoding="utf-8")
    example = guide.split("## A crossover or a mutation of your own", 1)[1].split("```python\n", 1)[1].split("```", 1)[0]
    names: dict[str, Any] = {}
    exec(compile(example, "plugin_guide.md", "exec"), names)  # noqa: S102 - the example of this repository
    assert names["result"].F.shape[1] == 2
