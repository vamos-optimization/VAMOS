"""The parent selections of NSGA-II, IBEA and SMS-EMOA: which parents they take, and what they accept."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

import vamos
from vamos.algorithms import IBEAConfig, NSGAIIConfig, SMSEMOAConfig
from vamos.engine.algorithm.components.selection import SUSSelection
from vamos.engine.algorithm.ibea import IBEA
from vamos.engine.algorithm.nsgaii import NSGAII
from vamos.exceptions import ConfigurationError
from vamos.foundation.kernel.numpy_backend import NumPyKernel

# Children that are copies of their parents.
COPY = {"crossover": ("sbx", {"prob": 0.0}), "mutation": ("pm", {"prob": 0.0})}
CONFIGS = {"nsgaii": NSGAIIConfig, "ibea": IBEAConfig, "smsemoa": SMSEMOAConfig}


def _config(algorithm: str, selection: Any, **settings: Any) -> Any:
    settings = {"pop_size": 20, "result_mode": "population", "selection": selection, **COPY, **settings}
    if algorithm == "ibea":
        settings |= {"indicator": "eps", "kappa": 0.05}
    if algorithm == "smsemoa":
        settings |= {"reference_point": {"offset": 1.0, "adaptive": True}}
    return CONFIGS[algorithm](**settings)


def _problem() -> Any:
    # One objective, so that every solution has a place of its own.
    return vamos.make_problem(
        lambda X: np.sum(X**2, axis=1), n_var=4, n_obj=1, xl=-1.0, xu=1.0, vectorized=True, encoding="real", name="sphere"
    )


def _parents(algorithm: str, selection: Any, generations: int = 200) -> Any:
    """The places in the population, 0 for the best solution, of the pairs of parents that an algorithm takes."""
    problem, places = _problem(), []
    if algorithm == "nsgaii":
        runs = [NSGAII(_config(algorithm, selection, offspring_size=20 * generations).to_dict(), NumPyKernel())]
    else:
        runs = [IBEA(_config(algorithm, selection).to_dict(), NumPyKernel()) for _ in range(generations)]
    for seed, run in enumerate(runs):
        run.initialize(problem, ("max_evaluations", 100_000), seed=seed)
        state = run._st
        order = np.argsort(state.F[:, 0])
        children = run.ask()
        row = (children[:, None, :] == state.X[order][None, :, :]).all(axis=2)
        assert row.any(axis=1).all()
        places.append(row.argmax(axis=1))
    return np.concatenate(places).reshape(-1, 2)


@pytest.mark.parametrize("algorithm", ["nsgaii", "ibea"])
@pytest.mark.parametrize(
    ("selection", "best", "worst"),
    [
        (("tournament", {"size": 2}), 0.1, 0.0),
        (("random", {}), 0.05, 0.05),
        # Linear ranking: the best of n solutions has probability sp/n, and the worst (2 - sp)/n.
        (("ranking", {}), 0.1, 0.0),
        (("ranking", {"sp": 1.5}), 0.075, 0.025),
        (("ranking", {"sp": 1.0}), 0.05, 0.05),
        (("Ranking", {}), 0.1, 0.0),
        (("boltzmann", {}), 1 - np.exp(-1 / 2), 0.0),
        (("boltzmann", {"temperature": 0.01}), 1.0, 0.0),
        (("boltzmann", {"temperature": 1e6}), 0.05, 0.05),
        (("sus", {}), 0.1, 0.0),
    ],
)
def test_the_best_and_the_worst_are_parents_as_often_as_the_selection_says(
    algorithm: str, selection: Any, best: float, worst: float
) -> None:
    places = _parents(algorithm, selection)
    assert (places == 0).mean() == pytest.approx(best, abs=0.02)
    assert (places == 19).mean() == pytest.approx(worst, abs=0.015)


@pytest.mark.parametrize("algorithm", ["nsgaii", "ibea"])
def test_universal_sampling_mates_solutions_of_the_whole_population(algorithm: str) -> None:
    places = _parents(algorithm, ("sus", {}))
    # A solution mates with itself as often as two independent parents coincide, about 7 % of the times.
    assert (places[:, 0] == places[:, 1]).mean() < 0.12
    assert np.abs(places[:, 0] - places[:, 1]).mean() > 4


def test_universal_sampling_takes_each_solution_as_often_as_its_fitness_says() -> None:
    fitness = np.array([3.0, 0.0, 1.0, 6.0])
    counts = np.bincount(SUSSelection(rng=np.random.default_rng(0))(range(4), 25, fitness=fitness), minlength=4)
    expected = 25 * fitness / 10
    assert (np.abs(counts - expected) < 1).all() and counts.sum() == 25


@pytest.mark.parametrize("algorithm", ["nsgaii", "ibea", "smsemoa"])
@pytest.mark.parametrize(
    ("selection", "message"),
    [
        (("roulette", {}), "selection 'roulette'"),
        (("tournament", {"k": 3}), "tournament selection options: k"),
        (("tournament", {"size": 0}), "selection 'tournament' parameter size"),
        (("random", {"size": 3}), "random selection options: size"),
    ],
)
def test_what_a_selection_does_not_take_is_rejected(algorithm: str, selection: Any, message: str) -> None:
    with pytest.raises(ConfigurationError, match=message):
        _config(algorithm, selection)


@pytest.mark.parametrize("algorithm", ["nsgaii", "ibea"])
@pytest.mark.parametrize(
    ("selection", "message"),
    [
        (("ranking", {"pressure": 2}), "ranking selection options: pressure"),
        (("ranking", {"sp": 2.1}), "sp must be in \\[1, 2\\]"),
        (("ranking", {"sp": 0.9}), "sp must be in \\[1, 2\\]"),
        (("boltzmann", {"temperatura": 2.0}), "boltzmann selection options: temperatura"),
        (("boltzmann", {"temperature": 0.0}), "temperature must be finite and > 0"),
        (("boltzmann", {"temperature": float("inf")}), "temperature must be finite and > 0"),
        (("sus", {"size": 2}), "sus selection options: size"),
    ],
)
def test_the_options_of_the_other_selections_are_checked(algorithm: str, selection: Any, message: str) -> None:
    with pytest.raises(ConfigurationError, match=message):
        _config(algorithm, selection)


@pytest.mark.parametrize("method", ["boltzmann", "ranking", "sus"])
def test_smsemoa_rejects_the_selections_that_it_does_not_run(method: str) -> None:
    with pytest.raises(ConfigurationError, match=f"SMS-EMOA does not support selection '{method}'.*random.*tournament"):
        _config("smsemoa", (method, {}))
