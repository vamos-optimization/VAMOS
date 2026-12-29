"""The stable interface of ``optimize(..., live_viz=...)``: ``LiveVisualization`` and ``StoppableLiveVisualization``.

``vamos`` exports the engine's protocols, and the ux module reuses them instead of defining its own.
Every built-in algorithm calls ``on_start`` once, ``on_generation`` per generation with
``stats["evals"]``, an optional ``should_stop`` after each reported generation, and ``on_end`` once.
"""

from __future__ import annotations

import inspect
import warnings
from typing import Any

import numpy as np
import pytest

import vamos
import vamos.api
from vamos.algorithms import TabuConfig, available_algorithms
from vamos.engine.hooks import live_viz as engine_live_viz
from vamos.ux.visualization import live_viz as ux_live_viz


def test_one_protocol_exported_by_the_stable_facades_and_reused_by_ux() -> None:
    assert vamos.LiveVisualization is vamos.api.LiveVisualization is engine_live_viz.LiveVisualization
    assert vamos.StoppableLiveVisualization is vamos.api.StoppableLiveVisualization is engine_live_viz.StoppableLiveVisualization
    assert ux_live_viz.LiveVisualization is engine_live_viz.LiveVisualization
    assert ux_live_viz.NoOpLiveVisualization is engine_live_viz.NoOpLiveVisualization


def test_should_stop_is_what_the_second_protocol_adds() -> None:
    assert vamos.LiveVisualization in vamos.StoppableLiveVisualization.__mro__
    assert not hasattr(vamos.LiveVisualization, "should_stop")
    assert list(inspect.signature(vamos.StoppableLiveVisualization.should_stop).parameters) == ["self"]
    assert list(inspect.signature(vamos.LiveVisualization.on_generation).parameters) == ["self", "generation", "F", "X", "stats"]
    assert list(inspect.signature(vamos.LiveVisualization.on_end).parameters) == ["self", "final_F", "final_stats"]
    assert list(inspect.signature(vamos.LiveVisualization.on_start).parameters) == ["self", "ctx"]


class _StopAfterTwo(vamos.StoppableLiveVisualization):
    """Records the calls and asks to stop once generations 0 and 1 have been reported."""

    def __init__(self) -> None:
        self.starts = 0
        self.ends = 0
        self.generations: list[int] = []
        self.evals: list[int] = []
        self.final: Any = None
        self.final_stats: Any = "unset"

    def on_start(self, ctx: Any = None) -> None:
        self.starts += 1

    def on_generation(self, generation: int, F: Any = None, X: Any = None, stats: Any = None) -> None:
        self.generations.append(generation)
        self.evals.append(int(stats["evals"]))

    def on_end(self, final_F: Any = None, final_stats: Any = None) -> None:
        self.ends += 1
        self.final, self.final_stats = final_F, final_stats

    def should_stop(self) -> bool:
        return len(self.generations) >= 2


#: The runs of the algorithms that do not take ZDT1; the others run it with a population of 20.
_OTHER_RUNS: dict[str, dict[str, Any]] = {
    **{
        name: {"problem": "sphere", "pop_size": 20, "max_evaluations": 2000}
        for name in ("de", "shade", "lshade", "cmaes", "pso", "ga", "cro", "crosl")
    },
    # A descent of ILS or VNS, its generation, takes more than the 4850 moves of a whole neighbourhood.
    "ils": {"problem": "tsp_kroa100", "max_evaluations": 400_000},
    "vns": {"problem": "tsp_kroa100", "max_evaluations": 900_000},
    "tabu": {"problem": "tsp_kroa100", "algorithm_config": TabuConfig("swap", 1, 2), "max_evaluations": 80_000},
    "sa": {"problem": "tsp_kroa100", "max_evaluations": 30_000},
}


@pytest.mark.parametrize("name", available_algorithms())
def test_every_algorithm_follows_the_protocol_and_honours_should_stop(name: str) -> None:
    callback = _StopAfterTwo()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # the constrained algorithms note that ZDT1 has no constraints
        run = _OTHER_RUNS.get(name, {"problem": "zdt1", "pop_size": 20, "max_evaluations": 2000})
        result = vamos.optimize(algorithm=name, seed=1, engine="numpy", live_viz=callback, **run)

    assert callback.starts == 1 and callback.ends == 1
    assert callback.generations == [0, 1]
    assert callback.evals == sorted(callback.evals) and callback.evals[-1] == result.data["evaluations"] < run["max_evaluations"]
    assert callback.final_stats is None
    assert isinstance(callback.final, np.ndarray) and callback.final.shape[1] == (1 if name in _OTHER_RUNS else 2)
