from __future__ import annotations

from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray

from vamos.foundation.observer import RunContext


class LiveVisualization(Protocol):
    """Callback interface for live/streaming visualization: the ``live_viz`` of ``optimize``.

    A run calls ``on_start`` once when it starts, ``on_generation`` once per generation and ``on_end``
    once when it ends. Every built-in algorithm calls ``on_generation`` with one payload:

    - ``generation`` is 0 right after the initial population is evaluated and grows by one
      per generation; steady-state algorithms (SMS-EMOA, MOEA/D) report one generation per
      ``pop_size`` evaluations;
    - ``F`` and ``X`` are the objective and decision vectors of the whole current population,
      row by row (SPEA2's environmental archive, SMPSO's swarm), with the configuration's
      ``live_callback_mode="population"``, the default of every algorithm but NSGA-II;
      ``"nd_only"``, NSGA-II's default, sends the population's first front instead;
    - ``stats["evals"]`` is the number of evaluations used so far;
    - with ``live_callback_mode="population_archive"``, ``stats["archive"]`` also holds the
      external archive, ``{"X": ..., "F": ...}``, which is what a run with an archive returns
      (SMPSO's leaders when it has no external archive); without an archive the key is absent.

    ``ctx`` describes the run (its problem, algorithm and configuration); its attributes are not part
    of the stable interface. ``on_end`` receives the run's final objective vectors as ``final_F``; the
    built-in algorithms pass no ``final_stats``. Observe the arrays without modifying them.

    An exception raised by a callback propagates and stops the run. A callback that also has
    ``should_stop`` can end the run early: see :class:`StoppableLiveVisualization`.

    Development after 1.5.3: stable, exported by ``vamos`` and ``vamos.api``.
    """

    def on_start(self, ctx: RunContext | None = None) -> None: ...

    def on_generation(
        self,
        generation: int,
        F: NDArray[np.float64] | None = None,
        X: NDArray[np.generic] | None = None,
        stats: dict[str, Any] | None = None,
    ) -> None: ...

    def on_end(
        self,
        final_F: NDArray[np.float64] | None = None,
        final_stats: dict[str, Any] | None = None,
    ) -> None: ...


class StoppableLiveVisualization(LiveVisualization, Protocol):
    """A live callback that can end the run early: a :class:`LiveVisualization` with ``should_stop``.

    ``should_stop`` is optional for a live callback; the run calls it when the callback has it. Every
    built-in algorithm calls it at least after each generation that it reports to ``on_generation``
    (some, such as SMS-EMOA and PAES, after every step) and, as soon as it returns true, ends the run:
    the result holds what the run reached, and ``on_end`` is called as usual. An exception raised by
    ``should_stop`` propagates and stops the run.

    Development after 1.5.3: new, exported by ``vamos`` and ``vamos.api``.
    """

    def should_stop(self) -> bool: ...


class NoOpLiveVisualization:
    """Default no-op implementation."""

    def on_start(self, ctx: RunContext | None = None) -> None:
        return None

    def on_generation(
        self,
        generation: int,
        F: NDArray[np.float64] | None = None,
        X: NDArray[np.generic] | None = None,
        stats: dict[str, Any] | None = None,
    ) -> None:
        return None

    def on_end(
        self,
        final_F: NDArray[np.float64] | None = None,
        final_stats: dict[str, Any] | None = None,
    ) -> None:
        return None


__all__ = ["LiveVisualization", "NoOpLiveVisualization", "StoppableLiveVisualization"]
