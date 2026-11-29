"""The state of a PAES run and its result."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from vamos.engine.algorithm.components.results import (
    apply_final_archive_subset,
    get_external_archive_constraints,
    get_external_archive_contents,
    wants_population_result,
    with_constraints,
)
from vamos.engine.algorithm.components.state import AlgorithmState
from vamos.engine.variation.pipeline import VariationPipeline


@dataclass
class PAESState(AlgorithmState):
    """The archive and the current solution of a PAES run.

    ``X``, ``F`` and ``G`` are the archive, at most ``pop_size`` mutually non-dominated solutions,
    and ``V`` their overall violations; ``current_X``, ``current_F``, ``current_G`` and
    ``current_V`` are the current solution, one row each. A generation is ``pop_size`` mutants after
    the initial solution, so ``generation == steps // pop_size``.
    """

    V: np.ndarray[Any, Any] = field(default_factory=lambda: np.empty(0))
    current_X: np.ndarray[Any, Any] = field(default_factory=lambda: np.empty((0, 0)))
    current_F: np.ndarray[Any, Any] = field(default_factory=lambda: np.empty((0, 0)))
    current_G: np.ndarray[Any, Any] | None = None
    current_V: float = 0.0
    bisections: int = 5
    variation: VariationPipeline | None = None
    # The mutation of the current solution (see .mutation) and the numerical work of a step: the
    # backend's compiled PAES kernels or the NumPy reference (see .acceptance).
    mutate: Callable[[np.ndarray[Any, Any], np.random.Generator], np.ndarray[Any, Any]] | None = None
    kernels: Any = None
    steps: int = 0
    # The step count at which a final, shorter generation was sent to the live callback.
    live_final_steps: int = 0
    hv_reached: bool = False


def build_paes_result(state: PAESState) -> dict[str, Any]:
    """The result of a PAES run: its archive, or the external archive when the run has one.

    The archive holds mutually non-dominated solutions under constrained dominance, so it is the
    run's non-dominated result: the feasible solutions or, when none is feasible, the least violated
    ones. ``result["current"]`` is the current solution and ``result["population"]`` the archive.
    """
    archive_contents = get_external_archive_contents(state)
    archive_G = get_external_archive_constraints(state)
    if archive_contents is not None and not wants_population_result(state):
        result_X, result_F = (np.asarray(rows).copy() for rows in archive_contents)
        result_G = None if archive_G is None else archive_G.copy()
    else:
        result_X, result_F = state.X.copy(), state.F.copy()
        result_G = None if state.G is None else state.G.copy()

    result: dict[str, Any] = {
        "X": result_X,
        "F": result_F,
        "G": result_G,
        "evaluations": state.n_eval,
        "generation": state.generation,
        "hv_reached": state.hv_reached,
        # Alias of hv_reached, kept until VAMOS 2.0.
        "hv_converged": state.hv_reached,
        "current": with_constraints(
            {"X": state.current_X.copy(), "F": state.current_F.copy()}, None if state.current_G is None else state.current_G.copy()
        ),
        "population": with_constraints({"X": state.X.copy(), "F": state.F.copy()}, None if state.G is None else state.G.copy()),
    }
    if archive_contents is not None:
        archive_X, archive_F = archive_contents
        result["archive"] = with_constraints(
            {"X": np.asarray(archive_X).copy(), "F": np.asarray(archive_F).copy()}, None if archive_G is None else archive_G.copy()
        )
    return apply_final_archive_subset(result, state)


__all__ = ["PAESState", "build_paes_result"]
