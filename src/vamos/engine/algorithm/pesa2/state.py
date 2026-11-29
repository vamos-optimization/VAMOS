"""The state of a PESA-II run and its result."""

from __future__ import annotations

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
class PESA2State(AlgorithmState):
    """The archive and the internal population of a PESA-II run.

    ``X``, ``F`` and ``G`` are the archive, the paper's external population: at most ``pop_size``
    mutually non-dominated solutions, with ``V`` their overall violations. ``internal_X``,
    ``internal_F`` and ``internal_G`` are the last internal population, the candidates the last
    generation evaluated; ``offspring_size`` is the size of a full one. Generation 0 is the
    initial internal population, and each later generation one more internal population.
    """

    V: np.ndarray[Any, Any] = field(default_factory=lambda: np.empty(0))
    internal_X: np.ndarray[Any, Any] = field(default_factory=lambda: np.empty((0, 0)))
    internal_F: np.ndarray[Any, Any] = field(default_factory=lambda: np.empty((0, 0)))
    internal_G: np.ndarray[Any, Any] | None = None
    bisections: int = 5
    variation: VariationPipeline | None = None
    # The archive's comparisons and grid: the backend's compiled PESA-II kernels or the NumPy reference (see .archive).
    kernels: Any = None
    hv_reached: bool = False


def build_pesa2_result(state: PESA2State) -> dict[str, Any]:
    """The result of a PESA-II run: its archive, or the external archive when the run has one.

    The archive holds mutually non-dominated solutions under constrained dominance, so it is the
    run's non-dominated result: the feasible solutions or, when none is feasible, the least violated
    ones. ``result["population"]`` is the archive and ``result["internal_population"]`` the last
    internal population.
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
        "population": with_constraints({"X": state.X.copy(), "F": state.F.copy()}, None if state.G is None else state.G.copy()),
        "internal_population": with_constraints(
            {"X": state.internal_X.copy(), "F": state.internal_F.copy()}, None if state.internal_G is None else state.internal_G.copy()
        ),
    }
    if archive_contents is not None:
        archive_X, archive_F = archive_contents
        result["archive"] = with_constraints(
            {"X": np.asarray(archive_X).copy(), "F": np.asarray(archive_F).copy()}, None if archive_G is None else archive_G.copy()
        )
    return apply_final_archive_subset(result, state)


__all__ = ["PESA2State", "build_pesa2_result"]
