"""IBEA-specific state container.

This module provides the state dataclass for IBEA's ask/tell interface.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from vamos.engine.algorithm.components.results import (
    apply_final_archive_subset,
    feasible_result_indices,
    get_external_archive_constraints,
    get_external_archive_contents,
    wants_population_result,
)
from vamos.engine.algorithm.components.state import AlgorithmState
from vamos.engine.variation import VariationPipeline


@dataclass
class IBEAState(AlgorithmState):
    """State container for IBEA with ask/tell interface.

    Extends the base AlgorithmState with IBEA-specific fields for
    indicator and fitness tracking.

    Additional Attributes
    ---------------------
    indicator : str
        Quality indicator type ("epsilon" or "hypervolume").
    kappa : float
        Scaling factor for fitness computation.
    fitness : np.ndarray
        Current fitness values.
    sel_method : str
        Parent selection.
    pressure : float
        Size of the tournament, or the option of another selection: see ``parent_selection``.
    variation : Any
        Variation pipeline for offspring generation.
    """

    indicator: str = "epsilon"
    kappa: float = 0.05
    fitness: np.ndarray[Any, Any] = field(default_factory=lambda: np.array([]))
    sel_method: str = "tournament"
    pressure: float = 2
    variation: VariationPipeline | None = None


def build_ibea_result(
    state: IBEAState,
    hv_reached: bool = False,
    kernel: Any = None,
) -> dict[str, Any]:
    """Build IBEA result dictionary from state.

    Parameters
    ----------
    state : IBEAState
        Current algorithm state.
    hv_reached : bool, optional
        Whether HV threshold was reached for early termination.
    kernel : KernelBackend, optional
        Kernel for computing non-dominated ranking. If provided, result
        will contain only non-dominated solutions.

    Returns
    -------
    dict
        Result dictionary with X, F, G, population, archive data, and metadata.
        X and F contain only non-dominated solutions when kernel is provided.
    """
    archive_contents = get_external_archive_contents(state)
    archive_G = get_external_archive_constraints(state)
    if archive_contents is not None and not wants_population_result(state):
        archive_X, archive_F = archive_contents
        result_X = archive_X.copy()
        result_F = archive_F.copy()
        result_G = archive_G.copy() if archive_G is not None else None
    else:
        should_filter = kernel is not None and not wants_population_result(state)
        if should_filter:
            try:
                selected = feasible_result_indices(state.F, state.G, state.constraint_mode, kernel)
                result_X = state.X[selected].copy()
                result_F = state.F[selected].copy()
                result_G = state.G[selected].copy() if state.G is not None else None
            except (ValueError, IndexError):
                result_X = state.X.copy()
                result_F = state.F.copy()
                result_G = state.G.copy() if state.G is not None else None
        else:
            result_X = state.X.copy()
            result_F = state.F.copy()
            result_G = state.G.copy() if state.G is not None else None

    result = {
        "X": result_X,
        "F": result_F,
        "G": result_G,
        "evaluations": state.n_eval,
        "generation": state.generation,
        "hv_reached": hv_reached,
        # Alias of hv_reached, kept until VAMOS 2.0.
        "hv_converged": hv_reached,
        "population": {"X": state.X.copy(), "F": state.F.copy(), "G": state.G.copy() if state.G is not None else None},
    }

    if archive_contents is not None:
        archive_X, archive_F = archive_contents
        result["archive_X"] = archive_X.copy()
        result["archive_F"] = archive_F.copy()
        result["archive_G"] = archive_G.copy() if archive_G is not None else None

    return apply_final_archive_subset(result, state)


__all__ = [
    "IBEAState",
    "build_ibea_result",
]
