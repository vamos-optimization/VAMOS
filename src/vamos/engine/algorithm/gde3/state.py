"""The state of a GDE3 run and its result."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

from vamos.engine.algorithm.components.results import (
    apply_final_archive_subset,
    get_external_archive_constraints,
    get_external_archive_contents,
    wants_population_result,
    with_constraints,
)
from vamos.engine.algorithm.components.state import AlgorithmState

from .pruning import first_front

if TYPE_CHECKING:
    from vamos.foundation.kernel.backend import SelectionKernels

    from .variation import GDE3Variation


@dataclass
class GDE3State(AlgorithmState):
    """The population of a GDE3 run.

    ``X``, ``F`` and ``G`` are the population, ``pop_size`` vectors between generations, and ``C`` the
    violation ``max(g_k, 0)`` of each of their constraints (no columns without constraint
    handling). ``added`` is the number ``m`` of trial vectors the last generation added to the
    population before the pruning, and ``growth`` the total over the run.
    """

    C: np.ndarray[Any, Any] = field(default_factory=lambda: np.zeros((0, 0)))
    n_constraints: int = 0
    variation: GDE3Variation | None = None
    selection_kernels: SelectionKernels | None = None
    added: int = 0
    growth: int = 0
    hv_reached: bool = False


def result_rows(state: GDE3State) -> np.ndarray[Any, Any]:
    """The rows of the population that a non-dominated result reports: those no other row constraint-dominates.

    These are the feasible vectors that no feasible vector dominates or, when no vector is feasible,
    the vectors that no other dominates in constraint violation space.
    """
    return first_front(np.asarray(state.F, dtype=np.float64), np.asarray(state.C, dtype=np.float64))


def result_objectives(state: GDE3State) -> np.ndarray[Any, Any]:
    """The objective values of the rows the result reports, which an ``("hv", ...)`` target measures."""
    archive = get_external_archive_contents(state)
    if archive is not None and not wants_population_result(state):
        return np.asarray(archive[1])
    if wants_population_result(state):
        return np.asarray(state.F)
    return np.asarray(np.asarray(state.F)[result_rows(state)])


def build_gde3_result(state: GDE3State) -> dict[str, Any]:
    """The result of a GDE3 run.

    With ``result_mode="non_dominated"`` (the default), ``X``, ``F`` and ``G`` are the population's
    vectors that no other constraint-dominates; with ``"population"``, the whole population. With an
    external archive, the result is the archive unless ``result_mode`` is ``"population"``.
    ``result["population"]`` is always the final population.
    """
    archive_contents = get_external_archive_contents(state)
    archive_G = get_external_archive_constraints(state)
    if archive_contents is not None and not wants_population_result(state):
        result_X, result_F = (np.asarray(rows).copy() for rows in archive_contents)
        result_G = None if archive_G is None else archive_G.copy()
    elif wants_population_result(state):
        result_X, result_F = state.X.copy(), state.F.copy()
        result_G = None if state.G is None else state.G.copy()
    else:
        rows = result_rows(state)
        result_X, result_F = state.X[rows].copy(), state.F[rows].copy()
        result_G = None if state.G is None else state.G[rows].copy()

    result: dict[str, Any] = {
        "X": result_X,
        "F": result_F,
        "evaluations": state.n_eval,
        "generation": state.generation,
        "hv_reached": state.hv_reached,
        "population": with_constraints({"X": state.X.copy(), "F": state.F.copy()}, None if state.G is None else state.G.copy()),
    }
    with_constraints(result, result_G)
    if archive_contents is not None:
        archive_X, archive_F = archive_contents
        result["archive"] = with_constraints(
            {"X": np.asarray(archive_X).copy(), "F": np.asarray(archive_F).copy()}, None if archive_G is None else archive_G.copy()
        )
    return apply_final_archive_subset(result, state)


__all__ = ["GDE3State", "build_gde3_result", "result_objectives", "result_rows"]
