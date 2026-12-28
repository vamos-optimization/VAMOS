"""The hypervolume that a command prints after its runs, exact only where that is quick.

The cost of the exact value grows exponentially with the number of objectives: 100 points take about a
second with eight objectives, and more than 100 seconds with twelve. The runs are finished and saved by then,
so a command must not wait for it.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from vamos.experiment.optimization_result.ranking import selection_candidates
from vamos.foundation.quality_indicators.hypervolume import exact_hypervolume_library, hypervolume
from vamos.foundation.quality_indicators.pareto import pareto_filter

APPROXIMATION_SAMPLES = 100_000
_MOOCORE_MAX_OBJECTIVES = 31

# The most points, by number of objectives, whose exact hypervolume takes up to about three seconds, measured
# on spherical, linear, inverted and convex fronts. Fewer objectives than the first key have no limit, and a
# number between two keys follows the lower one.
_QUICK_POINTS_COMPILED = {6: 1000, 7: 200, 8: 100, 9: 75, 10: 50, 11: 20, 16: 10}
_QUICK_POINTS_PYTHON = {4: 100, 5: 50, 6: 20, 8: 5}


def _logger() -> logging.Logger:
    return logging.getLogger(__name__)


def exact_is_quick(n_points: int, n_obj: int, *, compiled: bool) -> bool:
    """Whether the exact hypervolume of a front takes seconds at most, whatever its shape.

    Parameters
    ----------
    n_points, n_obj : int
        The size of the front.
    compiled : bool
        Whether MooCore or libhv computes it, rather than VAMOS's Python code.
    """
    limits = _QUICK_POINTS_COMPILED if compiled else _QUICK_POINTS_PYTHON
    keys = [key for key in limits if key <= n_obj]
    return not keys or n_points <= limits[max(keys)]


def result_front(payload: Mapping[str, Any]) -> np.ndarray[Any, Any]:
    """The non-dominated rows of the ``F`` of a run, feasible ones first, as :meth:`OptimizationResult.front` gives them.

    A run returns its population, whose dominated and infeasible rows belong in no hypervolume, spread or plot.
    """
    F = np.asarray(payload["F"], dtype=float)
    return np.asarray(pareto_filter(F[selection_candidates(F, payload.get("G"), feasible_only=True)]), dtype=float)


def attach_hypervolume(results: Sequence[dict[str, Any]], reference: np.ndarray[Any, Any]) -> str:
    """Set ``hv`` and ``hv_source`` in each result, all of them with the same method.

    Parameters
    ----------
    results : sequence of dict
        The runs of one problem, with their ``front`` (:func:`result_front`). ``_kernel_backend`` is removed from each.
    reference : numpy.ndarray
        The reference point of every value.

    Returns
    -------
    str
        ``"exact"``; ``"approximate"``, MooCore's approximation, when an exact value would be costly; or
        ``"none"`` when neither can be computed. The reason for the last two is logged by ``log_method``.
    """
    fronts = [np.asarray(res["front"], dtype=float) for res in results if res.get("front") is not None]
    method = _method(fronts, exact_hypervolume_library())
    for res in results:
        backend = res.pop("_kernel_backend", None)
        res["hv"], res["hv_source"] = None, "none"
        if res.get("front") is None or method == "none":
            continue
        if method == "approximate":
            from vamos.foundation.quality_indicators.moocore_indicators import HVApproxIndicator

            res["hv"] = HVApproxIndicator(reference_point=reference).compute(res["front"], samples=APPROXIMATION_SAMPLES).value
            res["hv_source"] = "hv_approx"
        elif backend and backend.supports_quality_indicator("hypervolume"):
            res["hv"], res["hv_source"] = backend.hypervolume(res["front"], reference), backend.__class__.__name__
        else:
            res["hv"], res["hv_source"] = hypervolume(res["front"], reference), "global"
    return method


def _method(fronts: Sequence[np.ndarray[Any, Any]], library: str) -> str:
    if library == "moocore" and any(front.shape[1] > _MOOCORE_MAX_OBJECTIVES for front in fronts):
        return "none"
    if all(exact_is_quick(*front.shape, compiled=library != "python") for front in fronts):
        return "exact"
    return "approximate" if library == "moocore" else "none"


def log_method(method: str, results: Sequence[dict[str, Any]]) -> None:
    """Say why the hypervolume of a command's runs is approximate or missing; nothing when it is exact."""
    if method == "exact":
        return
    n_points, n_obj = max(np.shape(res["front"]) for res in results if res.get("front") is not None)
    if method == "approximate":
        _logger().info(
            "The exact hypervolume of %d points with %d objectives could take minutes or hours. This is the approximation of "
            "vamos.indicators.HVApproxIndicator with samples=%d; do not compare it with an exact value.",
            n_points,
            n_obj,
            APPROXIMATION_SAMPLES,
        )
    elif n_obj > _MOOCORE_MAX_OBJECTIVES:
        _logger().info("Hypervolume not computed: MooCore takes at most %d objectives, not %d.", _MOOCORE_MAX_OBJECTIVES, n_obj)
    else:
        _logger().info(
            "Hypervolume not computed: the exact value of %d points with %d objectives could take minutes or hours. The runs are "
            'saved. With MooCore (pip install "vamos-optimization[compute]") the command computes larger fronts and '
            "approximates the costly ones.",
            n_points,
            n_obj,
        )


__all__ = ["APPROXIMATION_SAMPLES", "attach_hypervolume", "exact_is_quick", "log_method", "result_front"]
