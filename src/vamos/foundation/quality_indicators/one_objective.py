"""Indicators of fronts with one objective, computed without MooCore.

MooCore measures sets of two or more objectives. With one, its results depend on the version: in
0.2.0 the exact hypervolume can be NaN or not return, up to 0.3.1 the epsilon indicators can be
wrong and ``hv_approx`` may not return, and 0.3.2 refuses ``hv_contributions``. With one objective
only the best value of each set counts, so the definitions reduce to the formulas of this module.

Every function takes ``(n_points, 1)`` arrays with at least one row and ``maximise`` as MooCore does:
a boolean or a sequence with one.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from .hypervolume import hypervolume, hypervolume_contributions

FloatArray = NDArray[np.float64]


def _sign(maximise: bool | Sequence[bool]) -> float:
    """-1 to turn a maximized objective into a minimized one, and 1 otherwise."""
    return -1.0 if bool(np.all(maximise)) else 1.0


def hv(front: FloatArray, reference_point: FloatArray, maximise: bool | Sequence[bool]) -> float:
    """The distance from the best value of the front to the reference point, 0 when no point is inside it."""
    sign = _sign(maximise)
    return hypervolume(sign * front, sign * reference_point)


def hv_contributions(front: FloatArray, reference_point: FloatArray, maximise: bool | Sequence[bool]) -> FloatArray:
    """The whole hypervolume for the best value, unless it is repeated, and 0 for the others."""
    sign = _sign(maximise)
    return hypervolume_contributions(sign * front, sign * reference_point)


def epsilon_additive(front: FloatArray, reference_front: FloatArray, maximise: bool | Sequence[bool]) -> float:
    """How much worse the best value of the front is than the best value of the reference front."""
    sign = _sign(maximise)
    return float((sign * front).min() - (sign * reference_front).min())


def epsilon_multiplicative(front: FloatArray, reference_front: FloatArray, maximise: bool | Sequence[bool]) -> float:
    """The ratio between the best values of the front and of the reference front, all strictly positive."""
    if (front <= 0.0).any() or (reference_front <= 0.0).any():
        raise ValueError("epsilon_multiplicative requires strictly positive values in the front and in the reference front.")
    if _sign(maximise) < 0.0:
        return float(reference_front.max() / front.max())
    return float(front.min() / reference_front.min())


__all__ = ["epsilon_additive", "epsilon_multiplicative", "hv", "hv_contributions"]
