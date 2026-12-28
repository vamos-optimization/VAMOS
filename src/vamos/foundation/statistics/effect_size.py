"""The Vargha-Delaney A12 effect size of two independent samples."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

# Vargha and Delaney (2000) thresholds on |A12 - 0.5|: below 0.06 negligible, 0.14 small, 0.21 medium.
_A12_THRESHOLDS = ((0.06, "negligible"), (0.14, "small"), (0.21, "medium"))


def vargha_delaney_a12(a: ArrayLike, b: ArrayLike) -> float:
    """``P(a > b) + P(a == b) / 2`` over every pair of a value of ``a`` and a value of ``b``.

    0.5 means no effect, and 0.5 too when either sample is empty. Infinities compare as the
    largest and smallest values; a NaN is neither larger than nor equal to anything.
    """
    x = np.asarray(a, dtype=float).ravel()
    y = np.asarray(b, dtype=float).ravel()
    if x.size == 0 or y.size == 0:
        return 0.5
    more = float(np.count_nonzero(x[:, None] > y[None, :]))
    equal = float(np.count_nonzero(x[:, None] == y[None, :]))
    return (more + 0.5 * equal) / (x.size * y.size)


def a12(a: ArrayLike, b: ArrayLike, *, higher_is_better: bool) -> float:
    """Probability that a value of ``a`` is better than a value of ``b``, ties counting one half."""
    if higher_is_better:
        return vargha_delaney_a12(a, b)
    return vargha_delaney_a12(-np.asarray(a, dtype=float), -np.asarray(b, dtype=float))


def a12_magnitude(value: float) -> str:
    """``"negligible"``, ``"small"``, ``"medium"`` or ``"large"``, by Vargha and Delaney's (2000) thresholds.

    A12 at least 0.56 is small, 0.64 medium and 0.71 large, and the same below 0.5: 0.29 is large.
    """
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"A12 is a probability, between 0 and 1; got {value}.")
    # Rounded so that a value on a threshold gets the same label on both sides: in floating point
    # 0.71 - 0.5 falls just short of 0.21 while 0.5 - 0.29 does not.
    distance = round(abs(value - 0.5), 12)
    for threshold, label in _A12_THRESHOLDS:
        if distance < threshold:
            return label
    return "large"


__all__ = ["a12", "a12_magnitude", "vargha_delaney_a12"]
