"""Multiple-comparison corrections of p-values.

Each correction returns adjusted p-values in the input order, capped at 1. A NaN p-value, from a
test that could not be computed, stays NaN and does not count as a hypothesis.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

Correction = Literal["holm", "bh", "none"]


def holm(p_values: ArrayLike) -> NDArray[np.float64]:
    """Holm's (1979) step-down adjusted p-values.

    The ``i``-th smallest of ``m`` p-values is multiplied by ``m - i + 1``, and each adjusted value
    is at least the one before it, so a hypothesis is rejected at level ``alpha`` exactly when its
    adjusted p-value is at most ``alpha``.
    """
    p, order = _ordered(p_values)
    result = np.full(p.shape, np.nan)
    m = order.size
    if m:
        adjusted = np.maximum.accumulate((m - np.arange(m)) * p[order])
        result[order] = np.minimum(adjusted, 1.0)
    return result


def benjamini_hochberg(p_values: ArrayLike) -> NDArray[np.float64]:
    """Benjamini and Hochberg's (1995) false-discovery-rate adjusted p-values.

    The ``i``-th smallest of ``m`` p-values is multiplied by ``m / i``, and each adjusted value is
    the smallest of those from its own rank up.
    """
    p, order = _ordered(p_values)
    result = np.full(p.shape, np.nan)
    m = order.size
    if m:
        scaled = p[order] * m / np.arange(1, m + 1)
        result[order] = np.minimum(np.minimum.accumulate(scaled[::-1])[::-1], 1.0)
    return result


def adjust_p_values(p_values: ArrayLike, correction: Correction) -> NDArray[np.float64]:
    """Adjust ``p_values`` with ``"holm"``, ``"bh"`` (Benjamini-Hochberg) or ``"none"``."""
    if correction == "holm":
        return holm(p_values)
    if correction == "bh":
        return benjamini_hochberg(p_values)
    if correction == "none":
        return np.array(p_values, dtype=float).ravel()
    raise ValueError(f"Unknown multiple-comparison correction {correction!r}; use 'holm', 'bh' or 'none'.")


def _ordered(p_values: ArrayLike) -> tuple[NDArray[np.float64], NDArray[np.intp]]:
    """The p-values as a flat array, and the positions of the valid ones from the smallest p-value up."""
    p = np.asarray(p_values, dtype=float).ravel()
    valid = np.flatnonzero(~np.isnan(p))
    return p, valid[np.argsort(p[valid], kind="stable")]


__all__ = ["Correction", "adjust_p_values", "benjamini_hochberg", "holm"]
