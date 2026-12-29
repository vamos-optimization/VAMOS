"""The median and the quartiles of a few numbers, as ``np.median`` and ``np.percentile`` give them.

CMA-ES needs them several times in each generation, for populations so small that most of the time of NumPy's functions goes
into preparing the calculation.
"""

from __future__ import annotations

from collections.abc import Iterable


def median(values: Iterable[float]) -> float:
    """The median: with an even number of values, the mean of the two in the middle."""
    ordered = sorted(values)
    middle = len(ordered) // 2
    return ordered[middle] if len(ordered) % 2 else (ordered[middle - 1] + ordered[middle]) / 2


def quartiles(values: Iterable[float]) -> tuple[float, float]:
    """The first and the third quartiles, with linear interpolation."""
    ordered = sorted(values)
    return _quantile(ordered, 0.25), _quantile(ordered, 0.75)


def _quantile(ordered: list[float], q: float) -> float:
    place = q * (len(ordered) - 1)
    below = int(place)
    share = place - below
    low, high = ordered[below], ordered[min(below + 1, len(ordered) - 1)]
    # From the closest of both, so that the rounding is NumPy's.
    return low + (high - low) * share if share < 0.5 else high - (high - low) * (1 - share)


__all__ = ["median", "quartiles"]
