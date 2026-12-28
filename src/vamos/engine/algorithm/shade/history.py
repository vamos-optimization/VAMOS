"""The memory of successful parameters of SHADE and L-SHADE.

It has ``H`` slots, each with a crossover rate and a scale factor, all 0.5 at the start. Every target vector draws its CR
and its F around those of a random slot. A generation with successful trial vectors writes one slot, in turn, with the mean
of the parameters that succeeded, each weighted by the improvement it brought.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]

_START = 0.5
# The standard deviation of the normal draws of CR and the scale of the Cauchy draws of F.
_SPREAD = 0.1


class SuccessHistory:
    """The memories ``M_CR`` and ``M_F``.

    ``terminal`` chooses the update of CR. Without it, as in SHADE (2013), a slot takes the weighted arithmetic mean. With
    it, as in SHADE 1.1 and L-SHADE (2014), a slot takes the weighted Lehmer mean, or the terminal value, here NaN, when every
    successful CR is 0; a slot with the terminal value keeps it for the rest of the run and gives a CR of 0.
    """

    def __init__(self, size: int, *, terminal: bool) -> None:
        self.cr = np.full(int(size), _START)
        self.f = np.full(int(size), _START)
        self.position = 0
        self._terminal = terminal

    def draw(self, n: int, rng: np.random.Generator) -> tuple[FloatArray, FloatArray]:
        """The CR and the F of ``n`` target vectors.

        CR is normal around the slot's, brought to [0, 1]. F follows a Cauchy distribution around the slot's: a value of 0 or
        less is drawn again, and one above 1 becomes 1.
        """
        slot = rng.integers(0, self.cr.shape[0], size=n)
        cr = np.clip(self.cr[slot] + _SPREAD * rng.standard_normal(n), 0.0, 1.0)
        cr[np.isnan(cr)] = 0.0
        centre = self.f[slot]
        f = centre + _SPREAD * rng.standard_cauchy(n)
        while (again := np.flatnonzero(f <= 0.0)).size:
            f[again] = centre[again] + _SPREAD * rng.standard_cauchy(again.size)
        return cr, np.minimum(f, 1.0)

    def learn(self, cr: FloatArray, f: FloatArray, gain: FloatArray) -> None:
        """Write the next slot from the parameters of the successful trial vectors and the improvement of each, positive.

        Without successful trial vectors, the memory does not change.
        """
        if gain.size == 0:
            return
        largest = gain.max()
        # An infinite objective that becomes finite outweighs every finite improvement.
        weight = np.isinf(gain).astype(np.float64) if np.isinf(largest) else gain / largest
        self.f[self.position] = _lehmer_mean(f, weight)
        if not self._terminal:
            self.cr[self.position] = float(weight @ cr / weight.sum())
        elif np.isnan(self.cr[self.position]) or cr.max() == 0.0:
            self.cr[self.position] = np.nan
        else:
            self.cr[self.position] = _lehmer_mean(cr, weight)
        self.position = (self.position + 1) % self.cr.shape[0]


def _lehmer_mean(values: FloatArray, weight: FloatArray) -> float:
    total = float(weight @ values)
    return float(weight @ values**2) / total if total > 0.0 else 0.0


__all__ = ["SuccessHistory"]
