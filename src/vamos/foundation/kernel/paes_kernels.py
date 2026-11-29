"""The contract of a compiled PAES step, exposed through ``KernelBackend.paes_kernels`` (development after 1.5.2)."""

from __future__ import annotations

from typing import Protocol

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


class PAESKernels(Protocol):
    """Compiled kernels of a PAES step (development after 1.5.2).

    The reference is the NumPy code of ``vamos.engine.algorithm.paes``; a backend that returns these
    kernels guarantees the same mutants and the same decisions for the same draws and values.
    """

    name: str

    def mutate_polynomial_clip(
        self,
        X: FloatArray,
        draws: FloatArray,
        prob: float,
        eta: float,
        pm_lower: FloatArray,
        pm_upper: FloatArray,
        clip_lower: FloatArray,
        clip_upper: FloatArray,
    ) -> None: ...

    def assess(
        self, F: FloatArray, V: FloatArray, cur_f: FloatArray, cur_v: float, f: FloatArray, v: float
    ) -> tuple[int, bool, NDArray[np.bool_]]: ...

    def crowded_members(self, F: FloatArray, f: FloatArray, bisections: int) -> NDArray[np.int64]: ...

    def less_crowded(self, F: FloatArray, f: FloatArray, cur_f: FloatArray, bisections: int) -> bool: ...


__all__ = ["PAESKernels"]
