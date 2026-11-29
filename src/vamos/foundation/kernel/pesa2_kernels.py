"""The contract of PESA-II's compiled archive decisions, exposed through ``KernelBackend.pesa2_kernels`` (development after 1.5.2)."""

from __future__ import annotations

from typing import Protocol

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


class PESA2Kernels(Protocol):
    """Compiled kernels of PESA-II's archive incorporation (development after 1.5.2).

    The reference is the NumPy code of ``vamos.engine.algorithm.pesa2.archive``; a backend that
    returns these kernels guarantees the same decisions for the same values.
    """

    name: str

    def dominated_by_archive(self, F: FloatArray, V: FloatArray, f: FloatArray, v: float) -> tuple[bool, NDArray[np.bool_]]: ...

    def most_crowded(self, F: FloatArray, bisections: int) -> NDArray[np.int64]: ...


__all__ = ["PESA2Kernels"]
