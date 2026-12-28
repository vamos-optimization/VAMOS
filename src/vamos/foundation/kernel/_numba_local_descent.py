"""The compiled descent of a local search, exposed through ``KernelBackend.local_descent``.

The reference is ``local_descent.descend``, compiled here as it is with the functions of the problem and of the
neighbourhood. Numba cannot store on disk a kernel that embeds functions given at run time, so each combination is
compiled once per process, in about a second.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

from numba import NumbaError

from vamos.foundation.exceptions import ConfigurationError

from .local_descent import Descent, DescentFunctions, FloatArray, IntArray, descend
from .numba_ops import njit


@lru_cache(maxsize=64)
def numba_local_descent(functions: DescentFunctions) -> Descent:
    """:func:`~.local_descent.descend` compiled with these functions, on its first call."""
    names = f"{functions.value.__module__}.{functions.value.__qualname__} and {functions.update.__qualname__}"
    compiled = njit(error_model="numpy")
    loop, value, update, next_move, apply = (compiled(function) for function in (descend, *functions))

    @njit(error_model="numpy")
    def kernel(
        x: IntArray,
        state: FloatArray,
        best_x: IntArray,
        cursor: IntArray,
        record: FloatArray,
        size: int,
        budget: int,
        gain: float,
        steepest: bool,
        data: Any,
        log_at: IntArray,
        log_f: FloatArray,
    ) -> tuple[int, int]:
        return loop(x, state, best_x, cursor, record, size, budget, gain, steepest, data, log_at, log_f, value, update, next_move, apply)

    def run(*arguments: Any) -> tuple[int, int]:
        try:
            return kernel(*arguments)
        except NumbaError as exc:
            raise ConfigurationError(
                f"Numba cannot compile the incremental objective ({names}).",
                suggestion="Write them over scalars and arrays, decorate with numba.njit every function they call, "
                "or use engine='numpy'. The cause above names the line.",
            ) from exc

    return run


__all__ = ["numba_local_descent"]
