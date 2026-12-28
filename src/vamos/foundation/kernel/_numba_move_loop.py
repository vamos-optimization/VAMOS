"""The loops over moves, compiled. Exposed through ``KernelBackend.move_loop``.

The references are functions such as ``local_descent.descent_loop``, which build a loop from the functions of a problem
and of a neighbourhood. Here those functions and the loop are compiled as they are. Numba cannot store on disk a kernel
that embeds functions given at run time, so each combination is compiled once per process, in about a second.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import lru_cache
from typing import Any

from numba import NumbaError

from vamos.foundation.exceptions import ConfigurationError

from .numba_ops import njit


@lru_cache(maxsize=64)
def numba_move_loop(build: Callable[..., Callable[..., Any]], functions: tuple[Callable[..., Any], ...]) -> Callable[..., Any]:
    """The loop of ``build(*functions)``, compiled on its first call.

    The first two functions are the value and the update of the incremental objective.
    """
    names = f"{functions[0].__module__}.{functions[0].__qualname__} and {functions[1].__qualname__}"
    compiled = njit(error_model="numpy")
    kernel = compiled(build(*(compiled(function) for function in functions)))

    def run(*arguments: Any) -> Any:
        try:
            return kernel(*arguments)
        except NumbaError as exc:
            raise ConfigurationError(
                f"Numba cannot compile the incremental objective ({names}).",
                suggestion="Write them over scalars and arrays, decorate with numba.njit every function they call, "
                "or use engine='numpy'. The cause above names the line.",
            ) from exc

    return run


__all__ = ["numba_move_loop"]
