"""Whether the binary, integer and permutation operators use their Numba kernels.

``VAMOS_USE_NUMBA_VARIATION`` chooses them for the process. An algorithm that
takes the choice from its configuration binds it to its own operators with
``bind_numba_variation``, so it holds while those operators run and never
reaches the runs that follow.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any, Generic, TypeVar

_R = TypeVar("_R")

# Set only inside ``numba_variation``, which restores the previous value when its block ends.
_NUMBA_VARIATION_OVERRIDE: bool | None = None


@contextmanager
def numba_variation(enabled: bool | None) -> Iterator[None]:
    """Choose the Numba variation kernels inside the block only (None defers to the environment)."""
    global _NUMBA_VARIATION_OVERRIDE
    previous = _NUMBA_VARIATION_OVERRIDE
    _NUMBA_VARIATION_OVERRIDE = None if enabled is None else bool(enabled)
    try:
        yield
    finally:
        _NUMBA_VARIATION_OVERRIDE = previous


class NumbaVariationScope(Generic[_R]):
    """An operator that runs with the Numba variation choice of the configuration that built it."""

    def __init__(self, operator: Callable[..., _R], enabled: bool) -> None:
        self.operator = operator
        self.enabled = bool(enabled)

    def __call__(self, *args: Any, **kwargs: Any) -> _R:
        with numba_variation(self.enabled):
            return self.operator(*args, **kwargs)


def bind_numba_variation(operator: Callable[..., _R], enabled: bool) -> NumbaVariationScope[_R]:
    """Return ``operator`` running with the Numba variation kernels on or off, whatever the process chooses."""
    return NumbaVariationScope(operator, enabled)


def should_use_numba_variation() -> bool:
    """Return True if Numba variation ops should be used."""
    if _NUMBA_VARIATION_OVERRIDE is not None:
        return _NUMBA_VARIATION_OVERRIDE
    return os.environ.get("VAMOS_USE_NUMBA_VARIATION", "").lower() in {"1", "true", "yes"}


__all__ = ["NumbaVariationScope", "bind_numba_variation", "numba_variation", "should_use_numba_variation"]
