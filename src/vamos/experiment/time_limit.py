"""Callbacks that ``optimize`` puts around the user's: the ``max_time`` limit, and the record of an early stop."""

from __future__ import annotations

import math
import numbers
import time
from collections.abc import Mapping
from typing import Any

from vamos.engine.algorithm.components.hooks import live_should_stop
from vamos.engine.hooks.live_viz import LiveVisualization
from vamos.foundation.exceptions import ConfigurationError

#: The evaluation budget of a time limit without ``max_evaluations``: no run reaches it.
UNBOUNDED_EVALUATIONS = 2**62

# Read through the module so that tests can replace the clock.
_clock = time.monotonic


def parse_time_limit(value: object) -> tuple[float, int | None]:
    """``(seconds, max_evaluations)`` of a ``max_time`` termination value.

    The value is a positive finite number of seconds, or a mapping with ``seconds`` and an
    optional positive integer ``max_evaluations`` that also stops the run.
    """
    cap: object = None
    seconds: object = value
    if isinstance(value, Mapping):
        unknown = sorted(str(key) for key in value if key not in ("seconds", "max_evaluations"))
        if unknown or "seconds" not in value:
            raise ConfigurationError(
                f"The max_time termination takes seconds and an optional max_evaluations; got {sorted(map(str, value))}.",
                suggestion="Use ('max_time', 60) or ('max_time', {'seconds': 60, 'max_evaluations': 100000}).",
            )
        seconds, cap = value["seconds"], value.get("max_evaluations")
    if isinstance(seconds, bool) or not isinstance(seconds, numbers.Real) or not math.isfinite(float(seconds)) or float(seconds) <= 0:
        raise ConfigurationError(f"The max_time termination needs a positive finite number of seconds; got {seconds!r}.")
    if cap is not None and (isinstance(cap, bool) or not isinstance(cap, numbers.Integral) or int(cap) <= 0):
        raise ConfigurationError(f"The max_evaluations of a max_time termination must be a positive integer; got {cap!r}.")
    return float(seconds), None if cap is None else int(cap)


class Forwarder:
    """Pass each call on to the user's callback as the algorithm made it.

    A callback may declare only the arguments that the algorithms pass, such as ``on_end(self, final_F)``.
    """

    def __init__(self, inner: LiveVisualization | None) -> None:
        self._inner = inner

    def on_start(self, *args: Any, **kwargs: Any) -> None:
        if self._inner is not None:
            self._inner.on_start(*args, **kwargs)

    def on_generation(self, *args: Any, **kwargs: Any) -> None:
        if self._inner is not None:
            self._inner.on_generation(*args, **kwargs)

    def on_end(self, *args: Any, **kwargs: Any) -> None:
        if self._inner is not None:
            self._inner.on_end(*args, **kwargs)


class StopRecorder(Forwarder):
    """Forward every call to a callback and remember whether its ``should_stop`` ended the run.

    The run must be recorded as stopped by the callback: its resolved configuration alone does not repeat it.
    """

    def __init__(self, inner: LiveVisualization) -> None:
        super().__init__(inner)
        self.stopped = False

    def should_stop(self) -> bool:
        if self._inner is not None and live_should_stop(self._inner):
            self.stopped = True
            return True
        return False


class TimeLimit(Forwarder):
    """A live callback that asks the run to stop once its wall-clock time has passed.

    It forwards every call to the user's callback, whose ``should_stop`` is honored first;
    a subclass of ``NoOpLiveVisualization`` is a callback like any other.
    Algorithms check ``should_stop`` after each generation (MOEA/D and SMS-EMOA after each
    ``pop_size`` evaluations or step, and PAES after each step), so a run can overrun the limit by
    one generation.
    """

    def __init__(self, seconds: float, inner: LiveVisualization | None = None) -> None:
        super().__init__(inner)
        self._deadline = _clock() + seconds
        self.reached = False

    def should_stop(self) -> bool:
        if self._inner is not None and live_should_stop(self._inner):
            return True
        if not self.reached and _clock() >= self._deadline:
            self.reached = True
        return self.reached


__all__ = ["UNBOUNDED_EVALUATIONS", "Forwarder", "StopRecorder", "TimeLimit", "parse_time_limit"]
