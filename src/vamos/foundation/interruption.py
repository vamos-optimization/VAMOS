"""Ctrl+C in a run that finishes its generation and keeps what it has found, as NSGA-II's does."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any


def interruption(message: str, result: Any = None) -> KeyboardInterrupt:
    """A ``KeyboardInterrupt`` with ``message`` whose ``result`` is what the interrupted run had found.

    It is the built-in exception, not a subclass: the interpreter ends the process as Ctrl+C does
    only for that type, which is what stops a shell loop over several commands.
    """
    stop: Any = KeyboardInterrupt(message)
    stop.result = result
    return stop  # type: ignore[no-any-return]


def raise_if_interrupted(data: Mapping[str, Any], result: Any = None) -> None:
    """Raise the ``KeyboardInterrupt`` that cut short the run of ``data``, if one did.

    Every caller of a run needs it, so that a loop, a study or a comparison never takes the shortened
    run for a finished one and goes on.
    """
    if data.get("interrupted") is True:
        raise interruption(
            f"Ctrl+C stopped the run after {data.get('evaluations')} evaluations; the 'result' of this exception has what it had found.",
            data if result is None else result,
        )


__all__ = ["interruption", "raise_if_interrupted"]
