"""The objective of a problem after a small change of a solution, computed from what the change touches.

A single-objective problem offers it by defining ``incremental(neighborhood)``, which returns an
:class:`IncrementalObjective` for the neighbourhoods it supports and ``None`` for the others. A local search then
evaluates a move without evaluating the whole solution; it still counts as one evaluation. Development after 1.6.0: new.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from vamos.foundation.encoding import normalize_encoding
from vamos.foundation.exceptions import ConfigurationError
from vamos.foundation.kernel.local_descent import no_update
from vamos.foundation.kernel.local_moves import neighborhoods

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class IncrementalObjective:
    """How to evaluate the moves of one neighbourhood of a single-objective problem without constraints.

    ``value(x, state, i, j, data)`` returns the objective that the solution ``x`` would have after the move
    ``(i, j)``, and changes nothing. ``state`` is a float array whose first entry is the objective of ``x``;
    ``data`` is the tuple of arrays given here, such as a distance matrix.

    An objective that needs more than its current value keeps it in the other entries of ``state``: ``start(x, data)``
    returns them for a solution, and ``update(x, state, i, j, data)`` brings them up to date when the move is made,
    before ``x`` changes. The search itself updates the first entry.

    ``value`` and ``update`` must be functions defined at the top level of a module, over scalars and arrays, for
    Numba to compile them.
    """

    value: Callable[..., float]
    data: tuple[Any, ...] = ()
    start: Callable[..., FloatArray] | None = None
    update: Callable[..., None] = no_update

    def initial_state(self, x: NDArray[np.int64], objective: float) -> FloatArray:
        """The state of a solution whose objective is known."""
        extra = np.zeros(0) if self.start is None else np.asarray(self.start(x, self.data), dtype=float).ravel()
        return np.concatenate(([float(objective)], extra))


def incremental_objective(problem: Any, neighborhood: str) -> IncrementalObjective | None:
    """What ``problem`` offers to evaluate the moves of ``neighborhood``, or ``None`` when it must evaluate whole solutions."""
    offer = getattr(problem, "incremental", None)
    found = offer(neighborhood) if callable(offer) else None
    if found is None:
        return None
    if not isinstance(found, IncrementalObjective):
        raise ConfigurationError(
            f"{type(problem).__name__}.incremental('{neighborhood}') returned {type(found).__name__}.",
            suggestion="Return an IncrementalObjective, or None for a neighbourhood that needs full evaluations.",
        )
    if int(problem.n_obj) != 1 or int(getattr(problem, "n_constraints", 0) or 0) > 0:
        raise ConfigurationError(
            f"{type(problem).__name__} offers an incremental objective, but it does not have one objective and no constraints.",
            suggestion="Return None from incremental(): moves are then evaluated as whole solutions.",
        )
    return found


def default_neighborhood(problem: Any) -> str:
    """The moves of a local search whose configuration names none: those that fit ``problem``.

    They are ``"bit_flip"`` for binary variables. For a permutation, they are the first of ``"two_opt"``, ``"swap"`` and
    ``"insertion"`` with an incremental objective, and ``"swap"`` without one: it can reach every permutation, while
    2-opt, made for closed tours, never changes the first item.
    """
    encoding = normalize_encoding(getattr(problem, "encoding", "real"))
    if encoding == "binary":
        return "bit_flip"
    offered = (name for name, moves in neighborhoods().items() if encoding in moves.encodings and incremental_objective(problem, name))
    return next(offered, "swap")


__all__ = ["IncrementalObjective", "default_neighborhood", "incremental_objective"]
