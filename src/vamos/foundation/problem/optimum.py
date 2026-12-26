"""The best objective value known for a single-objective problem, with where it comes from."""

from __future__ import annotations

import math
import numbers
from dataclasses import dataclass

from vamos.foundation.exceptions import ConfigurationError


@dataclass(frozen=True)
class KnownOptimum:
    """The optimal, or best known, objective value of a single-objective problem or instance.

    ``value`` is the value of the objective that VAMOS minimizes. ``source`` says where it comes from, for example a
    paper, a library with its version, or ``"analytical"``. ``proven`` is false for a best known value that nobody has
    proved optimal, which a run can improve.

    A problem gives it in its ``known_optimum`` attribute, or ``make_problem(..., known_optimum=...)``; the result of a
    run reports the distance to it in ``optimum_gap``.

    Development after 1.6.0: new.
    """

    value: float
    source: str
    proven: bool = True

    def __post_init__(self) -> None:
        if isinstance(self.value, bool) or not isinstance(self.value, numbers.Real) or not math.isfinite(float(self.value)):
            raise ConfigurationError(f"The value of a known optimum must be a finite number; got {self.value!r}.")
        if not isinstance(self.source, str) or not self.source.strip():
            raise ConfigurationError(
                "A known optimum needs its source.", suggestion="Name the paper, library or derivation the value comes from."
            )
        if not isinstance(self.proven, bool):
            raise ConfigurationError(f"proven must be True or False; got {self.proven!r}.")
        object.__setattr__(self, "value", float(self.value))


def check_known_optimum(problem: object) -> None:
    """Check the optional ``known_optimum`` of ``problem``: a :class:`KnownOptimum`, and only with one objective."""
    optimum = getattr(problem, "known_optimum", None)
    if optimum is None:
        return
    label = type(problem).__name__
    if not isinstance(optimum, KnownOptimum):
        raise ConfigurationError(
            f"{label}.known_optimum must be a KnownOptimum; got {optimum!r}.",
            suggestion="Use vamos.problems.KnownOptimum(value, source).",
        )
    n_obj = getattr(problem, "n_obj", None)
    if n_obj != 1:
        raise ConfigurationError(f"known_optimum is for problems with one objective; {label} has {n_obj}.")


__all__ = ["KnownOptimum", "check_known_optimum"]
