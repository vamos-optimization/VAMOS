"""SA configuration."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any, Self

from vamos.foundation.encoding import EncodingLike, normalize_encoding
from vamos.foundation.exceptions import ConfigurationError
from vamos.foundation.problem.incremental import default_neighborhood

from .base import _ConfigBuilderState, _InitializerBuilder, _SerializableConfig, _validate_operators
from .trajectory import check_neighborhood


@dataclass(frozen=True)
class SAConfig(_SerializableConfig):
    """Configuration of simulated annealing for one objective.

    It is the method of Kirkpatrick, Gelatt and Vecchi (1983) with the schedule and the parameters of Johnson, Aragon,
    McGeoch and Schevon (1989), whose names are in parentheses. SA follows one solution, so there is no ``pop_size``.

    - ``neighborhood``: ``"two_opt"``, ``"swap"`` or ``"insertion"`` for permutations; ``"bit_flip"`` for binary variables.
      ``None`` takes the moves that fit the problem (see :meth:`for_problem`). 2-opt is for closed tours: it never
      changes the first item, which matters in an assignment or a sequence.
    - ``initial_acceptance`` (INITPROB): a short trial annealing gives the starting temperature, at which about this
      fraction of the moves is made.
    - ``initial_temperature`` (STARTTEMP): the starting temperature itself, which saves the trial.
    - ``cooling`` (TEMPFACTOR): what the temperature is multiplied by at each reduction.
    - ``size_factor`` (SIZEFACTOR): the moves evaluated at each temperature, as a multiple of the size of the
      neighbourhood.
    - ``min_acceptance`` (MINPERCENT): the solution is frozen after five temperatures that make at most this fraction of
      their moves and do not improve the best solution of the annealing. The run then anneals another random solution,
      while its budget lasts.

    The defaults are the values of the paper. One annealing then takes about a thousand times the size of the
    neighbourhood, so a small budget needs a smaller ``size_factor``. A ``cooling`` closer to 1 may need a smaller
    ``min_acceptance``, or a solution that still improves counts as frozen.

    Development after 1.6.0: new.
    """

    neighborhood: str | None = None
    initial_acceptance: float = 0.4
    initial_temperature: float | None = None
    cooling: float = 0.95
    size_factor: float = 16.0
    min_acceptance: float = 0.02
    initializer: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.neighborhood is not None:
            check_neighborhood("SA", "neighborhood", self.neighborhood)
        for name in ("initial_acceptance", "cooling"):
            _check_number(name, getattr(self, name), above=0.0, below=1.0, wanted="between 0 and 1, without them")
        _check_number("size_factor", self.size_factor, above=0.0, below=math.inf, wanted="positive")
        if self.min_acceptance != 0:
            _check_number("min_acceptance", self.min_acceptance, above=0.0, below=1.0, wanted="at least 0 and less than 1")
        if self.initial_temperature is not None:
            _check_number("initial_temperature", self.initial_temperature, above=0.0, below=math.inf, wanted="positive")

    @classmethod
    def default(cls, encoding: EncodingLike | None = None) -> SAConfig:
        """The moves that fit the problem, the default; ``bit_flip`` moves for binary variables."""
        return cls(neighborhood="bit_flip" if normalize_encoding(encoding, default="permutation") == "binary" else None)

    def for_problem(self, problem: Any) -> SAConfig:
        """This configuration with the neighbourhood that it leaves to the problem.

        It is ``"bit_flip"`` for binary variables. For a permutation, it is the one whose moves the problem evaluates from
        what they change, 2-opt for the tours of VAMOS, or ``"swap"`` when there is none.
        """
        return self if self.neighborhood is not None else replace(self, neighborhood=default_neighborhood(problem))

    @classmethod
    def builder(cls) -> _SAConfigBuilder:
        return _SAConfigBuilder()


def _check_number(field: str, value: object, *, above: float, below: float, wanted: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not above < value < below:
        raise ConfigurationError(f"SA's {field} must be a number {wanted}; got {value!r}.")


class _SAConfigBuilder(_ConfigBuilderState, _InitializerBuilder):
    """Fluent builder for SA configurations.

    Example:
        cfg = SAConfig.builder().neighborhood("two_opt").cooling(0.95).size_factor(16).build()
    """

    def neighborhood(self, name: str | None) -> Self:
        """The moves; by default, those that fit the problem."""
        self._cfg["neighborhood"] = name
        return self

    def initial_acceptance(self, fraction: float) -> Self:
        """The fraction of the moves made at the starting temperature, which a trial finds; 0.4 by default."""
        self._cfg["initial_acceptance"] = fraction
        return self

    def initial_temperature(self, temperature: float) -> Self:
        """The starting temperature, in the units of the objective, instead of the trial."""
        self._cfg["initial_temperature"] = temperature
        return self

    def cooling(self, factor: float) -> Self:
        """What each reduction multiplies the temperature by; 0.95 by default."""
        self._cfg["cooling"] = factor
        return self

    def size_factor(self, factor: float) -> Self:
        """The moves at each temperature, as a multiple of the size of the neighbourhood; 16 by default."""
        self._cfg["size_factor"] = factor
        return self

    def min_acceptance(self, fraction: float) -> Self:
        """The fraction of moves made below which a temperature counts as frozen; 0.02 by default."""
        self._cfg["min_acceptance"] = fraction
        return self

    def build(self) -> SAConfig:
        _validate_operators(self._cfg)
        return SAConfig(**self._cfg)


__all__ = ["SAConfig"]
