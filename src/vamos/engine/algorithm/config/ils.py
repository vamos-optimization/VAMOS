"""ILS configuration."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Literal, Self, get_args

from vamos.foundation.checks import did_you_mean
from vamos.foundation.encoding import EncodingLike, normalize_encoding
from vamos.foundation.exceptions import ConfigurationError
from vamos.foundation.kernel.local_moves import neighborhoods
from vamos.foundation.problem.incremental import default_neighborhood

from .base import _ConfigBuilderState, _InitializerBuilder, _SerializableConfig, _validate_operators

ILSImprovement = Literal["first", "best"]
ILSAcceptance = Literal["better", "random_walk"]

#: The perturbations: the encodings each one takes and its default strength, ``None`` when it has no strength.
ILS_PERTURBATIONS: dict[str, tuple[tuple[str, ...], int | None]] = {
    "double_bridge": (("permutation",), None),
    "swap": (("permutation",), 3),
    "bit_flip": (("binary",), 3),
}
#: The perturbation of each neighbourhood when the configuration gives none.
_PERTURBATION_FOR = {"two_opt": "double_bridge", "swap": "swap", "insertion": "swap", "bit_flip": "bit_flip"}


@dataclass(frozen=True)
class ILSConfig(_SerializableConfig):
    """Configuration of iterated local search for one objective (Lourenço, Martin and Stützle, 2003).

    ILS follows one solution, so there is no ``pop_size``. Each iteration changes the current local optimum with
    ``perturbation``, descends from there over the moves of ``neighborhood`` and keeps the new local optimum or goes
    back, as ``acceptance`` says.

    - ``neighborhood``: ``"two_opt"``, ``"swap"`` or ``"insertion"`` for permutations; ``"bit_flip"`` for binary variables.
      ``None`` takes the moves that fit the problem (see :meth:`for_problem`). 2-opt is for closed tours: it never
      changes the first item, which matters in an assignment or a sequence.
    - ``improvement``: ``"first"`` makes a move as soon as it improves; ``"best"`` evaluates the whole neighbourhood
      and makes its best move.
    - ``perturbation``: ``("double_bridge", {})`` cuts four random edges of the closed tour and joins its parts A, B, C and
      D as A, D, C, B (Martin, Otto and Felten, 1991); ``("swap", {"strength": k})`` exchanges two random positions ``k``
      times; ``("bit_flip", {"strength": k})`` changes ``k`` different bits. ``None`` takes the double bridge with
      ``"two_opt"``, ``"swap"`` with the other moves of permutations and ``"bit_flip"`` for binary variables.
    - ``acceptance``: ``"better"`` keeps the new local optimum when it is better; ``"random_walk"`` always does.

    For a tour, the defaults are the ILS that Lourenço et al. describe for the travelling salesman problem, with 2-opt
    instead of their 3-opt.

    Development after 1.6.0: new.
    """

    neighborhood: str | None = None
    improvement: ILSImprovement = "first"
    perturbation: tuple[str, dict[str, Any]] | None = None
    acceptance: ILSAcceptance = "better"
    initializer: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        super().__post_init__()
        _check_name("improvement", self.improvement, get_args(ILSImprovement))
        _check_name("acceptance", self.acceptance, get_args(ILSAcceptance))
        if self.neighborhood is not None:
            _check_name("neighborhood", self.neighborhood, tuple(neighborhoods()))
            if self.perturbation is None:
                object.__setattr__(self, "perturbation", (_PERTURBATION_FOR[self.neighborhood], {}))
        if self.perturbation is None:
            return
        object.__setattr__(self, "perturbation", _perturbation(self.perturbation))
        if self.neighborhood is None:
            return
        moves, change = neighborhoods()[self.neighborhood].encodings, ILS_PERTURBATIONS[self.perturbation[0]][0]
        if not set(moves) & set(change):
            raise ConfigurationError(
                f"ILS's neighborhood '{self.neighborhood}' moves {' or '.join(moves)} solutions and its perturbation "
                f"'{self.perturbation[0]}' changes {' or '.join(change)} ones."
            )

    @classmethod
    def default(cls, encoding: EncodingLike | None = None) -> ILSConfig:
        """The moves and the perturbation that fit the problem, the default; ``bit_flip`` for binary variables."""
        if normalize_encoding(encoding, default="permutation") == "binary":
            return cls(neighborhood="bit_flip", perturbation=("bit_flip", {}))
        return cls()

    def for_problem(self, problem: Any) -> ILSConfig:
        """This configuration with the neighbourhood and the perturbation that it leaves to the problem.

        The neighbourhood is ``"bit_flip"`` for binary variables. For a permutation, it is the one whose moves the problem
        evaluates from what they change, 2-opt for the tours of VAMOS, or ``"swap"`` when there is none.
        """
        return self if self.neighborhood is not None else replace(self, neighborhood=default_neighborhood(problem))

    @classmethod
    def builder(cls) -> _ILSConfigBuilder:
        return _ILSConfigBuilder()


def _check_name(field: str, value: object, options: tuple[str, ...]) -> None:
    if value not in options:
        raise ConfigurationError(f"ILS's {field} must be one of {', '.join(options)}; got {value!r}.{did_you_mean(value, options)}")


def _perturbation(value: object) -> tuple[str, dict[str, Any]]:
    """The perturbation with its strength written out, when it has one."""
    if not (isinstance(value, tuple) and len(value) == 2 and isinstance(value[1], dict)):
        raise ConfigurationError(f"ILS's perturbation must be a pair (name, parameters); got {value!r}.")
    name, params = value
    _check_name("perturbation", name, tuple(ILS_PERTURBATIONS))
    default = ILS_PERTURBATIONS[name][1]
    accepted = {} if default is None else {"strength": default}
    unknown = sorted(str(key) for key in params if key not in accepted)
    if unknown:
        raise ConfigurationError(f"ILS's perturbation '{name}' does not take {', '.join(unknown)}.")
    strength = params.get("strength", default)
    if strength is not None and (isinstance(strength, bool) or not isinstance(strength, int) or strength < 1):
        raise ConfigurationError(f"The strength of ILS's perturbation '{name}' must be a positive integer; got {strength!r}.")
    return name, {**accepted, **params}


class _ILSConfigBuilder(_ConfigBuilderState, _InitializerBuilder):
    """Fluent builder for ILS configurations.

    Example:
        cfg = ILSConfig.builder().neighborhood("two_opt").perturbation("double_bridge").acceptance("better").build()
    """

    def neighborhood(self, name: str | None) -> Self:
        """The moves of the local search; by default, those that fit the problem."""
        self._cfg["neighborhood"] = name
        return self

    def improvement(self, rule: ILSImprovement) -> Self:
        """Which improving move the local search makes: the ``"first"`` one, by default, or the ``"best"``."""
        self._cfg["improvement"] = rule
        return self

    def perturbation(self, name: str, **params: Any) -> Self:
        """How an iteration changes the current local optimum; by default, the change that goes with the moves."""
        self._cfg["perturbation"] = (name, params)
        return self

    def acceptance(self, rule: ILSAcceptance) -> Self:
        """When the new local optimum replaces the current one; ``"better"`` by default."""
        self._cfg["acceptance"] = rule
        return self

    def build(self) -> ILSConfig:
        _validate_operators(self._cfg)
        return ILSConfig(**self._cfg)


__all__ = ["ILSAcceptance", "ILSConfig", "ILSImprovement", "ILS_PERTURBATIONS"]
