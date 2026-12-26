"""ILS configuration."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, Self, get_args

from vamos.foundation.encoding import EncodingLike, normalize_encoding
from vamos.foundation.exceptions import ConfigurationError
from vamos.foundation.kernel.local_moves import neighborhoods

from .base import _ConfigBuilderState, _InitializerBuilder, _SerializableConfig, _validate_operators
from .validation import did_you_mean

ILSImprovement = Literal["first", "best"]
ILSAcceptance = Literal["better", "random_walk"]

#: The perturbations: the encodings each one takes and its default strength, ``None`` when it has no strength.
ILS_PERTURBATIONS: dict[str, tuple[tuple[str, ...], int | None]] = {
    "double_bridge": (("permutation",), None),
    "swap": (("permutation",), 3),
    "bit_flip": (("binary",), 3),
}


@dataclass(frozen=True)
class ILSConfig(_SerializableConfig):
    """Configuration of iterated local search for one objective (Lourenço, Martin and Stützle, 2003).

    ILS follows one solution, so there is no ``pop_size``. Each iteration changes the current local optimum with
    ``perturbation``, descends from there over the moves of ``neighborhood`` and keeps the new local optimum or goes
    back, as ``acceptance`` says.

    - ``neighborhood``: ``"two_opt"``, ``"swap"`` or ``"insertion"`` for permutations; ``"bit_flip"`` for binary variables.
    - ``improvement``: ``"first"`` makes a move as soon as it improves; ``"best"`` evaluates the whole neighbourhood
      and makes its best move.
    - ``perturbation``: ``("double_bridge", {})`` cuts four random edges of the closed tour and joins its parts A, B, C and
      D as A, D, C, B (Martin, Otto and Felten, 1991); ``("swap", {"strength": k})`` exchanges two random positions ``k``
      times; ``("bit_flip", {"strength": k})`` changes ``k`` different bits.
    - ``acceptance``: ``"better"`` keeps the new local optimum when it is better; ``"random_walk"`` always does.

    The defaults are the ILS that Lourenço et al. describe for the travelling salesman problem, with 2-opt instead of
    their 3-opt.

    Development after 1.6.0: new.
    """

    neighborhood: str = "two_opt"
    improvement: ILSImprovement = "first"
    perturbation: tuple[str, dict[str, Any]] = ("double_bridge", {})
    acceptance: ILSAcceptance = "better"
    initializer: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        super().__post_init__()
        _check_name("neighborhood", self.neighborhood, tuple(neighborhoods()))
        _check_name("improvement", self.improvement, get_args(ILSImprovement))
        _check_name("acceptance", self.acceptance, get_args(ILSAcceptance))
        object.__setattr__(self, "perturbation", _perturbation(self.perturbation))
        moves, change = neighborhoods()[self.neighborhood].encodings, ILS_PERTURBATIONS[self.perturbation[0]][0]
        if not set(moves) & set(change):
            raise ConfigurationError(
                f"ILS's neighborhood '{self.neighborhood}' moves {' or '.join(moves)} solutions and its perturbation "
                f"'{self.perturbation[0]}' changes {' or '.join(change)} ones."
            )

    @classmethod
    def default(cls, encoding: EncodingLike | None = None) -> ILSConfig:
        """2-opt and the double bridge for permutations, the default; ``bit_flip`` moves and perturbation for binary variables."""
        if normalize_encoding(encoding, default="permutation") == "binary":
            return cls(neighborhood="bit_flip", perturbation=("bit_flip", {}))
        return cls()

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

    def neighborhood(self, name: str) -> Self:
        """The moves of the local search; ``"two_opt"`` by default."""
        self._cfg["neighborhood"] = name
        return self

    def improvement(self, rule: ILSImprovement) -> Self:
        """Which improving move the local search makes: the ``"first"`` one, by default, or the ``"best"``."""
        self._cfg["improvement"] = rule
        return self

    def perturbation(self, name: str, **params: Any) -> Self:
        """How an iteration changes the current local optimum; ``"double_bridge"`` by default."""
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
