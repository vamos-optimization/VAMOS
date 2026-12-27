"""VNS configuration."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Self, get_args

from vamos.foundation.encoding import EncodingLike, normalize_encoding
from vamos.foundation.exceptions import ConfigurationError

from .base import _ConfigBuilderState, _InitializerBuilder, _SerializableConfig, _validate_operators
from .trajectory import Improvement, check_name, check_neighborhood, check_same_encoding

#: The shakings: the encodings each one takes and its smallest size.
VNS_SHAKINGS: dict[str, tuple[tuple[str, ...], int]] = {
    "k_opt": (("permutation",), 2),
    "swap": (("permutation",), 1),
    "insertion": (("permutation",), 1),
    "bit_flip": (("binary",), 1),
}


@dataclass(frozen=True)
class VNSConfig(_SerializableConfig):
    """Configuration of the basic variable neighbourhood search for one objective (Mladenović and Hansen, 1997).

    VNS follows one solution, so there is no ``pop_size``. Each iteration takes a random solution of the ``k``-th
    neighbourhood of the current local optimum (``shaking``) and descends from there over the moves of
    ``neighborhood``. A better local optimum becomes the current one and takes ``k`` back to ``k_min``; otherwise ``k``
    grows by ``k_step``, and after ``k_max`` it starts again at ``k_min``.

    - ``neighborhood``: ``"two_opt"``, ``"swap"`` or ``"insertion"`` for permutations; ``"bit_flip"`` for binary variables.
    - ``improvement``: ``"best"`` evaluates the whole neighbourhood and makes its best move; ``"first"`` makes a move as
      soon as it improves.
    - ``shaking``: ``"k_opt"`` replaces ``k`` edges of the closed tour; ``"swap"`` exchanges two random positions and
      ``"insertion"`` moves a random item, ``k`` times; ``"bit_flip"`` changes ``k`` different bits.
    - ``k_min``: the first ``k``; 2 for ``"k_opt"`` and 1 for the others when it is not given.
    - ``k_max``: the last ``k``; the number of variables when it is ``None``.
    - ``k_step``: how much ``k`` grows.

    The defaults are the VNS that Hansen and Mladenović (2001) use for the travelling salesman problem, VNS-1. A smaller
    ``k_max``, such as 10 for 100 cities, usually gives shorter tours.

    Development after 1.6.0: new.
    """

    neighborhood: str = "two_opt"
    improvement: Improvement = "best"
    shaking: str = "k_opt"
    k_min: int | None = None
    k_max: int | None = None
    k_step: int = 1
    initializer: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        super().__post_init__()
        check_neighborhood("VNS", "neighborhood", self.neighborhood)
        check_name("VNS", "improvement", self.improvement, get_args(Improvement))
        check_name("VNS", "shaking", self.shaking, tuple(VNS_SHAKINGS))
        encodings, smallest = VNS_SHAKINGS[self.shaking]
        check_same_encoding("VNS", self.neighborhood, "shaking", self.shaking, encodings)
        if self.k_min is None:
            object.__setattr__(self, "k_min", smallest)
        _check_size("k_min", self.k_min, smallest, f" for the shaking '{self.shaking}'")
        if self.k_max is not None:
            assert self.k_min is not None
            _check_size("k_max", self.k_max, self.k_min, ", its k_min")
        _check_size("k_step", self.k_step, 1)

    @classmethod
    def default(cls, encoding: EncodingLike | None = None) -> VNSConfig:
        """2-opt and ``k_opt`` for permutations, the default; ``bit_flip`` moves and shaking for binary variables."""
        if normalize_encoding(encoding, default="permutation") == "binary":
            return cls(neighborhood="bit_flip", shaking="bit_flip")
        return cls()

    @classmethod
    def builder(cls) -> _VNSConfigBuilder:
        return _VNSConfigBuilder()


def _check_size(field: str, value: object, smallest: int, why: str = "") -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < smallest:
        raise ConfigurationError(f"VNS's {field} must be an integer of at least {smallest}{why}; got {value!r}.")


class _VNSConfigBuilder(_ConfigBuilderState, _InitializerBuilder):
    """Fluent builder for VNS configurations.

    Example:
        cfg = VNSConfig.builder().neighborhood("two_opt").shaking("k_opt").k_max(30).build()
    """

    def neighborhood(self, name: str) -> Self:
        """The moves of the local search; ``"two_opt"`` by default."""
        self._cfg["neighborhood"] = name
        return self

    def improvement(self, rule: Improvement) -> Self:
        """Which improving move the local search makes: the ``"best"`` one, by default, or the ``"first"``."""
        self._cfg["improvement"] = rule
        return self

    def shaking(self, name: str) -> Self:
        """How an iteration takes a random solution at distance ``k``; ``"k_opt"`` by default."""
        self._cfg["shaking"] = name
        return self

    def k_min(self, size: int) -> Self:
        """The first ``k``, to which an improvement returns; by default, the smallest of the shaking."""
        self._cfg["k_min"] = size
        return self

    def k_max(self, size: int | None) -> Self:
        """The last ``k``; ``None``, the default, is the number of variables."""
        self._cfg["k_max"] = size
        return self

    def k_step(self, size: int) -> Self:
        """How much ``k`` grows after an iteration without improvement; 1 by default."""
        self._cfg["k_step"] = size
        return self

    def build(self) -> VNSConfig:
        _validate_operators(self._cfg)
        return VNSConfig(**self._cfg)


__all__ = ["VNSConfig", "VNS_SHAKINGS"]
