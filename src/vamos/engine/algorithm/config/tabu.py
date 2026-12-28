"""Tabu search configuration."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Self

from vamos.foundation.encoding import EncodingLike, normalize_encoding
from vamos.foundation.exceptions import ConfigurationError
from vamos.foundation.problem.incremental import default_neighborhood

from .base import _ConfigBuilderState, _InitializerBuilder, _SerializableConfig, _validate_operators
from .trajectory import check_neighborhood


@dataclass(frozen=True)
class TabuConfig(_SerializableConfig):
    """Configuration of tabu search for one objective (Glover, 1989; Taillard, 1991).

    Tabu search follows one solution, so there is no ``pop_size``. Each iteration evaluates the whole neighbourhood and
    makes the best move that is not tabu, even when it worsens the solution.

    - ``neighborhood``: ``"two_opt"``, ``"swap"`` or ``"insertion"`` for permutations; ``"bit_flip"`` for binary variables.
      ``None`` takes the moves that fit the problem (see :meth:`for_problem`). 2-opt is for closed tours: it never
      changes the first item, which matters in an assignment or a sequence.
    - ``tenure_min`` and ``tenure_max``: how many moves a change stays forbidden, a random integer between the two that is
      drawn again every ``2 * tenure_max`` moves. Give both or neither. By default, for ``n`` variables, 0.9 ``n`` to
      1.1 ``n`` for ``"swap"`` and ``"insertion"`` (Taillard), ``n / 4`` to ``n`` for ``"two_opt"`` and 5 to 12 for
      ``"bit_flip"`` (Glover).
    - ``aspiration_age``: Taillard's second aspiration. A move that puts both items where they have not been for this many
      moves is made before the others, whatever its objective; ``None`` does without it.

    Development after 1.6.0: new.
    """

    neighborhood: str | None = None
    tenure_min: int | None = None
    tenure_max: int | None = None
    aspiration_age: int | None = None
    initializer: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.neighborhood is not None:
            check_neighborhood("Tabu search", "neighborhood", self.neighborhood)
        if (self.tenure_min is None) != (self.tenure_max is None):
            raise ConfigurationError("Tabu search needs both tenure_min and tenure_max, or neither.")
        for name, smallest in (("tenure_min", 0), ("tenure_max", self.tenure_min), ("aspiration_age", 1)):
            value = getattr(self, name)
            if value is None or smallest is None:
                continue
            if isinstance(value, bool) or not isinstance(value, int) or value < smallest:
                raise ConfigurationError(f"Tabu search's {name} must be an integer of at least {smallest}; got {value!r}.")

    @classmethod
    def default(cls, encoding: EncodingLike | None = None) -> TabuConfig:
        """The moves that fit the problem, the default; ``bit_flip`` moves for binary variables."""
        return cls(neighborhood="bit_flip" if normalize_encoding(encoding, default="permutation") == "binary" else None)

    def for_problem(self, problem: Any) -> TabuConfig:
        """This configuration with the neighbourhood that it leaves to the problem.

        It is ``"bit_flip"`` for binary variables. For a permutation, it is the one whose moves the problem evaluates from
        what they change, 2-opt for the tours of VAMOS, or ``"swap"`` when there is none.
        """
        return self if self.neighborhood is not None else replace(self, neighborhood=default_neighborhood(problem))

    @classmethod
    def builder(cls) -> _TabuConfigBuilder:
        return _TabuConfigBuilder()


def default_tenures(neighborhood: str, n_var: int) -> tuple[int, int]:
    """The shortest and the longest tenure for ``n_var`` variables when the configuration does not give them."""
    if neighborhood == "two_opt":
        return max(1, n_var // 4), max(1, n_var)
    if neighborhood == "bit_flip":  # With as many moves forbidden as there are bits, no move would be left.
        return min(5, max(0, n_var - 1)), min(12, max(0, n_var - 1))
    return max(1, 9 * n_var // 10), max(1, -(-11 * n_var // 10))


class _TabuConfigBuilder(_ConfigBuilderState, _InitializerBuilder):
    """Fluent builder for tabu search configurations.

    Example:
        cfg = TabuConfig.builder().neighborhood("swap").tenure(18, 22).build()
    """

    def neighborhood(self, name: str | None) -> Self:
        """The moves; by default, those that fit the problem."""
        self._cfg["neighborhood"] = name
        return self

    def tenure(self, minimum: int, maximum: int) -> Self:
        """How many moves a change stays forbidden: a random integer between the two, both included."""
        self._cfg["tenure_min"], self._cfg["tenure_max"] = minimum, maximum
        return self

    def aspiration_age(self, moves: int | None) -> Self:
        """Make first the moves that put items where they have not been for this many moves; ``None`` by default."""
        self._cfg["aspiration_age"] = moves
        return self

    def build(self) -> TabuConfig:
        _validate_operators(self._cfg)
        return TabuConfig(**self._cfg)


__all__ = ["TabuConfig", "default_tenures"]
