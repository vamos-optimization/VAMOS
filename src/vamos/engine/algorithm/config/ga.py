"""GA configuration."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, Self, get_args

from vamos.foundation.checks import did_you_mean
from vamos.foundation.encoding import EncodingLike
from vamos.foundation.exceptions import ConfigurationError

from .base import (
    DEFAULT_POP_SIZE,
    ConstraintModeStr,
    ResultMode,
    _ConfigBuilderState,
    _ConstraintModeBuilder,
    _CrossoverBuilder,
    _encoding_operators,
    _InitializerBuilder,
    _MutationBuilder,
    _PopSizeBuilder,
    _RepairBuilder,
    _require_fields,
    _ResultModeBuilder,
    _SelectionBuilder,
    _SerializableConfig,
    _validate_operators,
)
from .types import RepairConfigValue

#: Which solutions a generation keeps: the best of parents and children, or the children in the place of the worst parents.
GAReplacement = Literal["plus", "generational"]

#: The selections of a GA and their options.
_SELECTION_OPTIONS: dict[str, tuple[str, ...]] = {"tournament": ("size",), "random": ()}


@dataclass(frozen=True)
class GAConfig(_SerializableConfig):
    """Configuration of GA, a genetic algorithm for one objective with the operators of VAMOS for every encoding.

    Each generation selects parents with ``selection``, ``"tournament"`` (of ``size`` 2) or ``"random"``, makes ``offspring_size`` children (``pop_size`` when ``None``) with
    ``crossover``, ``mutation`` and ``repair``, and evaluates them as one batch. ``replacement`` says which solutions stay:

    * ``"plus"``, the default: the ``pop_size`` best of parents and children. It takes no ``elites``: the best always stay.
    * ``"generational"``: the children take the place of the worst parents, whether they are better or not. The ``elites``
      best parents always stay, 1 when ``None``; when there are more children than places, the best children enter.

    ``offspring_size=1`` makes a steady-state GA with either of them. Solutions compare with the feasibility rule of Deb
    (2000), in the selection too. The result is the best solution or, with ``result_mode="population"``, the last population.

    Development after 1.6.0: new.
    """

    pop_size: int
    crossover: tuple[str, dict[str, Any]]
    mutation: tuple[str, dict[str, Any]]
    selection: tuple[str, dict[str, Any]] = ("tournament", {"size": 2})
    offspring_size: int | None = None
    replacement: GAReplacement = "plus"
    elites: int | None = None
    repair: RepairConfigValue = "auto"
    initializer: dict[str, Any] | None = None
    constraint_mode: ConstraintModeStr = "feasibility"
    result_mode: ResultMode = "non_dominated"

    def __post_init__(self) -> None:
        super().__post_init__()
        self._check_selection()
        choices = get_args(GAReplacement)
        if self.replacement not in choices:
            hint = did_you_mean(self.replacement, choices)
            raise ConfigurationError(f"GA's replacement must be one of {', '.join(choices)}; got {self.replacement!r}.{hint}")
        if self.elites is None:
            return
        if self.replacement != "generational":
            raise ConfigurationError(
                f"GA's elites belong to the generational replacement; got elites={self.elites!r} with replacement={self.replacement!r}.",
                suggestion='Leave elites out: "plus" always keeps the best solutions.',
            )
        if isinstance(self.elites, bool) or not isinstance(self.elites, int) or self.elites < 0:
            raise ConfigurationError(f"GA's elites must be an integer >= 0; got {self.elites!r}.")
        if self.elites >= self.pop_size:
            raise ConfigurationError(
                f"GA's elites must be fewer than pop_size, so that a child can enter; got {self.elites} with pop_size={self.pop_size}."
            )

    def _check_selection(self) -> None:
        name, options = self.selection
        if name not in _SELECTION_OPTIONS:
            hint = did_you_mean(name, tuple(_SELECTION_OPTIONS))
            raise ConfigurationError(f"GA's selection must be one of {', '.join(_SELECTION_OPTIONS)}; got {name!r}.{hint}")
        unexpected = sorted(set(options) - set(_SELECTION_OPTIONS[name]))
        if unexpected:
            raise ConfigurationError(f"Unsupported options of GA's {name} selection: {', '.join(unexpected)}.")

    @classmethod
    def default(cls, pop_size: int | None = None, n_var: int | None = None, encoding: EncodingLike | None = None) -> GAConfig:
        """A GA of ``pop_size`` solutions, 100 when ``None``, with binary tournaments and the usual operators of the encoding.

        Real and integer variables take SBX (probability 0.9, distribution index 20) and polynomial mutation (probability
        ``1/n``, index 20, and a step of at least 1 for integers); binary ones, uniform crossover (0.9) and bit-flip
        mutation (``1/n``); permutations, order crossover and swap mutation (0.1); mixed variables, the operator of each
        type. ``1/n`` is 0.1 without ``n_var``.
        """
        mut_prob = 1.0 / n_var if n_var else 0.1
        real = (("sbx", {"prob": 0.9, "eta": 20.0}), ("pm", {"prob": mut_prob, "eta": 20.0}))
        crossover, mutation = _encoding_operators(encoding, mut_prob, real=real)
        return (
            cls.builder()
            .pop_size(DEFAULT_POP_SIZE if pop_size is None else pop_size)
            .crossover(crossover[0], **crossover[1])
            .mutation(mutation[0], **mutation[1])
            .build()
        )

    @classmethod
    def builder(cls) -> _GAConfigBuilder:
        return _GAConfigBuilder()


class _GAConfigBuilder(
    _ConfigBuilderState,
    _PopSizeBuilder,
    _CrossoverBuilder,
    _MutationBuilder,
    _SelectionBuilder,
    _RepairBuilder,
    _InitializerBuilder,
    _ConstraintModeBuilder,
    _ResultModeBuilder,
):
    """Fluent builder for GA configurations.

    Example:
        cfg = (
            GAConfig.builder()
            .pop_size(100)
            .crossover("sbx", prob=0.9, eta=20.0)
            .mutation("pm", prob="1/n", eta=20.0)
            .selection("tournament", size=2)
            .replacement("plus")
            .build()
        )
    """

    def offspring_size(self, value: int | None) -> Self:
        """The children of each generation; ``pop_size`` by default. 1 makes a steady-state GA."""
        self._cfg["offspring_size"] = value
        return self

    def replacement(self, value: GAReplacement) -> Self:
        """``"plus"``, by default, keeps the best of parents and children; ``"generational"`` puts the children in the place of the worst parents."""
        self._cfg["replacement"] = value
        return self

    def elites(self, value: int | None) -> Self:
        """How many of the best parents always stay in the generational replacement; 1 by default."""
        self._cfg["elites"] = value
        return self

    def build(self) -> GAConfig:
        _require_fields(self._cfg, ("pop_size", "crossover", "mutation"), "GA")
        _validate_operators(self._cfg)
        return GAConfig(**self._cfg)


__all__ = ["GAConfig", "GAReplacement"]
