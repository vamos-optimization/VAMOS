"""DE configuration."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal, Self, get_args

from vamos.foundation.exceptions import ConfigurationError

from .base import (
    DEFAULT_POP_SIZE,
    ConstraintModeStr,
    ResultMode,
    _ConfigBuilderState,
    _ConstraintModeBuilder,
    _InitializerBuilder,
    _PopSizeBuilder,
    _RepairBuilder,
    _require_fields,
    _ResultModeBuilder,
    _SerializableConfig,
    _validate_operators,
)
from .types import RepairConfigValue
from .validation import did_you_mean

DEStrategy = Literal["rand/1/bin", "best/1/bin", "current-to-best/1/bin"]

#: The smallest population: DE/rand/1 draws three vectors different from each other and from the target.
DE_MIN_POP_SIZE = 4
DE_DEFAULT_CR = 0.9
DE_DEFAULT_F = 0.5


@dataclass(frozen=True)
class DEConfig(_SerializableConfig):
    """Configuration of differential evolution for one objective (Storn and Price; Zhang and Sanderson, 2009).

    ``pop_size`` is the paper's NP, at least 4; ``cr`` its crossover rate CR, in [0, 1]; ``f`` its scale factor F,
    positive. ``strategy`` names the vector that is perturbed and the crossover, in the usual notation:
    ``"rand/1/bin"``, ``"best/1/bin"`` or ``"current-to-best/1/bin"``. With ``repair="auto"``, a component of a trial
    vector outside its bounds goes halfway between the bound and the target vector, as in Zhang and Sanderson (2009);
    another repair for real variables can be named instead. The result is the best vector or, with
    ``result_mode="population"``, which ``optimize`` sets, the whole population.

    The defaults, NP = 100, CR = 0.9 and F = 0.5, are those that Zhang and Sanderson run on 30 variables; they take
    NP = 30 up to 10 variables and NP = 400 for 100.

    Development after 1.6.0: new.
    """

    pop_size: int
    cr: float = DE_DEFAULT_CR
    f: float = DE_DEFAULT_F
    strategy: DEStrategy = "rand/1/bin"
    repair: RepairConfigValue = "auto"
    initializer: dict[str, Any] | None = None
    constraint_mode: ConstraintModeStr = "feasibility"
    result_mode: ResultMode = "non_dominated"

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.pop_size < DE_MIN_POP_SIZE:
            raise ConfigurationError(f"DE's pop_size (NP) must be at least {DE_MIN_POP_SIZE}; got {self.pop_size!r}.")
        cr, f = _number("cr", self.cr), _number("f", self.f)
        if not 0.0 <= cr <= 1.0:
            raise ConfigurationError(f"DE's crossover rate cr must be in [0, 1]; got {self.cr!r}.")
        if not (math.isfinite(f) and f > 0.0):
            raise ConfigurationError(f"DE's scale factor f must be positive and finite; got {self.f!r}.")
        strategies = get_args(DEStrategy)
        if self.strategy not in strategies:
            hint = did_you_mean(self.strategy, strategies)
            raise ConfigurationError(f"DE's strategy must be one of {', '.join(strategies)}; got {self.strategy!r}.{hint}")
        object.__setattr__(self, "cr", cr)
        object.__setattr__(self, "f", f)

    @classmethod
    def default(cls, pop_size: int | None = None) -> DEConfig:
        """DE/rand/1/bin with NP = ``pop_size`` (100 when ``None``), CR = 0.9 and F = 0.5."""
        return cls.builder().pop_size(DEFAULT_POP_SIZE if pop_size is None else pop_size).build()

    @classmethod
    def builder(cls) -> _DEConfigBuilder:
        return _DEConfigBuilder()


def _number(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigurationError(f"DE's {name} must be a number; got {value!r}.")
    return float(value)


class _DEConfigBuilder(
    _ConfigBuilderState, _PopSizeBuilder, _RepairBuilder, _InitializerBuilder, _ConstraintModeBuilder, _ResultModeBuilder
):
    """Fluent builder for DE configurations.

    Example:
        cfg = DEConfig.builder().pop_size(100).cr(0.9).f(0.5).strategy("rand/1/bin").build()
    """

    def cr(self, value: float) -> Self:
        """The crossover rate CR, in [0, 1]; 0.9 by default."""
        self._cfg["cr"] = value
        return self

    def f(self, value: float) -> Self:
        """The scale factor F of the difference vector, positive; 0.5 by default."""
        self._cfg["f"] = value
        return self

    def strategy(self, value: DEStrategy) -> Self:
        """Which vector is perturbed and how it is crossed; ``"rand/1/bin"`` by default."""
        self._cfg["strategy"] = value
        return self

    def build(self) -> DEConfig:
        _require_fields(self._cfg, ("pop_size",), "DE")
        _validate_operators(self._cfg)
        return DEConfig(**self._cfg)


__all__ = ["DEConfig", "DEStrategy", "DE_MIN_POP_SIZE"]
