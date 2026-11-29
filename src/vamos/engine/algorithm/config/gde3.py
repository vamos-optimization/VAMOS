"""GDE3 configuration."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Self

from vamos.engine.archive import ExternalArchiveConfig
from vamos.foundation.exceptions import ConfigurationError

from .base import (
    DEFAULT_POP_SIZE,
    ConstraintModeStr,
    LiveCallbackMode,
    ResultMode,
    _ConfigBuilderState,
    _ConstraintModeBuilder,
    _InitializerBuilder,
    _PopSizeBuilder,
    _RepairBuilder,
    _require_fields,
    _ResultArchiveBuilder,
    _SerializableConfig,
    _validate_operators,
)
from .types import RepairConfigValue

#: The crossover rate CR of jMetal's GDE3 runner (``DifferentialEvolutionCrossover`` default too).
GDE3_DEFAULT_CR = 0.5
#: The scale factor F of jMetal's GDE3 runner (``DifferentialEvolutionCrossover`` default too).
GDE3_DEFAULT_F = 0.5
#: The smallest population: DE/rand/1/bin draws r1, r2 and r3 mutually different and different from i.
GDE3_MIN_POP_SIZE = 4


def _real(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigurationError(f"GDE3's {name} must be a real number; got {value!r}.")
    return float(value)


def check_gde3_settings(pop_size: object, cr: object, f: object) -> None:
    """Raise ``ConfigurationError`` unless ``pop_size >= 4``, ``cr`` is in [0, 1] and ``f`` is positive and finite."""
    if isinstance(pop_size, bool) or not isinstance(pop_size, int) or pop_size < GDE3_MIN_POP_SIZE:
        raise ConfigurationError(
            f"GDE3's pop_size (NP) must be an integer >= {GDE3_MIN_POP_SIZE}, as r1, r2 and r3 differ from each other "
            f"and from i; got {pop_size!r}."
        )
    rate = _real("cr", cr)
    if not (0.0 <= rate <= 1.0):
        raise ConfigurationError(f"GDE3's crossover rate cr must be in [0, 1]; got {cr!r}.")
    scale = _real("f", f)
    if not (math.isfinite(scale) and scale > 0.0):
        raise ConfigurationError(f"GDE3's scale factor f must be positive and finite; got {f!r}.")


@dataclass(frozen=True)
class GDE3Config(_SerializableConfig):
    """Configuration of GDE3, the third version of Generalized Differential Evolution (Kukkonen and Lampinen, 2005).

    GDE3 evolves a population of ``pop_size`` real vectors (the paper's NP, at least 4) with
    DE/rand/1/bin: the crossover rate ``cr`` (CR, in [0, 1]) and the scale factor ``f`` (F, positive)
    stay fixed during the run. Each trial vector competes with its target by weak
    constraint-domination, and a generation that keeps both is pruned back to ``pop_size`` by
    non-dominated sorting and crowding distance. GDE3 has no mutation operator; ``repair`` brings a
    trial vector's variables back into their bounds (``"auto"`` is clipping). The defaults are those
    of jMetal's GDE3 runner: NP = 100, CR = 0.5 and F = 0.5; the paper tunes CR and F per problem.
    """

    pop_size: int
    cr: float = GDE3_DEFAULT_CR
    f: float = GDE3_DEFAULT_F
    repair: RepairConfigValue = "auto"
    initializer: dict[str, Any] | None = None
    constraint_mode: ConstraintModeStr = "feasibility"
    result_mode: ResultMode | None = None
    external_archive: ExternalArchiveConfig | None = None
    live_callback_mode: LiveCallbackMode = "population"

    def __post_init__(self) -> None:
        super().__post_init__()
        check_gde3_settings(self.pop_size, self.cr, self.f)
        object.__setattr__(self, "cr", float(self.cr))
        object.__setattr__(self, "f", float(self.f))

    @classmethod
    def default(cls, pop_size: int | None = None) -> GDE3Config:
        """Create the default GDE3 configuration: jMetal's GDE3 runner.

        ``pop_size=None`` means NP = 100; CR = 0.5 and F = 0.5, and trial vectors are clipped to the bounds.
        """
        return cls.builder().pop_size(DEFAULT_POP_SIZE if pop_size is None else pop_size).build()

    @classmethod
    def builder(cls) -> _GDE3ConfigBuilder:
        return _GDE3ConfigBuilder()


class _GDE3ConfigBuilder(
    _ConfigBuilderState,
    _PopSizeBuilder,
    _RepairBuilder,
    _InitializerBuilder,
    _ConstraintModeBuilder,
    _ResultArchiveBuilder,
):
    """
    Fluent builder for GDE3 configs.

    Examples:
        cfg = GDE3Config.default()
        cfg = GDE3Config.builder().pop_size(100).cr(0.5).f(0.5).repair("clip").build()
    """

    def cr(self, value: float) -> Self:
        """The crossover rate CR of DE/rand/1/bin, in [0, 1]; 0.5 by default."""
        self._cfg["cr"] = value
        return self

    def f(self, value: float) -> Self:
        """The scale factor F of the difference vector, positive; 0.5 by default."""
        self._cfg["f"] = value
        return self

    def build(self) -> GDE3Config:
        _require_fields(self._cfg, ("pop_size",), "GDE3")
        _validate_operators(self._cfg)
        return GDE3Config(
            pop_size=self._cfg["pop_size"],
            cr=self._cfg.get("cr", GDE3_DEFAULT_CR),
            f=self._cfg.get("f", GDE3_DEFAULT_F),
            repair=self._cfg.get("repair", "auto"),
            initializer=self._cfg.get("initializer"),
            constraint_mode=self._cfg.get("constraint_mode", "feasibility"),
            result_mode=self._cfg.get("result_mode", "non_dominated"),
            external_archive=self._cfg.get("external_archive"),
            live_callback_mode=self._cfg.get("live_callback_mode", "population"),
        )


__all__ = ["GDE3Config", "GDE3_DEFAULT_CR", "GDE3_DEFAULT_F", "GDE3_MIN_POP_SIZE", "check_gde3_settings"]
