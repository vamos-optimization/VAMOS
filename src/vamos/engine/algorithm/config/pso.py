"""PSO configuration."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, Self, get_args

from vamos.foundation.checks import did_you_mean
from vamos.foundation.exceptions import ConfigurationError

from .base import (
    ConstraintModeStr,
    ResultMode,
    _ConfigBuilderState,
    _ConstraintModeBuilder,
    _InitializerBuilder,
    _PopSizeBuilder,
    _require_fields,
    _ResultModeBuilder,
    _SerializableConfig,
    _validate_operators,
)

#: The particles that a particle learns from: its two neighbours in a ring (lbest) or the whole swarm (gbest).
SwarmTopology = Literal["ring", "global"]

#: The smallest swarm: a particle and another one to learn from.
PSO_MIN_POP_SIZE = 2


@dataclass(frozen=True)
class PSOConfig(_SerializableConfig):
    """Configuration of PSO, particle swarm optimization, for one objective (Bratton and Kennedy, 2007).

    ``pop_size`` is the number of particles. ``topology`` says which ones attract a particle: ``"ring"``, its two
    neighbours, which is the standard, or ``"global"``, the whole swarm, which converges faster and stops earlier at local
    optima. ``c1`` and ``c2`` weight the attraction to the best position of the particle and to that of its neighbours; the
    constriction factor of Clerc and Kennedy (2002) comes from them, and needs ``c1 + c2 > 4``. ``vmax_fraction`` is the
    largest velocity, as a fraction of the range of each variable. The result is the best position of
    the swarm or, with ``result_mode="population"``, the best one of each particle.

    The defaults are those of the standard: 50 particles, the ring and ``c1 = c2 = 2.05``, whose constriction factor is
    0.72984. The limit of the velocity is half the range, which is the one that repeats the paper's results.

    Development after 1.6.0: new.
    """

    pop_size: int
    topology: SwarmTopology = "ring"
    c1: float = 2.05
    c2: float = 2.05
    vmax_fraction: float = 0.5
    initializer: dict[str, Any] | None = None
    constraint_mode: ConstraintModeStr = "feasibility"
    result_mode: ResultMode = "non_dominated"

    def __post_init__(self) -> None:
        super().__post_init__()
        if isinstance(self.pop_size, bool) or self.pop_size < PSO_MIN_POP_SIZE:
            raise ConfigurationError(f"PSO's pop_size must be at least {PSO_MIN_POP_SIZE}; got {self.pop_size!r}.")
        choices = get_args(SwarmTopology)
        if self.topology not in choices:
            hint = did_you_mean(self.topology, choices)
            raise ConfigurationError(f"PSO's topology must be one of {', '.join(choices)}; got {self.topology!r}.{hint}")
        c1, c2 = float(self.c1), float(self.c2)
        if c1 + c2 <= 4.0:
            raise ConfigurationError(
                f"PSO's c1 and c2 must add up to more than 4; got {self.c1!r} and {self.c2!r}.",
                suggestion="The constriction factor, which keeps the swarm from exploding, exists only above 4. The standard takes 2.05 twice.",
            )
        for name, value in (("c1", c1), ("c2", c2), ("vmax_fraction", float(self.vmax_fraction))):
            object.__setattr__(self, name, value)

    @classmethod
    def default(cls, pop_size: int | None = None) -> PSOConfig:
        """The standard PSO with ``pop_size`` particles, 50 when ``None``."""
        return cls.builder().pop_size(50 if pop_size is None else pop_size).build()

    @classmethod
    def builder(cls) -> _PSOConfigBuilder:
        return _PSOConfigBuilder()


class _PSOConfigBuilder(_ConfigBuilderState, _PopSizeBuilder, _InitializerBuilder, _ConstraintModeBuilder, _ResultModeBuilder):
    """Fluent builder for PSO configurations.

    Example:
        cfg = PSOConfig.builder().pop_size(50).topology("ring").c1(2.05).c2(2.05).vmax_fraction(0.5).build()
    """

    def topology(self, value: SwarmTopology) -> Self:
        """The particles that attract each one: its two neighbours in a ``"ring"``, by default, or the whole swarm, ``"global"``."""
        self._cfg["topology"] = value
        return self

    def c1(self, value: float) -> Self:
        """The attraction to the best position of the particle; 2.05 by default."""
        self._cfg["c1"] = value
        return self

    def c2(self, value: float) -> Self:
        """The attraction to the best position of its neighbours; 2.05 by default. ``c1 + c2`` must be more than 4."""
        self._cfg["c2"] = value
        return self

    def vmax_fraction(self, value: float) -> Self:
        """The largest velocity, as a fraction of the range of each variable; 0.5 by default."""
        self._cfg["vmax_fraction"] = value
        return self

    def build(self) -> PSOConfig:
        _require_fields(self._cfg, ("pop_size",), "PSO")
        _validate_operators(self._cfg)
        return PSOConfig(**self._cfg)


__all__ = ["PSOConfig", "PSO_MIN_POP_SIZE", "SwarmTopology"]
