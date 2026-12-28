"""CMA-ES configuration."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Self

from vamos.foundation.exceptions import ConfigurationError

from .base import (
    ConstraintModeStr,
    _ConfigBuilderState,
    _ConstraintModeBuilder,
    _InitializerBuilder,
    _PopSizeBuilder,
    _require_fields,
    _SerializableConfig,
    _validate_operators,
)

#: The smallest population: one solution to move to and another that is worse.
CMAES_MIN_POP_SIZE = 2


@dataclass(frozen=True)
class CMAESConfig(_SerializableConfig):
    """Configuration of CMA-ES with restarts, for one objective (Hansen, 2016; Auger and Hansen, 2005).

    ``pop_size`` is the papers' lambda, the solutions of a generation of the first start. ``sigma`` is the initial step
    size, as a fraction of the range of each variable. When the search converges or stalls, it starts again with a
    population ``restart_growth`` times larger; 1 keeps its size. The first start is at the point that the ``initializer``
    gives, random by default, and the others at random points. The other parameters are those of the paper's Table 1, which
    depend on ``pop_size`` and the number of variables.

    The defaults are a population of ``4 + floor(3 ln n)`` for ``n`` variables, ``sigma`` 0.3 (Hansen, 2016) and a growth
    of 2, IPOP-CMA-ES (Auger and Hansen, 2005, who take ``sigma`` 0.5).

    Development after 1.6.0: new.
    """

    pop_size: int
    sigma: float = 0.3
    restart_growth: float = 2.0
    initializer: dict[str, Any] | None = None
    constraint_mode: ConstraintModeStr = "feasibility"

    def __post_init__(self) -> None:
        super().__post_init__()
        if isinstance(self.pop_size, bool) or self.pop_size < CMAES_MIN_POP_SIZE:
            raise ConfigurationError(f"CMA-ES's pop_size (lambda) must be at least {CMAES_MIN_POP_SIZE}; got {self.pop_size!r}.")
        sigma, growth = _finite("sigma", self.sigma), _finite("restart_growth", self.restart_growth)
        if sigma <= 0.0:
            raise ConfigurationError(f"CMA-ES's sigma must be positive; got {self.sigma!r}.")
        if growth < 1.0:
            raise ConfigurationError(f"CMA-ES's restart_growth must be at least 1; got {self.restart_growth!r}.")
        object.__setattr__(self, "sigma", sigma)
        object.__setattr__(self, "restart_growth", growth)

    @classmethod
    def default(cls, pop_size: int | None = None, n_var: int | None = None) -> CMAESConfig:
        """CMA-ES with the papers' parameters. Without ``pop_size``, the population is ``4 + floor(3 ln n_var)``."""
        if pop_size is None:
            if n_var is None:
                raise ConfigurationError(
                    "CMA-ES's population depends on the number of variables.",
                    suggestion="Give CMAESConfig.default the n_var of the problem, or a pop_size.",
                )
            pop_size = 4 + math.floor(3 * math.log(max(1, int(n_var))))
        return cls.builder().pop_size(pop_size).build()

    @classmethod
    def builder(cls) -> _CMAESConfigBuilder:
        return _CMAESConfigBuilder()


def _finite(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ConfigurationError(f"CMA-ES's {name} must be a finite number; got {value!r}.")
    return float(value)


class _CMAESConfigBuilder(_ConfigBuilderState, _PopSizeBuilder, _InitializerBuilder, _ConstraintModeBuilder):
    """Fluent builder for CMA-ES configurations.

    Example:
        cfg = CMAESConfig.builder().pop_size(14).sigma(0.3).restart_growth(2.0).build()
    """

    def sigma(self, value: float) -> Self:
        """The initial step size, as a fraction of the range of each variable; 0.3 by default."""
        self._cfg["sigma"] = value
        return self

    def restart_growth(self, value: float) -> Self:
        """How many times larger the population of each restart is; 2 by default, and 1 keeps its size."""
        self._cfg["restart_growth"] = value
        return self

    def build(self) -> CMAESConfig:
        _require_fields(self._cfg, ("pop_size",), "CMA-ES")
        _validate_operators(self._cfg)
        return CMAESConfig(**self._cfg)


__all__ = ["CMAESConfig", "CMAES_MIN_POP_SIZE"]
