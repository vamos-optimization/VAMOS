"""SHADE and L-SHADE configurations."""

from __future__ import annotations

import math
from dataclasses import dataclass
from numbers import Integral
from typing import Any, Literal, Self, get_args

from vamos.foundation.checks import did_you_mean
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

#: What a success puts in the archive: the target vector it replaces, or the trial vector that replaces it.
ArchivedVector = Literal["target", "trial"]

#: The smallest population that the current-to-pbest/1 strategy takes, by the L-SHADE paper.
SHADE_MIN_POP_SIZE = 4
#: L-SHADE's initial population is this many times the number of variables.
LSHADE_POP_SIZE_RATE = 18


@dataclass(frozen=True)
class SHADEConfig(_SerializableConfig):
    """Configuration of SHADE, success-history based adaptive differential evolution (Tanabe and Fukunaga, 2013).

    ``pop_size`` is the paper's N, at least 4, and ``memory_size`` its H, the slots of the memory of successful crossover
    rates and scale factors. The archive of replaced vectors holds ``archive_rate`` times the population; 0 leaves it out.
    With ``repair="auto"``, a component of a trial vector outside its bounds goes halfway between the bound and the target
    vector, as in the paper; another repair for real variables can be named instead. The result is the best vector or, with
    ``result_mode="population"``, the whole population.

    ``archive_stores`` is the vector that goes to the archive when a trial vector is better than its target: the
    ``"target"``, as the paper says, or the ``"trial"`` itself, as the authors' L-SHADE program does. The results that
    the paper publishes are those of ``"trial"``.

    The defaults are the paper's: N = 100, H = 100 and an archive of the size of the population.

    Development after 1.6.0: new.
    """

    pop_size: int
    memory_size: int = 100
    archive_rate: float = 1.0
    archive_stores: ArchivedVector = "target"
    repair: RepairConfigValue = "auto"
    initializer: dict[str, Any] | None = None
    constraint_mode: ConstraintModeStr = "feasibility"
    result_mode: ResultMode = "non_dominated"

    def __post_init__(self) -> None:
        super().__post_init__()
        _check_shared_fields(self, "SHADE")

    @classmethod
    def default(cls, pop_size: int | None = None) -> SHADEConfig:
        """SHADE with N = ``pop_size`` (100 when ``None``), H = 100 and an archive of N vectors."""
        return cls.builder().pop_size(DEFAULT_POP_SIZE if pop_size is None else pop_size).build()

    @classmethod
    def builder(cls) -> _SHADEConfigBuilder:
        return _SHADEConfigBuilder()


@dataclass(frozen=True)
class LSHADEConfig(_SerializableConfig):
    """Configuration of L-SHADE, SHADE with linear population size reduction (Tanabe and Fukunaga, 2014).

    ``pop_size`` is the initial population; it shrinks linearly with the evaluations to ``min_pop_size``, at least 4, at the
    end of the budget. With ``min_pop_size`` equal to ``pop_size`` it does not shrink, which is the paper's SHADE 1.1.
    ``p`` is the fraction of best vectors that the strategy draws from, in (0, 1], and ``memory_size`` the paper's H. The
    archive of replaced vectors holds ``archive_rate`` times the current population; 0 leaves it out.
    ``archive_stores``, ``repair`` and ``result_mode`` are those of :class:`SHADEConfig`.

    The defaults are the parameters that the paper tuned: an initial population of 18 times the number of variables,
    ``archive_rate`` 2.6, ``p`` 0.11 and H = 6.

    Development after 1.6.0: new.
    """

    pop_size: int
    min_pop_size: int = SHADE_MIN_POP_SIZE
    memory_size: int = 6
    archive_rate: float = 2.6
    archive_stores: ArchivedVector = "target"
    p: float = 0.11
    repair: RepairConfigValue = "auto"
    initializer: dict[str, Any] | None = None
    constraint_mode: ConstraintModeStr = "feasibility"
    result_mode: ResultMode = "non_dominated"

    def __post_init__(self) -> None:
        super().__post_init__()
        _check_shared_fields(self, "L-SHADE")
        _check_count("L-SHADE", "min_pop_size", self.min_pop_size, SHADE_MIN_POP_SIZE)
        if self.min_pop_size > self.pop_size:
            raise ConfigurationError(f"L-SHADE's min_pop_size ({self.min_pop_size}) cannot exceed its pop_size ({self.pop_size}).")
        p = _finite("L-SHADE", "p", self.p)
        if not 0.0 < p <= 1.0:
            raise ConfigurationError(f"L-SHADE's p must be in (0, 1]; got {self.p!r}.")
        object.__setattr__(self, "p", p)

    @classmethod
    def default(cls, pop_size: int | None = None, n_var: int | None = None) -> LSHADEConfig:
        """L-SHADE with the paper's parameters. Without ``pop_size``, the population starts at 18 times ``n_var``."""
        if pop_size is None:
            if n_var is None:
                raise ConfigurationError(
                    "L-SHADE's initial population depends on the number of variables.",
                    suggestion="Give LSHADEConfig.default the n_var of the problem, or a pop_size.",
                )
            pop_size = max(LSHADE_POP_SIZE_RATE * int(n_var), SHADE_MIN_POP_SIZE)
        return cls.builder().pop_size(pop_size).build()

    @classmethod
    def builder(cls) -> _LSHADEConfigBuilder:
        return _LSHADEConfigBuilder()


def _check_count(label: str, name: str, value: object, minimum: int) -> None:
    if isinstance(value, bool) or not isinstance(value, Integral) or int(value) < minimum:
        raise ConfigurationError(f"{label}'s {name} must be an integer of at least {minimum}; got {value!r}.")


def _finite(label: str, name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ConfigurationError(f"{label}'s {name} must be a finite number; got {value!r}.")
    return float(value)


def _check_shared_fields(config: SHADEConfig | LSHADEConfig, label: str) -> None:
    _check_count(label, "pop_size", config.pop_size, SHADE_MIN_POP_SIZE)
    _check_count(label, "memory_size", config.memory_size, 1)
    rate = _finite(label, "archive_rate", config.archive_rate)
    if rate < 0.0:
        raise ConfigurationError(f"{label}'s archive_rate cannot be negative; got {config.archive_rate!r}.")
    choices = get_args(ArchivedVector)
    if config.archive_stores not in choices:
        hint = did_you_mean(config.archive_stores, choices)
        raise ConfigurationError(f"{label}'s archive_stores must be one of {', '.join(choices)}; got {config.archive_stores!r}.{hint}")
    object.__setattr__(config, "archive_rate", rate)


class _HistoryBuilder(
    _ConfigBuilderState, _PopSizeBuilder, _RepairBuilder, _InitializerBuilder, _ConstraintModeBuilder, _ResultModeBuilder
):
    """The setters that both builders share."""

    def memory_size(self, value: int) -> Self:
        """The slots H of the memory of successful parameters."""
        self._cfg["memory_size"] = value
        return self

    def archive_rate(self, value: float) -> Self:
        """The size of the archive, as a multiple of the population; 0 leaves the archive out."""
        self._cfg["archive_rate"] = value
        return self

    def archive_stores(self, value: ArchivedVector) -> Self:
        """The vector that a success archives: the replaced ``"target"``, as in the papers, or the ``"trial"``, as in the authors' program."""
        self._cfg["archive_stores"] = value
        return self


class _SHADEConfigBuilder(_HistoryBuilder):
    """Fluent builder for SHADE configurations.

    Example:
        cfg = SHADEConfig.builder().pop_size(100).memory_size(100).archive_rate(1.0).build()
    """

    def build(self) -> SHADEConfig:
        _require_fields(self._cfg, ("pop_size",), "SHADE")
        _validate_operators(self._cfg)
        return SHADEConfig(**self._cfg)


class _LSHADEConfigBuilder(_HistoryBuilder):
    """Fluent builder for L-SHADE configurations.

    Example:
        cfg = LSHADEConfig.builder().pop_size(540).min_pop_size(4).memory_size(6).archive_rate(2.6).p(0.11).build()
    """

    def min_pop_size(self, value: int) -> Self:
        """The population at the end of the budget; 4 by default."""
        self._cfg["min_pop_size"] = value
        return self

    def p(self, value: float) -> Self:
        """The fraction of best vectors that the strategy draws from, in (0, 1]; 0.11 by default."""
        self._cfg["p"] = value
        return self

    def build(self) -> LSHADEConfig:
        _require_fields(self._cfg, ("pop_size",), "L-SHADE")
        _validate_operators(self._cfg)
        return LSHADEConfig(**self._cfg)


__all__ = ["LSHADEConfig", "LSHADE_POP_SIZE_RATE", "SHADEConfig", "SHADE_MIN_POP_SIZE"]
