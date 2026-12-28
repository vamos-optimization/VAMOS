"""CRO configuration."""

from __future__ import annotations

import math
from dataclasses import dataclass
from numbers import Integral, Real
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
    _SerializableConfig,
    _validate_operators,
)
from .types import RepairConfigValue

#: How the probability of depredation goes with the evaluations: from 0 up to its value, or always its value.
DepredationSchedule = Literal["linear", "constant"]

#: The share of the squares of a reef that starts with a coral: the value of the paper's experiments. It also proposes a
#: rate of 0.4 between free and occupied squares, which is the same share.
REEF_OCCUPANCY = 0.7


def initial_corals(occupancy: float, squares: int) -> int:
    """How many corals a reef starts with: the nearest integer to that share of its squares, and at least one."""
    return max(math.floor(occupancy * squares + 0.5), 1)


@dataclass(frozen=True)
class CROConfig(_SerializableConfig):
    """Configuration of CRO, coral reefs optimization (Salcedo-Sanz et al., 2014), for one objective and every encoding.

    ``pop_size`` is the number of squares of the reef, the N x M of the paper, and ``occupancy`` the share of them that
    starts with a coral. In each step:

    * ``spawning_fraction`` (the paper's Fb) of the corals, drawn at random, pair up, and each couple gives one larva by
      ``crossover``; each of the other corals gives one by ``mutation``;
    * each larva tries up to ``attempts`` (kappa) random squares and settles in the first one that is empty or whose coral is worse;
    * the best ``budding_fraction`` (Fa) of the corals copy themselves, and the copies settle by the same rule. They take
      no evaluation;
    * with ``depredation_probability`` (Pd), the worst ``depredation_fraction`` (Fd) of the corals die. With
      ``depredation_schedule="linear"`` the probability goes from 0 at the start of the budget to this value at the end;
      ``"constant"`` keeps it.

    Solutions compare with the feasibility rule of Deb (2000). The result is the best coral or, with
    ``result_mode="population"``, the whole reef.

    Development after 1.6.0: new.
    """

    pop_size: int
    crossover: tuple[str, dict[str, Any]]
    mutation: tuple[str, dict[str, Any]]
    occupancy: float = REEF_OCCUPANCY
    spawning_fraction: float = 0.9
    attempts: int = 3
    budding_fraction: float = 0.1
    depredation_fraction: float = 0.1
    depredation_probability: float = 0.1
    depredation_schedule: DepredationSchedule = "linear"
    repair: RepairConfigValue = "auto"
    initializer: dict[str, Any] | None = None
    constraint_mode: ConstraintModeStr = "feasibility"
    result_mode: ResultMode = "non_dominated"

    def __post_init__(self) -> None:
        super().__post_init__()
        _check_reef_fields(self, "CRO")

    @classmethod
    def default(cls, pop_size: int | None = None, n_var: int | None = None, encoding: EncodingLike | None = None) -> CROConfig:
        """CRO on a reef of ``pop_size`` squares, 100 when ``None``, with the parameters of the paper.

        Real variables take the Laplace crossover (location 0, scale 0.5) and polynomial mutation (probability ``1/n``,
        index 20); integer ones, SBX and polynomial mutation with a step of at least 1; binary ones, uniform crossover and
        bit-flip mutation (``1/n``); permutations, order crossover and swap mutation; mixed variables, the operator of each
        type. Every couple crosses and every permutation on its own swaps. ``1/n`` is 0.1 without ``n_var``.
        """
        mut_prob = 1.0 / n_var if n_var else 0.1
        crossover, mutation = reef_operators(encoding, mut_prob)
        return (
            cls.builder()
            .pop_size(DEFAULT_POP_SIZE if pop_size is None else pop_size)
            .crossover(crossover[0], **crossover[1])
            .mutation(mutation[0], **mutation[1])
            .build()
        )

    @classmethod
    def builder(cls) -> _CROConfigBuilder:
        return _CROConfigBuilder()


def reef_operators(encoding: str | None, mut_prob: float) -> tuple[tuple[str, dict[str, Any]], tuple[str, dict[str, Any]]]:
    """The default crossover and mutation of a reef: those of the encoding, applied to every larva.

    A larva comes from the crossover or from the mutation, never from both, so a crossover that is not applied, or a
    swap that is not made, would only evaluate a coral again. For the same reason, the crossover of real variables is
    Laplace's, which reaches farther from the parents than the SBX of the other algorithms: the paper does not give one,
    and docs/algorithms/cro.md has the comparison that chose it.
    """
    real = (("laplace", {"prob": 1.0, "a": 0.0, "b": 0.5}), ("pm", {"prob": mut_prob, "eta": 20.0}))
    crossover, mutation = _encoding_operators(encoding, mut_prob, real=real)
    crossover = (crossover[0], {**crossover[1], "prob": 1.0})
    if mutation[0] == "swap":
        mutation = ("swap", {**mutation[1], "prob": 1.0})
    return crossover, mutation


def _check_reef_fields(config: Any, label: str) -> None:
    """Check the fields of a reef."""
    for name in ("spawning_fraction", "budding_fraction", "depredation_fraction", "depredation_probability"):
        object.__setattr__(config, name, _fraction(label, name, getattr(config, name)))
    occupancy = _fraction(label, "occupancy", config.occupancy)
    if occupancy == 0.0:
        raise ConfigurationError(f"{label}'s occupancy must be in (0, 1]; got {config.occupancy!r}, which leaves the reef empty.")
    object.__setattr__(config, "occupancy", occupancy)
    attempts = config.attempts
    if isinstance(attempts, bool) or not isinstance(attempts, Integral) or int(attempts) < 1:
        raise ConfigurationError(f"{label}'s attempts must be an integer >= 1; got {attempts!r}.")
    object.__setattr__(config, "attempts", int(attempts))
    if config.budding_fraction + config.depredation_fraction > 1.0:
        raise ConfigurationError(
            f"{label}'s budding_fraction and depredation_fraction cannot add up to more than 1, so that no coral both copies "
            f"itself and dies; got {config.budding_fraction} and {config.depredation_fraction}."
        )
    choices = get_args(DepredationSchedule)
    if config.depredation_schedule not in choices:
        hint = did_you_mean(config.depredation_schedule, choices)
        raise ConfigurationError(
            f"{label}'s depredation_schedule must be one of {', '.join(choices)}; got {config.depredation_schedule!r}.{hint}"
        )


def _fraction(label: str, name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value) or not 0.0 <= float(value) <= 1.0:
        raise ConfigurationError(f"{label}'s {name} must be a number in [0, 1]; got {value!r}.")
    return float(value)


class _ReefBuilder(
    _ConfigBuilderState,
    _PopSizeBuilder,
    _RepairBuilder,
    _InitializerBuilder,
    _ConstraintModeBuilder,
    _ResultModeBuilder,
):
    """The builder methods of a reef."""

    def occupancy(self, value: float) -> Self:
        """The share of the squares that starts with a coral, in (0, 1]; 0.7 by default."""
        self._cfg["occupancy"] = value
        return self

    def spawning_fraction(self, value: float) -> Self:
        """The share of the corals that pair up in each step, the paper's Fb; the others give a larva on their own."""
        self._cfg["spawning_fraction"] = value
        return self

    def attempts(self, value: int) -> Self:
        """The squares that a larva may try, the paper's kappa; 3 by default."""
        self._cfg["attempts"] = value
        return self

    def budding_fraction(self, value: float) -> Self:
        """The share of the corals, the best ones, that copy themselves in each step, the paper's Fa; 0.1 by default."""
        self._cfg["budding_fraction"] = value
        return self

    def depredation_fraction(self, value: float) -> Self:
        """The share of the corals, the worst ones, that die in a depredation, the paper's Fd; 0.1 by default."""
        self._cfg["depredation_fraction"] = value
        return self

    def depredation_probability(self, value: float) -> Self:
        """The probability of a depredation at the end of each step, the paper's Pd; 0.1 by default."""
        self._cfg["depredation_probability"] = value
        return self

    def depredation_schedule(self, value: DepredationSchedule) -> Self:
        """``"linear"`` raises the probability of a depredation from 0 to its value along the budget; ``"constant"`` keeps it."""
        self._cfg["depredation_schedule"] = value
        return self


class _CROConfigBuilder(_ReefBuilder, _CrossoverBuilder, _MutationBuilder):
    """Fluent builder for CRO configurations.

    Example:
        cfg = (
            CROConfig.builder()
            .pop_size(100)
            .crossover("laplace", prob=1.0, a=0.0, b=0.5)
            .mutation("pm", prob="1/n", eta=20.0)
            .attempts(3)
            .build()
        )
    """

    def build(self) -> CROConfig:
        _require_fields(self._cfg, ("pop_size", "crossover", "mutation"), "CRO")
        _validate_operators(self._cfg)
        return CROConfig(**self._cfg)


__all__ = ["REEF_OCCUPANCY", "CROConfig", "DepredationSchedule", "initial_corals"]
