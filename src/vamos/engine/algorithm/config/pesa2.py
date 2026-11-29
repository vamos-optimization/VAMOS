"""PESA-II configuration."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Self

from vamos.engine.archive import ExternalArchiveConfig
from vamos.foundation.encoding import EncodingLike, normalize_encoding
from vamos.foundation.exceptions import ConfigurationError

from .base import (
    DEFAULT_POP_SIZE,
    ConstraintModeStr,
    LiveCallbackMode,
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
    _ResultArchiveBuilder,
    _SerializableConfig,
    _validate_operators,
)
from .paes import PAES_DEFAULT_BISECTIONS, PAES_MAX_BISECTIONS
from .types import RepairConfigValue

#: The grid of both papers (Table 1): 32 x 32 hyperboxes, 5 bisections per objective, as PAES's and jMetal's.
PESA2_DEFAULT_BISECTIONS = PAES_DEFAULT_BISECTIONS
PESA2_MAX_BISECTIONS = PAES_MAX_BISECTIONS
#: The internal population (IP) of both papers (Table 1): 10 solutions.
PESA2_DEFAULT_INTERNAL_POPULATION_SIZE = 10
#: The crossover rate p_C of both papers (Table 1), the probability that a candidate is a crossover's child.
PESA2_CROSSOVER_PROB = 0.7


def _check_integer(name: str, value: object, low: int, high: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < low or (high is not None and value > high):
        bound = f"in [{low}, {high}]" if high is not None else f">= {low}"
        raise ConfigurationError(f"PESA-II's {name} must be an integer {bound}; got {value!r}.")
    return value


@dataclass(frozen=True)
class PESA2Config(_SerializableConfig):
    """Configuration of PESA-II, region-based selection in PESA (Corne, Jerram, Knowles and Oates, 2001; Corne, Knowles and Oates, 2000).

    PESA-II keeps an archive of non-dominated solutions, the external population, and an internal
    population of candidates: ``pop_size`` is the archive's size, the papers' ``P_E``, so the result
    holds at most ``pop_size`` solutions, and ``internal_population_size`` is the number of
    candidates each generation makes, ``P_I``. An adaptive grid bisects each objective's range over
    the archive ``bisections`` times, into ``2 ** bisections`` intervals (the papers' 32 x 32 grid),
    and region-based selection picks the parents by binary tournaments between the occupied
    hyperboxes. Each candidate is the first child of a ``crossover`` of selected parents, whose
    probability is the papers' crossover rate ``p_C``, mutated by ``mutation``.

    The defaults are those of both papers (Table 1): an archive of 100, an internal population of
    10, a grid of 5 bisections and the crossover rate ``p_C = 0.7``, the crossover's probability.
    Binary variables take the papers' uniform crossover and bit-flip mutation ``1/n``; real
    variables, SBX with distribution index 20 and polynomial mutation with probability ``1/n`` and
    index 20, jMetal's operators for PESA-II; integer, permutation and mixed variables, the
    operators of the shared encoding table, each crossover with probability 0.7.
    """

    pop_size: int
    crossover: tuple[str, dict[str, Any]]
    mutation: tuple[str, dict[str, Any]]
    internal_population_size: int = PESA2_DEFAULT_INTERNAL_POPULATION_SIZE
    bisections: int = PESA2_DEFAULT_BISECTIONS
    repair: RepairConfigValue = "auto"
    initializer: dict[str, Any] | None = None
    constraint_mode: ConstraintModeStr = "feasibility"
    result_mode: ResultMode | None = None
    external_archive: ExternalArchiveConfig | None = None
    live_callback_mode: LiveCallbackMode = "population"

    def __post_init__(self) -> None:
        super().__post_init__()
        _check_integer("pop_size", self.pop_size, 1)
        _check_integer("internal_population_size", self.internal_population_size, 1)
        _check_integer("bisections", self.bisections, 1, PESA2_MAX_BISECTIONS)

    @classmethod
    def default(cls, pop_size: int | None = None, n_var: int | None = None, encoding: EncodingLike | None = None) -> PESA2Config:
        """Create the default PESA-II configuration.

        ``pop_size=None`` means an archive of 100 solutions, with an internal population of 10 and
        5 bisections. Every crossover has the papers' probability 0.7. Real variables take SBX
        (distribution index 20) and polynomial mutation (probability ``1/n``, index 20); binary
        variables, the papers' uniform crossover and bit-flip mutation ``1/n``; integer, permutation
        and mixed variables, the operators of the shared encoding table.
        """
        mut_prob = 1.0 / n_var if n_var else 0.1
        real = (("sbx", {"eta": 20.0}), ("pm", {"prob": mut_prob, "eta": 20.0}))
        crossover, mutation = _encoding_operators(encoding, mut_prob, real=real)
        if normalize_encoding(encoding, default="real") == "binary":
            crossover = ("uniform", {})
        crossover = (crossover[0], {"prob": PESA2_CROSSOVER_PROB, **{k: v for k, v in crossover[1].items() if k != "prob"}})
        return (
            cls.builder()
            .pop_size(DEFAULT_POP_SIZE if pop_size is None else pop_size)
            .crossover(crossover[0], **crossover[1])
            .mutation(mutation[0], **mutation[1])
            .build()
        )

    @classmethod
    def builder(cls) -> _PESA2ConfigBuilder:
        return _PESA2ConfigBuilder()


class _PESA2ConfigBuilder(
    _ConfigBuilderState,
    _PopSizeBuilder,
    _CrossoverBuilder,
    _MutationBuilder,
    _RepairBuilder,
    _InitializerBuilder,
    _ConstraintModeBuilder,
    _ResultArchiveBuilder,
):
    """
    Fluent builder for PESA-II configs.

    Examples:
        cfg = PESA2Config.default(n_var=30)
        cfg = (
            PESA2Config.builder()
            .pop_size(100)
            .internal_population_size(10)
            .bisections(5)
            .crossover("sbx", prob=0.7, eta=20.0)
            .mutation("pm", prob="1/n", eta=20.0)
            .build()
        )
    """

    def internal_population_size(self, value: int) -> Self:
        """How many candidates each generation makes, the paper's internal population (IP); 10 by default."""
        self._cfg["internal_population_size"] = value
        return self

    def bisections(self, value: int) -> Self:
        """How many times the adaptive grid bisects each objective's range; 5 by default."""
        self._cfg["bisections"] = value
        return self

    def build(self) -> PESA2Config:
        _require_fields(self._cfg, ("pop_size", "crossover", "mutation"), "PESA-II")
        _validate_operators(self._cfg)
        return PESA2Config(
            pop_size=self._cfg["pop_size"],
            crossover=self._cfg["crossover"],
            mutation=self._cfg["mutation"],
            internal_population_size=self._cfg.get("internal_population_size", PESA2_DEFAULT_INTERNAL_POPULATION_SIZE),
            bisections=self._cfg.get("bisections", PESA2_DEFAULT_BISECTIONS),
            repair=self._cfg.get("repair", "auto"),
            initializer=self._cfg.get("initializer"),
            constraint_mode=self._cfg.get("constraint_mode", "feasibility"),
            result_mode=self._cfg.get("result_mode", "non_dominated"),
            external_archive=self._cfg.get("external_archive"),
            live_callback_mode=self._cfg.get("live_callback_mode", "population"),
        )


__all__ = [
    "PESA2Config",
    "PESA2_CROSSOVER_PROB",
    "PESA2_DEFAULT_BISECTIONS",
    "PESA2_DEFAULT_INTERNAL_POPULATION_SIZE",
    "PESA2_MAX_BISECTIONS",
]
