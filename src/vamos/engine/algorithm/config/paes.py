"""PAES configuration."""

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
from .types import RepairConfigValue

#: The grid "recursively divide[s] the phenotype space five times" (Knowles and Corne, 1999); jMetal's default too.
PAES_DEFAULT_BISECTIONS = 5
#: The most bisections per objective: beyond that, the grid's intervals approach the precision of the values.
PAES_MAX_BISECTIONS = 30


def _check_integer(name: str, value: object, low: int, high: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < low or (high is not None and value > high):
        bound = f"in [{low}, {high}]" if high is not None else f">= {low}"
        raise ConfigurationError(f"PAES's {name} must be an integer {bound}; got {value!r}.")
    return value


@dataclass(frozen=True)
class PAESConfig(_SerializableConfig):
    """Configuration of (1+1)-PAES, the Pareto Archived Evolution Strategy (Knowles and Corne, 1999 and 2000).

    PAES keeps one current solution and an archive of non-dominated solutions: ``pop_size`` is the
    archive's size, the paper's ``refpop``, so the result holds at most ``pop_size`` solutions. The
    adaptive grid bisects each objective's range over the archive ``bisections`` times, into
    ``2 ** bisections`` intervals. PAES varies by ``mutation`` alone. The defaults are the archive
    size of the paper and of jMetal, 100, its 5 bisections, and polynomial mutation ``1/n`` and 20
    for real variables, as jMetal's PAES runs.
    """

    pop_size: int
    mutation: tuple[str, dict[str, Any]]
    bisections: int = PAES_DEFAULT_BISECTIONS
    repair: RepairConfigValue = "auto"
    initializer: dict[str, Any] | None = None
    constraint_mode: ConstraintModeStr = "feasibility"
    result_mode: ResultMode | None = None
    external_archive: ExternalArchiveConfig | None = None
    live_callback_mode: LiveCallbackMode = "population"

    def __post_init__(self) -> None:
        super().__post_init__()
        _check_integer("pop_size", self.pop_size, 1)
        _check_integer("bisections", self.bisections, 1, PAES_MAX_BISECTIONS)

    @classmethod
    def default(cls, pop_size: int | None = None, n_var: int | None = None, encoding: EncodingLike | None = None) -> PAESConfig:
        """Create the default PAES configuration.

        ``pop_size=None`` means an archive of 100 solutions, with 5 bisections. Real variables take
        polynomial mutation with probability ``1/n`` and distribution index 20; discrete and mixed
        encodings take the mutation of the shared encoding table, except that a permutation swaps two
        positions every time, as PAES varies by mutation alone.
        """
        mut_prob = 1.0 / n_var if n_var else 0.1
        _, mutation = _encoding_operators(encoding, mut_prob, real=(("sbx", {}), ("pm", {"prob": mut_prob, "eta": 20.0})))
        if normalize_encoding(encoding, default="real") == "permutation":
            mutation = ("swap", {"prob": 1.0})
        return cls.builder().pop_size(DEFAULT_POP_SIZE if pop_size is None else pop_size).mutation(mutation[0], **mutation[1]).build()

    @classmethod
    def builder(cls) -> _PAESConfigBuilder:
        return _PAESConfigBuilder()


class _PAESConfigBuilder(
    _ConfigBuilderState,
    _PopSizeBuilder,
    _MutationBuilder,
    _RepairBuilder,
    _InitializerBuilder,
    _ConstraintModeBuilder,
    _ResultArchiveBuilder,
):
    """
    Fluent builder for PAES configs.

    Examples:
        cfg = PAESConfig.default(n_var=30)
        cfg = PAESConfig.builder().pop_size(100).bisections(5).mutation("pm", prob="1/n", eta=20.0).build()
    """

    def bisections(self, value: int) -> Self:
        """How many times the adaptive grid bisects each objective's range; 5 by default."""
        self._cfg["bisections"] = value
        return self

    def build(self) -> PAESConfig:
        _require_fields(self._cfg, ("pop_size", "mutation"), "PAES")
        _validate_operators(self._cfg)
        return PAESConfig(
            pop_size=self._cfg["pop_size"],
            mutation=self._cfg["mutation"],
            bisections=self._cfg.get("bisections", PAES_DEFAULT_BISECTIONS),
            repair=self._cfg.get("repair", "auto"),
            initializer=self._cfg.get("initializer"),
            constraint_mode=self._cfg.get("constraint_mode", "feasibility"),
            result_mode=self._cfg.get("result_mode", "non_dominated"),
            external_archive=self._cfg.get("external_archive"),
            live_callback_mode=self._cfg.get("live_callback_mode", "population"),
        )


__all__ = ["PAESConfig", "PAES_DEFAULT_BISECTIONS", "PAES_MAX_BISECTIONS"]
