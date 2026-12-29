"""CRO-SL configuration."""

from __future__ import annotations

import inspect
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any, Self, TypeAlias, cast

from vamos.foundation.checks import check_finite, check_options, check_positive_int, did_you_mean
from vamos.foundation.exceptions import ConfigurationError

from .base import (
    DEFAULT_POP_SIZE,
    ConstraintModeStr,
    ResultMode,
    _MutationBuilder,
    _require_fields,
    _SerializableConfig,
    _validate_operators,
)
from .cro import REEF_OCCUPANCY, DepredationSchedule, _check_reef_fields, _ReefBuilder
from .types import RepairConfigValue
from .validation import _check_operator_params

#: The name of a substrate and its parameters.
Substrate: TypeAlias = tuple[str, dict[str, Any]]

#: The substrates that are not crossovers of VAMOS, each with its parameters and their default values.
SUBSTRATE_DEFAULTS: dict[str, dict[str, Any]] = {
    "harmony": {"memory_rate": 0.95, "adjust_rate": 0.1, "width": 0.01},
    "differential": {"f": 0.6},
    "two_point": {},
    "multi_point": {"points": 4},
    "gaussian": {"start": 0.2, "end": 0.02, "prob": 1.0},
}

#: The six substrates of the paper. The deviation of its last one grows.
PAPER_SUBSTRATES: tuple[Substrate, ...] = (
    ("harmony", {}),
    ("differential", {}),
    ("two_point", {}),
    ("gaussian", {"start": 0.2, "end": 0.02}),
    ("multi_point", {}),
    ("gaussian", {"start": 0.02, "end": 0.2}),
)


@dataclass(frozen=True)
class CROSLConfig(_SerializableConfig):
    """Configuration of CRO-SL, coral reefs optimization with substrate layers (Salcedo-Sanz et al., 2016), for one objective of real variables.

    It is :class:`CROConfig` with three additions:

    * **Substrates.** The squares of the reef are shared out among ``substrates``, each one a ``(name, parameters)`` pair, and
      a coral that spawns gives its larva in the way of the substrate where it lives: ``"harmony"``, ``"differential"``,
      ``"two_point"``, ``"multi_point"``, ``"gaussian"`` or any crossover of real variables, such as
      ``("laplace", {"prob": 1.0})``. A crossover pairs up the corals of its substrate, and each couple gives one larva.
    * **A local search**, MTS-LS1 (Tseng and Chen, 2008), every ``local_search_interval`` steps, on the best larva of each
      substrate since the last one. It takes up to ``local_search_evaluations`` for each larva, two for
      each variable when it is ``None``, and starts with moves of ``local_search_step`` times the range of each variable.
      ``local_search_interval=None``, or 0, leaves it out.
    * **A restart** of the reef, which keeps its best coral, when the best objective improves less than ``restart_improvement``
      in ``restart_steps`` steps and the corals differ in less than ``restart_diversity`` of the largest objective.
      ``restart_steps=None``, or 0, leaves it out.

    With one crossover as the only substrate, no local search and no restart, it is CRO.

    Development after 1.6.0: new.
    """

    pop_size: int
    substrates: tuple[Substrate, ...]
    mutation: tuple[str, dict[str, Any]]
    occupancy: float = REEF_OCCUPANCY
    spawning_fraction: float = 0.97
    attempts: int = 3
    budding_fraction: float = 0.1
    depredation_fraction: float = 0.1
    depredation_probability: float = 0.1
    depredation_schedule: DepredationSchedule = "linear"
    local_search_interval: int | None = 5
    local_search_evaluations: int | None = None
    local_search_step: float = 0.1
    restart_steps: int | None = 5
    restart_improvement: float = 1e-3
    restart_diversity: float = 0.02
    repair: RepairConfigValue = "auto"
    initializer: dict[str, Any] | None = None
    constraint_mode: ConstraintModeStr = "feasibility"
    result_mode: ResultMode = "non_dominated"

    def __post_init__(self) -> None:
        super().__post_init__()
        _check_reef_fields(self, "CRO-SL")
        object.__setattr__(self, "substrates", _substrates(self.substrates, self.pop_size))
        for name in ("local_search_interval", "local_search_evaluations", "restart_steps"):
            if getattr(self, name) is not None:
                # In the interval and the steps, 0 is never: in a configuration file, null is the default.
                number = check_positive_int(name, getattr(self, name), or_zero=name != "local_search_evaluations")
                object.__setattr__(self, name, number or None)
        step = check_finite("local_search_step", self.local_search_step, minimum=0.0, maximum=1.0, strict=True)
        object.__setattr__(self, "local_search_step", step)
        for name, maximum in (("restart_improvement", float("inf")), ("restart_diversity", 1.0)):
            object.__setattr__(self, name, check_finite(name, getattr(self, name), minimum=0.0, maximum=maximum))

    @classmethod
    def default(cls, pop_size: int | None = None, n_var: int | None = None) -> CROSLConfig:
        """CRO-SL on a reef of ``pop_size`` squares, 100 when ``None``, with the substrates and the parameters of the paper.

        The paper takes 240 squares, for 1000 variables; docs/algorithms/crosl.md has the comparison that chose 100. The corals that do not spawn use polynomial mutation, with probability ``1/n``, or 0.1 without ``n_var``.
        """
        return (
            cls.builder()
            .pop_size(DEFAULT_POP_SIZE if pop_size is None else pop_size)
            .substrates(PAPER_SUBSTRATES)
            .mutation("pm", prob=1.0 / n_var if n_var else 0.1, eta=20.0)
            .build()
        )

    @classmethod
    def builder(cls) -> _CROSLConfigBuilder:
        return _CROSLConfigBuilder()


def _substrates(value: object, squares: int) -> tuple[Substrate, ...]:
    """The substrates with all their parameters, or ``ConfigurationError``."""
    if isinstance(value, (str, Mapping)) or not isinstance(value, Iterable):
        raise ConfigurationError(f"CRO-SL's substrates must be a sequence of (name, parameters) pairs; got {value!r}.")
    substrates = tuple(_substrate(entry) for entry in value)
    if not 1 <= len(substrates) <= squares:
        raise ConfigurationError(
            f"CRO-SL needs at least one substrate and a square for each one; got {len(substrates)} substrates and a reef of {squares} squares."
        )
    return substrates


def _substrate(entry: object) -> Substrate:
    from vamos.engine.variation.helpers import REAL_CROSSOVER_METHODS, resolve_prob_expression

    name, params = _name_and_parameters(entry)
    if not isinstance(name, str) or not isinstance(params, Mapping):
        raise ConfigurationError(f"A substrate of CRO-SL is a (name, parameters) pair; got {entry!r}.")
    if name in REAL_CROSSOVER_METHODS:
        check_options(f"{name} crossover", params, _crossover_options(name))
        _check_operator_params("substrate", name, dict(params))
        return name, dict(params)
    if name not in SUBSTRATE_DEFAULTS:
        options = (*SUBSTRATE_DEFAULTS, *REAL_CROSSOVER_METHODS)
        raise ConfigurationError(f"Unknown substrate {name!r}. Available: {', '.join(options)}.{did_you_mean(name, options)}")
    defaults = SUBSTRATE_DEFAULTS[name]
    check_options(f"substrate {name!r}", params, tuple(defaults))
    checked = {**defaults, **params}
    for key, number in checked.items():
        field = f"The {key} of the substrate {name!r}"
        if key == "points":
            checked[key] = check_positive_int(field, number)
        elif key == "prob":
            try:
                resolve_prob_expression(number, 1, 1.0)
            except ValueError as exc:
                raise ConfigurationError(f"{field}: {exc}") from None
        else:
            checked[key] = check_finite(field, number, minimum=0.0, maximum=2.0 if key == "f" else 1.0, strict=key == "f")
    return name, checked


def _name_and_parameters(entry: object) -> tuple[object, object]:
    """The two parts of a substrate in any of its forms: a name, a pair, or the mapping with ``method`` of the files."""
    if isinstance(entry, str):
        return entry, {}
    if isinstance(entry, Mapping):
        return entry.get("method"), {key: value for key, value in entry.items() if key != "method"}
    return (entry[0], entry[1]) if isinstance(entry, (tuple, list)) and len(entry) == 2 else (None, None)


def _crossover_options(name: str) -> tuple[str, ...]:
    """The options of a crossover of VAMOS: the parameters of its class that the run does not set."""
    from vamos.engine.operators.impl.registry import get_operator_registry

    context = ("prob_crossover", "lower", "upper", "workspace", "allow_inplace", "variation_kernels")
    names = inspect.signature(cast(type[Any], get_operator_registry().get(name))).parameters
    return ("prob", *(option for option in names if option not in context))


class _CROSLConfigBuilder(_ReefBuilder, _MutationBuilder):
    """Fluent builder for CRO-SL configurations.

    Example:
        cfg = (
            CROSLConfig.builder()
            .pop_size(100)
            .substrate("differential", f=0.6)
            .substrate("two_point")
            .mutation("pm", prob="1/n", eta=20.0)
            .local_search(interval=5)
            .restart(steps=5)
            .build()
        )
    """

    def substrates(self, values: Iterable[Substrate]) -> Self:
        """The substrates that share the reef, as ``(name, parameters)`` pairs; it forgets any other."""
        self._cfg["substrates"] = tuple(values)
        return self

    def substrate(self, name: str, **params: Any) -> Self:
        """Add a substrate."""
        self._cfg["substrates"] = (*self._cfg.get("substrates", ()), (name, params))
        return self

    def local_search(self, interval: int | None = 5, evaluations: int | None = None, step: float = 0.1) -> Self:
        """Search around the best larva of each substrate every ``interval`` steps; ``None`` or 0, never."""
        self._cfg.update(local_search_interval=interval, local_search_evaluations=evaluations, local_search_step=step)
        return self

    def restart(self, steps: int | None = 5, improvement: float = 1e-3, diversity: float = 0.02) -> Self:
        """Restart a reef that does not improve in ``steps`` steps and whose corals are alike; ``None`` or 0, never."""
        self._cfg.update(restart_steps=steps, restart_improvement=improvement, restart_diversity=diversity)
        return self

    def build(self) -> CROSLConfig:
        _require_fields(self._cfg, ("pop_size", "substrates", "mutation"), "CRO-SL")
        _validate_operators(self._cfg)
        return CROSLConfig(**self._cfg)


__all__ = ["PAPER_SUBSTRATES", "CROSLConfig", "Substrate"]
