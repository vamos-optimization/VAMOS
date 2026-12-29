from __future__ import annotations

from argparse import Namespace
from dataclasses import dataclass as _dataclass
from typing import Any

import numpy as np

from vamos.engine.config.variation import VariationConfig
from vamos.foundation.observer import Observer, RunContext

_VARIATION_FIELDS = (
    "nsgaii",
    "moead",
    "smsemoa",
    "nsgaiii",
    "spea2",
    "ibea",
    "smpso",
    "agemoea",
    "rvea",
    "ccmo",
    "ctaea",
    "top",
    "cmoeams",
    "pps",
    "paes",
    "gde3",
    "pesa2",
    "de",
    "shade",
    "lshade",
    "ils",
    "sa",
    "vns",
    "tabu",
    "cmaes",
    "pso",
    "ga",
    "cro",
    "crosl",
)


@_dataclass
class VariationConfigs:
    """Bundles per-algorithm variation configurations into a single object."""

    nsgaii: VariationConfig | None = None
    moead: VariationConfig | None = None
    smsemoa: VariationConfig | None = None
    nsgaiii: VariationConfig | None = None
    spea2: VariationConfig | None = None
    ibea: VariationConfig | None = None
    smpso: VariationConfig | None = None
    agemoea: VariationConfig | None = None
    rvea: VariationConfig | None = None
    ccmo: VariationConfig | None = None
    ctaea: VariationConfig | None = None
    top: VariationConfig | None = None
    cmoeams: VariationConfig | None = None
    pps: VariationConfig | None = None
    paes: VariationConfig | None = None
    gde3: VariationConfig | None = None
    pesa2: VariationConfig | None = None
    de: VariationConfig | None = None
    shade: VariationConfig | None = None
    lshade: VariationConfig | None = None
    ils: VariationConfig | None = None
    sa: VariationConfig | None = None
    vns: VariationConfig | None = None
    tabu: VariationConfig | None = None
    cmaes: VariationConfig | None = None
    pso: VariationConfig | None = None
    ga: VariationConfig | None = None
    cro: VariationConfig | None = None
    crosl: VariationConfig | None = None

    @classmethod
    def from_namespace(cls, args: Namespace) -> VariationConfigs:
        return cls(**{name: getattr(args, f"{name}_variation", None) for name in _VARIATION_FIELDS})

    def block(self, algorithm: str) -> VariationConfig | None:
        """The block of ``algorithm``, ``None`` when it has none."""
        key = algorithm.strip().lower()
        return getattr(self, key) if key in _VARIATION_FIELDS else None

    def has_any(self) -> bool:
        return any(getattr(self, field_name) is not None for field_name in _VARIATION_FIELDS)

    def for_algorithm(self, algorithm: str) -> VariationConfigs:
        key = algorithm.strip().lower()
        if key not in _VARIATION_FIELDS:
            return VariationConfigs()
        return VariationConfigs(**{key: self.copy_field(key)})

    def copy(self) -> VariationConfigs:
        return VariationConfigs(**{field_name: self.copy_field(field_name) for field_name in _VARIATION_FIELDS})

    def copy_field(self, field_name: str) -> VariationConfig | None:
        value = getattr(self, field_name)
        return None if value is None else dict(value)


class CompositeObserver(Observer):
    """Fans out observer events to all registered observers."""

    def __init__(self, observers: list[Observer]):
        self.observers = [o for o in observers if o is not None]

    def on_start(self, ctx: RunContext) -> None:
        for obs in self.observers:
            obs.on_start(ctx)

    def on_generation(
        self,
        generation: int,
        F: np.ndarray[Any, Any] | None = None,
        X: np.ndarray[Any, Any] | None = None,
        stats: dict[str, Any] | None = None,
    ) -> None:
        for obs in self.observers:
            obs.on_generation(generation, F, X, stats)

    def on_end(
        self,
        final_F: np.ndarray[Any, Any] | None = None,
        final_stats: dict[str, Any] | None = None,
    ) -> None:
        for obs in self.observers:
            obs.on_end(final_F, final_stats)

    def should_stop(self) -> bool:
        for obs in self.observers:
            if hasattr(obs, "should_stop") and obs.should_stop():
                return True
        return False


class LiveVizAdapter:
    """Bridge algorithm live-viz callbacks to observer on_generation events."""

    def __init__(self, observer: CompositeObserver):
        self._observer = observer

    def on_start(self, ctx: RunContext | None = None) -> None:
        return None

    def on_generation(
        self,
        generation: int,
        F: np.ndarray[Any, Any] | None = None,
        X: np.ndarray[Any, Any] | None = None,
        stats: dict[str, Any] | None = None,
    ) -> None:
        self._observer.on_generation(generation, F, X, stats)

    def on_end(
        self,
        final_F: np.ndarray[Any, Any] | None = None,
        final_stats: dict[str, Any] | None = None,
    ) -> None:
        return None

    def should_stop(self) -> bool:
        return self._observer.should_stop()
