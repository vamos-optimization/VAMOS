from __future__ import annotations

import math
from dataclasses import dataclass, field, fields
from typing import Any, Literal, cast

import numpy as np

from vamos.foundation.rng import derived_seed

Statistic = Literal["mean", "median", "min"]
EpsilonMode = Literal["abs", "rel"]

_STATISTICS = ("mean", "median", "min")
_EPSILON_MODES = ("abs", "rel")
# Smallest value of each integer field; ``window`` compares samples ``window`` apart, so it needs 2.
_INTEGER_MINIMUMS = {"every_k": 1, "window": 2, "patience": 1, "min_points": 1, "bootstrap_samples": 1}
_FLOAT_FIELDS = ("epsilon", "confidence")
# Fewest improvements that the bootstrap of ``confidence`` resamples; it reads the last ``window`` ones.
_MIN_BOOTSTRAP_DELTAS = 5


def _is_integer(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_real(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def coerce_hv_convergence_field(name: str, value: object) -> object:
    """Return the value that a config-file entry for field ``name`` stands for.

    YAML 1.1, which PyYAML reads, takes a float without a dot such as ``1e-4`` for
    a string, so a string that parses as a float becomes that float in the float
    fields. Every other value is returned unchanged.
    """
    if name in _FLOAT_FIELDS and isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            return value
    return value


def check_hv_convergence_field(name: str, value: object) -> None:
    """Raise when ``value`` is not valid for the :class:`HVConvergenceConfig` field ``name``.

    Only the field itself is checked: ``min_points >= window + 2``, and the
    ``window`` of at least 5 that ``confidence`` needs, relate two fields and are
    checked when the monitor is built. Wrong types raise ``TypeError`` and
    out-of-range values ``ValueError``; both name the field.
    """
    if name in _INTEGER_MINIMUMS:
        minimum = _INTEGER_MINIMUMS[name]
        if not _is_integer(value):
            raise TypeError(f"{name} must be an integer, got {value!r}.")
        if cast(int, value) < minimum:
            raise ValueError(f"{name} must be >= {minimum}, got {value!r}.")
    elif name == "rng_seed":
        if value is not None and not _is_integer(value):
            raise TypeError(f"rng_seed must be an integer or null, got {value!r}.")
    elif name == "epsilon":
        if not _is_real(value):
            raise TypeError(f"epsilon must be a number, got {value!r}.")
        if not math.isfinite(cast(float, value)) or cast(float, value) < 0:
            raise ValueError(f"epsilon must be a finite number >= 0, got {value!r}.")
    elif name == "confidence":
        if value is None:
            return
        if not _is_real(value):
            raise TypeError(f"confidence must be a number or null, got {value!r}.")
        if not 0.0 < cast(float, value) < 1.0:
            raise ValueError(f"confidence must be between 0 and 1 (for example 0.95), got {value!r}.")
    elif name == "epsilon_mode":
        if value not in _EPSILON_MODES:
            raise ValueError(f"epsilon_mode must be one of {', '.join(_EPSILON_MODES)}, got {value!r}.")
    elif name == "statistic":
        if value not in _STATISTICS:
            raise ValueError(f"statistic must be one of {', '.join(_STATISTICS)}, got {value!r}.")
    else:
        raise TypeError(f"Unknown hv_convergence field {name!r}.")


@dataclass(frozen=True)
class HVConvergenceConfig:
    """Settings of :class:`HVConvergenceMonitor`; each field is validated when the configuration is built."""

    every_k: int = 200
    window: int = 10
    patience: int = 5
    epsilon: float = 1e-4
    epsilon_mode: EpsilonMode = "rel"
    statistic: Statistic = "median"
    min_points: int = 25
    confidence: float | None = None  # e.g., 0.95
    bootstrap_samples: int = 300
    # The bootstrap's stream: None derives it from the run seed, an integer fixes it.
    rng_seed: int | None = None

    def __post_init__(self) -> None:
        for item in fields(self):
            check_hv_convergence_field(item.name, getattr(self, item.name))


@dataclass
class HVDecision:
    stop: bool
    reason: str
    evals: int
    hv: float
    hv_delta: float | None
    extra: dict[str, Any] = field(default_factory=dict)


class HVConvergenceMonitor:
    """
    Algorithm-agnostic monitor: you feed (evals, hv) samples; it returns stop decisions.
    Logging is done by caller using `trace_rows()`.

    The decision counts the samples from the first positive hypervolume on. Before it no point
    dominates the reference point, so the hypervolume says nothing about the progress of the run.

    The bootstrap of ``confidence`` draws from a ``numpy.random.Generator`` seeded with
    ``cfg.rng_seed`` or, when it is ``None``, with the stream derived from ``run_seed``.
    """

    def __init__(self, cfg: HVConvergenceConfig, *, run_seed: int = 0):
        if cfg.every_k <= 0:
            raise ValueError("every_k must be > 0")
        if cfg.window <= 1:
            raise ValueError("window must be > 1")
        if cfg.patience <= 0:
            raise ValueError("patience must be > 0")
        if cfg.min_points < cfg.window + 2:
            raise ValueError("min_points must be at least window+2")
        if cfg.confidence is not None and cfg.window < _MIN_BOOTSTRAP_DELTAS:
            raise ValueError(
                f"window must be at least {_MIN_BOOTSTRAP_DELTAS} with confidence, whose bootstrap resamples the last window improvements; "
                f"got {cfg.window}"
            )
        self.cfg = cfg
        self._evals: list[int] = []
        self._hv: list[float] = []
        self._start: int | None = None  # index of the first positive sample
        self._bad_streak: int = 0
        self._stopped: bool = False
        # An explicit seed may be negative, as validation allows; NumPy needs it reduced, as derived_seed does.
        seed = derived_seed(run_seed, "hv_convergence") if cfg.rng_seed is None else int(cfg.rng_seed) % 2**64
        self._rng = np.random.default_rng(seed)

    def add_sample(self, evals: int, hv: float) -> HVDecision:
        if self._stopped:
            return HVDecision(True, "already_stopped", evals, hv, None)

        self._evals.append(int(evals))
        self._hv.append(float(hv))

        # Only check every_k rhythm in terms of evals increments when caller follows the contract;
        # we still allow decisions whenever enough points exist.
        idx = len(self._hv) - 1
        if self._start is None:
            if not hv > 0.0:
                return HVDecision(False, "outside_reference_point", evals, hv, None, {"points": 0})
            self._start = idx
        points = len(self._hv) - self._start
        if points < self.cfg.min_points:
            return HVDecision(False, "warming_up", evals, hv, None, {"points": points})

        delta = self._window_delta(idx)

        eps_abs = self._epsilon_abs(hv_ref=self._hv[idx])
        stat_delta = self._statistic_over_recent_deltas(idx)

        # Optional bootstrap confidence check
        ci_ok = True
        ci_upper = None
        if self.cfg.confidence is not None:
            ci_upper = self._bootstrap_ci_upper_recent(idx, conf=self.cfg.confidence)
            # Conservative: if upper bound is still <= eps_abs, we consider "no meaningful improvement"
            ci_ok = (ci_upper is not None) and (ci_upper <= eps_abs)

        insufficient = (stat_delta is not None) and (stat_delta <= eps_abs) and ci_ok
        if insufficient:
            self._bad_streak += 1
        else:
            self._bad_streak = 0

        if self._bad_streak >= self.cfg.patience:
            self._stopped = True
            return HVDecision(
                True,
                "converged_hv",
                evals,
                hv,
                delta,
                {
                    "eps_abs": eps_abs,
                    "stat_delta": stat_delta,
                    "ci_upper": ci_upper,
                    "bad_streak": self._bad_streak,
                    "window": self.cfg.window,
                    "patience": self.cfg.patience,
                },
            )

        return HVDecision(
            False,
            "continue",
            evals,
            hv,
            delta,
            {
                "eps_abs": eps_abs,
                "stat_delta": stat_delta,
                "ci_upper": ci_upper,
                "bad_streak": self._bad_streak,
            },
        )

    def stopped(self) -> bool:
        return self._stopped

    def trace_rows(self) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for i in range(len(self._hv)):
            delta = None
            if i >= self.cfg.window:
                delta = self._hv[i] - self._hv[i - self.cfg.window]
            rows.append(
                {
                    "evals": self._evals[i],
                    "hv": self._hv[i],
                    "hv_delta": delta,
                }
            )
        return rows

    # ---- internals ----

    def _epsilon_abs(self, hv_ref: float) -> float:
        if self.cfg.epsilon_mode == "abs":
            return float(self.cfg.epsilon)
        # relative to scale: max(|hv_ref|, tiny)
        scale = max(abs(hv_ref), 1e-12)
        return float(self.cfg.epsilon) * scale

    def _window_delta(self, idx: int) -> float | None:
        if idx < self.cfg.window:
            return None
        return self._hv[idx] - self._hv[idx - self.cfg.window]

    def _recent_window_deltas(self, idx: int) -> list[float]:
        # collect deltas over last 'window' checks, between samples that count
        W = self.cfg.window
        deltas = []
        # We define a delta at j as hv[j] - hv[j-W]
        for j in range(max((self._start or 0) + W, idx - W + 1), idx + 1):
            d = self._hv[j] - self._hv[j - W]
            if not math.isnan(d):
                deltas.append(d)
        return deltas

    def _statistic_over_recent_deltas(self, idx: int) -> float | None:
        deltas = self._recent_window_deltas(idx)
        if not deltas:
            return None
        if self.cfg.statistic == "mean":
            return sum(deltas) / len(deltas)
        if self.cfg.statistic == "min":
            return min(deltas)
        # median
        s = sorted(deltas)
        mid = len(s) // 2
        return s[mid] if len(s) % 2 == 1 else 0.5 * (s[mid - 1] + s[mid])

    def _bootstrap_ci_upper_recent(self, idx: int, conf: float) -> float | None:
        deltas = self._recent_window_deltas(idx)
        if len(deltas) < _MIN_BOOTSTRAP_DELTAS:
            return None
        B = int(self.cfg.bootstrap_samples)
        if B <= 0:
            return None
        samples = self._rng.choice(np.asarray(deltas, dtype=float), size=(B, len(deltas)), replace=True)
        if self.cfg.statistic == "mean":
            stats = samples.mean(axis=1)
        elif self.cfg.statistic == "min":
            stats = samples.min(axis=1)
        else:
            stats = np.median(samples, axis=1)
        stats.sort()
        # upper bound at conf
        q = min(max(conf, 0.0), 1.0)
        k = int(math.ceil(q * (len(stats) - 1)))
        return float(stats[k])
