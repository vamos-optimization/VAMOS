"""Domain checks shared by the typed algorithm configurations."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Literal, TypeAlias

import numpy as np

from vamos.foundation.checks import check_finite, check_positive_int, did_you_mean
from vamos.foundation.exceptions import ConfigurationError

_IBEA_EPSILON_NAMES = ("eps", "epsilon", "additive_epsilon")
_RESULT_MODES = ("non_dominated", "population")
_LIVE_CALLBACK_MODES = ("nd_only", "population", "population_archive")
OPERATOR_PAIR_FIELDS = ("crossover", "mutation", "selection", "aggregation", "repair", "perturbation")
# Operator parameters that are probabilities and distribution indices.
_PROBABILITY_PARAMS = ("prob", "cr", "CR")
_DISTRIBUTION_INDEX_PARAMS = ("eta",)
_PROB_FACTOR_PARAMS = ("prob_factor", "mutation_prob_factor")

#: The operators that an algorithm reads in its own way: by kind, each one with its options, or ``None`` when it takes any.
OwnOperatorTables: TypeAlias = Mapping[str, Mapping[str, tuple[str, ...] | None]]
#: The differential evolution of an algorithm that reads its rate and its scale factor itself.
DE_OPERATORS: OwnOperatorTables = {"crossover": {"de": ("cr", "f", "CR", "F")}}


def check_differential_crossover(algorithm: str, crossover: object) -> None:
    """Raise ``ConfigurationError`` unless the crossover is ``de``, the only one of an algorithm of differential evolution."""
    pair = operator_pair(crossover)
    name = pair[0] if isinstance(pair, tuple) and len(pair) == 2 else None
    if not isinstance(name, str) or name.strip().lower() != "de":
        raise ConfigurationError(f"{algorithm}'s variation is differential evolution: its crossover must be 'de', got {name!r}.")


def normalize_ibea_indicator(value: object) -> Literal["epsilon", "hypervolume"]:
    """Indicator IBEA runs for a configured name, or raise ``ConfigurationError``.

    ``"eps"``, ``"epsilon"`` and ``"additive_epsilon"`` select the additive epsilon
    indicator and ``"hypervolume"`` the hypervolume one, in any letter case.
    """
    name = value.lower() if isinstance(value, str) else None
    if name == "hypervolume":
        return "hypervolume"
    if name in _IBEA_EPSILON_NAMES:
        return "epsilon"
    options = (*_IBEA_EPSILON_NAMES, "hypervolume")
    raise ConfigurationError(
        f"IBEA indicator must be one of {', '.join(options)} (any letter case); got {value!r}.{did_you_mean(name, options)}"
    )


def normalize_ibea_kappa(value: object) -> float:
    """IBEA's fitness scaling factor as a float, or raise ``ConfigurationError`` unless it is finite and positive."""
    return check_finite("kappa", value, minimum=0.0, strict=True)


def check_normalize(value: object) -> bool:
    """C-TAEA's ``normalize`` as a ``bool``, or raise ``ConfigurationError`` for another value."""
    if not isinstance(value, (bool, np.bool_)):
        raise ConfigurationError(f"C-TAEA's normalize must be True or False; got {value!r}.")
    return bool(value)


def _operator(field: str, value: object) -> tuple[str, Mapping[str, Any]] | None:
    """The name and the parameters of an operator field in any of its forms; ``None`` for a value that names none."""
    if isinstance(value, tuple) and len(value) == 2 and isinstance(value[0], str) and isinstance(value[1], dict):
        return value[0], value[1]
    if isinstance(value, str) and not (field == "repair" and value.strip().lower() == "auto"):
        return value, {}
    if isinstance(value, Mapping):
        method = value.get("method") or value.get("name")
        return (method, {key: item for key, item in value.items() if key not in ("method", "name")}) if isinstance(method, str) else None
    return None


def _check_operator_params(field: str, method: str, params: Mapping[str, Any]) -> None:
    from vamos.engine.variation.helpers import resolve_prob_expression

    for key in _PROBABILITY_PARAMS:
        if key in params:
            try:
                resolve_prob_expression(params[key], 1, 0.0)
            except ValueError as exc:
                raise ConfigurationError(f"{field} '{method}' parameter {key}: {exc}") from None
    for key in _DISTRIBUTION_INDEX_PARAMS:
        if key in params:
            check_finite(f"{field} '{method}' parameter {key}", params[key], minimum=0.0)
    for key in _PROB_FACTOR_PARAMS:
        if params.get(key) is not None:
            check_finite(f"{field} '{method}' parameter {key}", params[key], minimum=0.0, strict=True)
    if field == "selection" and method.strip().lower() == "tournament" and "size" in params:
        check_positive_int("selection 'tournament' parameter size", params["size"])


def _check_aggregation(method: str, params: Mapping[str, Any]) -> None:
    from vamos.engine.algorithm.moead.aggregation import aggregation_methods, resolve_aggregation

    options = aggregation_methods()
    if method.lower() not in options:
        raise ConfigurationError(f"aggregation must be one of {', '.join(options)}; got {method!r}.{did_you_mean(method.lower(), options)}")
    resolve_aggregation(method, params)


# Domain of each scalar field, wherever a config declares it.
_POSITIVE_INT_FIELDS = ("pop_size", "batch_size", "neighbor_size", "replace_limit", "archive_size", "n_partitions")
_OPTIONAL_POSITIVE_INT_FIELDS = ("k_neighbors", "offspring_size")
_FINITE_FIELDS: dict[str, dict[str, Any]] = {
    "delta": {"minimum": 0.0, "maximum": 1.0},
    "kappa": {"minimum": 0.0, "strict": True},
    "alpha": {"minimum": 0.0},
    "inertia": {"minimum": 0.0},
    "c1": {"minimum": 0.0},
    "c2": {"minimum": 0.0},
    "vmax_fraction": {"minimum": 0.0, "strict": True},
    "delta_threshold": {"minimum": 0.0},
    "feasible_ratio_threshold": {"minimum": 0.0, "maximum": 1.0},
    "phase_one_evaluation_fraction": {"minimum": 0.0, "maximum": 1.0},
}
_OPTIONAL_FINITE_FIELDS: dict[str, dict[str, Any]] = {
    "mutation_prob_factor": {"minimum": 0.0, "strict": True},
    "adapt_freq": {"minimum": 0.0, "maximum": 1.0},
}


def validate_config_fields(config: Any, fields: dict[str, Any]) -> None:
    """Raise ``ConfigurationError`` for the first field of ``config`` outside its domain."""
    for name in _POSITIVE_INT_FIELDS:
        if name in fields:
            check_positive_int(name, getattr(config, name))
    for name in _OPTIONAL_POSITIVE_INT_FIELDS:
        if name in fields and getattr(config, name) is not None:
            check_positive_int(name, getattr(config, name))
    for name, bounds in _FINITE_FIELDS.items():
        if name in fields:
            check_finite(name, getattr(config, name), **bounds)
    for name, bounds in _OPTIONAL_FINITE_FIELDS.items():
        if name in fields and getattr(config, name) is not None:
            check_finite(name, getattr(config, name), **bounds)
    if "result_mode" in fields and config.result_mode is not None and config.result_mode not in _RESULT_MODES:
        raise ConfigurationError(f"result_mode must be 'non_dominated' or 'population'; got {config.result_mode!r}.")
    if "normalize" in fields:
        check_normalize(config.normalize)
    if "indicator" in fields:
        normalize_ibea_indicator(config.indicator)
    if "live_callback_mode" in fields and str(config.live_callback_mode).lower() not in _LIVE_CALLBACK_MODES:
        raise ConfigurationError(f"live_callback_mode must be one of {', '.join(_LIVE_CALLBACK_MODES)}; got {config.live_callback_mode!r}.")
    if "initializer" in fields:
        from vamos.engine.algorithm.components.population import check_initializer

        check_initializer(config.initializer)
    from vamos.engine.variation.operator_checks import check_operator

    for name in OPERATOR_PAIR_FIELDS:
        operator = _operator(name, getattr(config, name, None)) if name in fields else None
        if operator is None:
            continue
        if name == "aggregation":
            _check_aggregation(*operator)
            continue
        if name in ("crossover", "mutation", "repair"):
            check_operator(name, *operator, own=getattr(type(config), "_own_operators", {}).get(name))
        _check_operator_params(name, *operator)


def operator_pair(value: object) -> object:
    """``(name, params)`` for a ``[name, params]`` list, as JSON returns operator pairs; other values unchanged."""
    if isinstance(value, list) and len(value) == 2 and isinstance(value[0], str) and isinstance(value[1], dict):
        return (value[0], value[1])
    return value


def lower_case_operator(value: object) -> object:
    """``value``, an operator in any of its forms, with its name in lower case, which is how every algorithm looks for it."""
    if isinstance(value, str):
        return value.strip().lower()
    if isinstance(value, tuple) and len(value) == 2 and isinstance(value[0], str):
        return (value[0].strip().lower(), value[1])
    if isinstance(value, Mapping):
        return {key: item.strip().lower() if key in ("method", "name") and isinstance(item, str) else item for key, item in value.items()}
    return value
