"""
Shared helpers and operator registries for variation pipelines.
"""

from __future__ import annotations

import math
from collections.abc import Collection, Mapping
from numbers import Real
from typing import TYPE_CHECKING, Any, Literal, cast

from vamos.engine.operators.impl.mixed import mixed_crossover, mixed_mutation
from vamos.engine.operators.impl.registry import get_operator_registry
from vamos.engine.operators.policies.discrete_operator_maps import (
    BINARY_CROSSOVER_COMMON,
    BINARY_MUTATION_COMMON,
    INT_CROSSOVER_COMMON,
    INT_MUTATION_COMMON,
    PERM_CROSSOVER_COMMON,
    PERM_MUTATION_COMMON,
)
from vamos.engine.operators.policies.operator_names import REPAIR_METHODS, unsupported_operator
from vamos.engine.variation.protocol import CrossoverName, MutationName, RepairName
from vamos.foundation.encoding import EncodingLike, normalize_encoding
from vamos.foundation.exceptions import ConfigurationError
from vamos.foundation.registry import Registry

_REAL_CROSSOVER_KEYS = (
    "sbx",
    "blx_alpha",
    "blx_alpha_beta",
    "whole_arithmetic",
    "laplace",
    "fuzzy",
    "arithmetic",
    "de",
    "pcx",
    "undx",
    "simplex",
)
_REAL_MUTATION_KEYS = (
    "polynomial",
    "non_uniform",
    "gaussian",
    "uniform_reset",
    "cauchy",
    "uniform",
    "linked_polynomial",
    "levy_flight",
    "power_law",
)

REAL_CROSSOVER_METHODS: tuple[str, ...] = _REAL_CROSSOVER_KEYS
"""Real-coded crossover names, the table used by :func:`validate_operator_support`."""
REAL_MUTATION_METHODS: tuple[str, ...] = (*_REAL_MUTATION_KEYS, "pm")
"""Real-coded mutation names, including the ``pm`` alias of ``polynomial``."""
THREE_PARENT_REAL_CROSSOVERS: tuple[str, ...] = ("pcx", "undx", "simplex", "de")
"""Real crossovers that take three parents per mating group."""

DEFAULT_CROSSOVER_PROB = 0.9
"""Probability of a crossover whose configuration states none, in every encoding.

``operators/policies`` builds the operators of MOEA/D, NSGA-III, SMS-EMOA and SPEA2 with the same value.
"""


def validate_pairwise_real_operators(
    cross_method: str,
    mut_method: str,
    *,
    algorithm_label: str,
    three_parent_allowed: Collection[str] = (),
) -> None:
    """Reject operators that a real-coded, two-parent mating scheme cannot run.

    Both names must be real-coded operators, and the crossover must take two
    parents unless it is listed in ``three_parent_allowed``. Algorithms that group
    parents by the crossover's arity use :class:`~vamos.engine.variation.VariationPipeline`
    instead.
    """
    cross = cross_method.lower()
    if cross not in REAL_CROSSOVER_METHODS:
        two_parents = [name for name in REAL_CROSSOVER_METHODS if name not in THREE_PARENT_REAL_CROSSOVERS or name in three_parent_allowed]
        tables = operator_tables()
        tables["crossover"]["real"] = tuple(two_parents)
        raise ConfigurationError(unsupported_operator("crossover", cross_method, tables, encoding="real", algorithm=algorithm_label))
    if cross in THREE_PARENT_REAL_CROSSOVERS and cross not in three_parent_allowed:
        raise ValueError(
            f"{algorithm_label} mates parents two by two, but crossover '{cross_method}' needs three parents per group. "
            "Use a two-parent crossover, or NSGA-II, IBEA, AGE-MOEA or RVEA, which group parents by crossover arity."
        )
    if mut_method.lower() not in REAL_MUTATION_METHODS:
        raise ConfigurationError(
            unsupported_operator("mutation", mut_method, operator_tables(), encoding="real", algorithm=algorithm_label)
        )


def _per_variable_numerator(text: str) -> float | None:
    """``k`` of a ``"k/n"`` expression, ignoring case and spaces; ``None`` for anything else."""
    head, slash, tail = text.partition("/")
    if not slash or tail.strip().lower() != "n":
        return None
    head = head.strip()
    if not head:
        return 1.0
    try:
        numerator = float(head)
    except ValueError:
        return None
    return numerator if math.isfinite(numerator) and numerator >= 0.0 else None


def resolve_prob_expression(value: object, n_var: int, default: float) -> float:
    """Probability from a number in [0, 1] or a ``"k/n"`` expression.

    ``"k/n"`` means ``k / n_var``, capped at 1; case and spaces do not matter, so
    ``"1/N"`` and ``" 1 / n "`` equal ``"1/n"``. ``None`` gives ``default``.
    Anything else, including a number outside [0, 1], raises ``ValueError``.
    """
    if value is None:
        return default
    if isinstance(value, str):
        numerator = _per_variable_numerator(value)
        if numerator is not None:
            return min(1.0, numerator / max(1, n_var))
    elif isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"Invalid probability {value!r}: use a number in [0, 1] or an expression 'k/n'.")
    try:
        probability = float(value)
    except ValueError:
        raise ValueError(f"Invalid probability {value!r}: use a number in [0, 1] or an expression 'k/n'.") from None
    if not 0.0 <= probability <= 1.0:
        raise ValueError(f"Invalid probability {value!r}: it must lie in [0, 1].")
    return probability


def _mutation_prob_factor(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(float(value)) or float(value) <= 0.0:
        raise ValueError(f"Invalid mutation prob_factor {value!r}: it must be a positive number.")
    return float(value)


def apply_mutation_prob_factor(mut_params: Mapping[str, Any], n_var: int, factor: object) -> dict[str, Any]:
    """``mut_params`` with ``prob = factor / n_var``, capped at 1, when there is a factor.

    ``factor`` is the ``mutation_prob_factor`` of the configuration. Without it, the factor is the
    ``prob_factor`` or ``mutation_prob_factor`` of the parameters, which come back without those
    keys. Without any factor, ``prob`` stays as it is.
    """
    params = dict(mut_params)
    own = [params.pop(key, None) for key in ("prob_factor", "mutation_prob_factor")]
    factor = next((value for value in (factor, *own) if value is not None), None)
    if factor is not None:
        params["prob"] = min(1.0, _mutation_prob_factor(factor) / max(1, n_var))
    return params


def prepare_mutation_params(
    mut_params: dict[str, float | int | str | None],
    encoding: EncodingLike,
    n_var: int,
    prob_factor: float | None = None,
) -> dict[str, float | int | str | None]:
    """Mutation parameters with ``prob`` resolved for ``n_var`` variables.

    A ``prob_factor`` (argument, ``prob_factor`` or ``mutation_prob_factor`` key)
    sets ``prob = factor / n_var``, capped at 1, and is removed from the
    parameters; it must be positive. Otherwise ``prob`` goes through
    :func:`resolve_prob_expression`, and a missing one, or ``None``, becomes
    ``1/n`` (``2/n`` for permutations).
    """
    params = apply_mutation_prob_factor(mut_params, n_var, prob_factor)
    default = min(1.0, (2.0 if normalize_encoding(encoding) == "permutation" else 1.0) / max(1, n_var))
    params["prob"] = resolve_prob_expression(params.get("prob"), n_var, default)
    return params


if TYPE_CHECKING:
    PERM_CROSSOVER: Registry[Any]
    PERM_MUTATION: Registry[Any]
    BINARY_CROSSOVER: Registry[Any]
    BINARY_MUTATION: Registry[Any]
    INT_CROSSOVER: Registry[Any]
    INT_MUTATION: Registry[Any]
    MIXED_CROSSOVER: Registry[Any]
    MIXED_MUTATION: Registry[Any]
    REAL_CROSSOVER: Registry[Any]
    REAL_MUTATION: Registry[Any]

_REGISTRY_LABELS = {
    "PERM_CROSSOVER": "Permutation Crossover",
    "PERM_MUTATION": "Permutation Mutation",
    "BINARY_CROSSOVER": "Binary Crossover",
    "BINARY_MUTATION": "Binary Mutation",
    "INT_CROSSOVER": "Integer Crossover",
    "INT_MUTATION": "Integer Mutation",
    "MIXED_CROSSOVER": "Mixed Crossover",
    "MIXED_MUTATION": "Mixed Mutation",
    "REAL_CROSSOVER": "Real Crossover",
    "REAL_MUTATION": "Real Mutation",
}
_REGISTRIES: dict[str, Registry[Any]] = {}
_DEFAULTS_POPULATED = False


def _get_registry(name: str) -> Registry[Any]:
    registry = _REGISTRIES.get(name)
    if registry is None:
        registry = Registry(_REGISTRY_LABELS[name])
        _REGISTRIES[name] = registry
    return registry


def _populate(reg: Registry[Any], items: Mapping[str, object]) -> None:
    for key, value in items.items():
        reg.register(key, value)


def _populate_defaults() -> None:
    global _DEFAULTS_POPULATED
    if _DEFAULTS_POPULATED:
        return
    perm_crossover = _get_registry("PERM_CROSSOVER")
    if len(perm_crossover) > 0:
        _DEFAULTS_POPULATED = True
        return

    perm_mutation = _get_registry("PERM_MUTATION")
    binary_crossover = _get_registry("BINARY_CROSSOVER")
    binary_mutation = _get_registry("BINARY_MUTATION")
    int_crossover = _get_registry("INT_CROSSOVER")
    int_mutation = _get_registry("INT_MUTATION")
    mixed_crossover_registry = _get_registry("MIXED_CROSSOVER")
    mixed_mutation_registry = _get_registry("MIXED_MUTATION")
    real_crossover = _get_registry("REAL_CROSSOVER")
    real_mutation = _get_registry("REAL_MUTATION")

    _populate(perm_crossover, PERM_CROSSOVER_COMMON)
    _populate(perm_mutation, PERM_MUTATION_COMMON)
    _populate(binary_crossover, BINARY_CROSSOVER_COMMON)
    _populate(binary_mutation, BINARY_MUTATION_COMMON)
    _populate(int_crossover, INT_CROSSOVER_COMMON)
    _populate(int_mutation, INT_MUTATION_COMMON)

    _populate(
        mixed_crossover_registry,
        {
            "mixed": mixed_crossover,
            "uniform": mixed_crossover,
        },
    )

    _populate(
        mixed_mutation_registry,
        {
            "mixed": mixed_mutation,
            "gaussian": mixed_mutation,
        },
    )

    registry = get_operator_registry()
    _populate(real_crossover, {k: registry.get(k) for k in _REAL_CROSSOVER_KEYS})
    _populate(real_mutation, {k: registry.get(k) for k in _REAL_MUTATION_KEYS})
    real_mutation.register("pm", registry.get("polynomial"))
    _DEFAULTS_POPULATED = True


_ENCODING_REGISTRIES = {
    "permutation": ("PERM_CROSSOVER", "PERM_MUTATION"),
    "binary": ("BINARY_CROSSOVER", "BINARY_MUTATION"),
    "integer": ("INT_CROSSOVER", "INT_MUTATION"),
    "mixed": ("MIXED_CROSSOVER", "MIXED_MUTATION"),
    "real": ("REAL_CROSSOVER", "REAL_MUTATION"),
}


def validate_operator_support(encoding: EncodingLike, crossover: CrossoverName | None, mutation: MutationName) -> None:
    """Raise ``ConfigurationError`` unless ``encoding`` supports ``crossover`` and ``mutation``.

    ``crossover=None`` checks the mutation only, for an algorithm that varies by mutation alone
    (VAMOS 1.5.3).
    """
    _populate_defaults()
    normalized = normalize_encoding(encoding)
    crossover_registry, mutation_registry = _ENCODING_REGISTRIES.get(normalized, _ENCODING_REGISTRIES["real"])
    label = normalized if normalized in _ENCODING_REGISTRIES else "real"
    if crossover is not None and crossover not in _get_registry(crossover_registry):
        raise ConfigurationError(unsupported_operator("crossover", crossover, operator_tables(), encoding=label))
    if mutation not in _get_registry(mutation_registry):
        raise ConfigurationError(unsupported_operator("mutation", mutation, operator_tables(), encoding=label))


def ensure_supported_operator_names(
    encoding: EncodingLike,
    crossover: str,
    mutation: str,
) -> tuple[CrossoverName, MutationName]:
    cross_name = cast(CrossoverName, crossover)
    mut_name = cast(MutationName, mutation)
    validate_operator_support(encoding, cross_name, mut_name)
    return cross_name, mut_name


def ensure_supported_repair_name(encoding: EncodingLike, repair: str) -> RepairName:
    normalized = normalize_encoding(encoding)
    if normalized != "real":
        raise ValueError("Repair operators are only supported for real encoding.")
    return cast(RepairName, repair)


_ENCODING_REGISTRY_PREFIX = {"real": "REAL", "binary": "BINARY", "permutation": "PERM", "integer": "INT", "mixed": "MIXED"}


def operator_names(kind: Literal["crossover", "mutation"], encoding: str = "real") -> tuple[str, ...]:
    """The sorted names of the ``kind`` operators that ``encoding`` supports; empty for an unknown encoding."""
    try:
        normalized = normalize_encoding(encoding)
    except ValueError:
        return ()
    prefix = _ENCODING_REGISTRY_PREFIX.get(normalized)
    if prefix is None:
        return ()
    _populate_defaults()
    return tuple(sorted(_get_registry(f"{prefix}_{kind.upper()}").keys()))


def operator_tables() -> dict[str, dict[str, tuple[str, ...]]]:
    """The names of each kind of operator by encoding; the repairs are for real variables."""
    return {
        "crossover": {encoding: operator_names("crossover", encoding) for encoding in _ENCODING_REGISTRY_PREFIX},
        "mutation": {encoding: operator_names("mutation", encoding) for encoding in _ENCODING_REGISTRY_PREFIX},
        "repair": {"real": REPAIR_METHODS},
    }


def operator_function(kind: str, encoding: str, method: str) -> Any:
    """The class or the function that ``encoding`` runs as this crossover or mutation."""
    _populate_defaults()
    operator = _get_registry(f"{_ENCODING_REGISTRY_PREFIX[encoding]}_{kind.upper()}").get(method)
    # A run takes the real-coded ones from the general registry, where a program may have replaced them.
    return get_operator_registry().get(method, operator) if encoding == "real" else operator


def __getattr__(name: str) -> Registry[Any]:
    if name in _REGISTRY_LABELS:
        _populate_defaults()
        return _get_registry(name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "REAL_CROSSOVER_METHODS",
    "REAL_MUTATION_METHODS",
    "THREE_PARENT_REAL_CROSSOVERS",
    "validate_pairwise_real_operators",
    "resolve_prob_expression",
    "apply_mutation_prob_factor",
    "prepare_mutation_params",
    "validate_operator_support",
    "ensure_supported_operator_names",
    "ensure_supported_repair_name",
    "operator_function",
    "operator_names",
    "operator_tables",
    "PERM_CROSSOVER",
    "PERM_MUTATION",
    "BINARY_CROSSOVER",
    "BINARY_MUTATION",
    "INT_CROSSOVER",
    "INT_MUTATION",
    "MIXED_CROSSOVER",
    "MIXED_MUTATION",
]
