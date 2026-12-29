"""The options that each operator takes: the parameters of the class of a real-coded one, and a table for the others."""

from __future__ import annotations

import inspect
from collections.abc import Callable, Mapping
from functools import partial
from typing import Any

import numpy as np

from vamos.engine.operators.impl.integer import (
    creep_mutation,
    gaussian_integer_mutation,
    integer_polynomial_mutation,
    integer_sbx_crossover,
)
from vamos.engine.operators.impl.mixed import mixed_crossover, mixed_mutation
from vamos.engine.operators.policies.operator_names import suggested_option
from vamos.foundation.checks import check_finite, check_options, check_positive_int

#: MOEA/D's DE crossover.
DE_CROSSOVER_OPTIONS = ("cr", "f", "scheme", "base", "CR", "F")
#: The options of every mutation that set ``prob`` as a number of variables.
MUTATION_FACTOR_OPTIONS = ("prob_factor", "mutation_prob_factor")
#: SMPSO's polynomial mutation.
POLYNOMIAL_MUTATION_OPTIONS = ("prob", "eta", *MUTATION_FACTOR_OPTIONS)

# What an algorithm passes to the class of a real-coded operator: its messages do not list them.
_CONTEXT = ("lower", "upper", "workspace", "allow_inplace", "variation_kernels", "rng")
_PROBABILITIES = ("prob_crossover", "prob_mutation")

# A configuration can also replace the segments that the problem's ``mixed_spec`` describes.
_MIXED_LAYOUT = (
    "perm_idx",
    "real_idx",
    "int_idx",
    "cat_idx",
    "real_lower",
    "real_upper",
    "int_lower",
    "int_upper",
    "cat_cardinality",
)
# The options of the discrete and mixed operators besides ``prob``, which all of them take.
_DISCRETE_OPTIONS: dict[Callable[..., Any], tuple[str, ...]] = {
    integer_sbx_crossover: ("eta",),
    integer_polynomial_mutation: ("eta", "min_step"),
    creep_mutation: ("step",),
    gaussian_integer_mutation: ("sigma",),
    mixed_crossover: (
        "perm_crossover",
        "real_crossover",
        "int_crossover",
        "cat_crossover",
        "perm_crossover_prob",
        "real_crossover_prob",
        "int_crossover_prob",
        "cat_crossover_prob",
        "int_crossover_eta",
        *_MIXED_LAYOUT,
    ),
    mixed_mutation: (
        "perm_mutation",
        "real_mutation",
        "int_mutation",
        "cat_mutation",
        "perm_mutation_prob",
        "real_mutation_prob",
        "int_mutation_prob",
        "cat_mutation_prob",
        "real_mutation_sigma",
        "real_mutation_sigma_factor",
        "real_mutation_eta",
        "int_mutation_step",
        "int_mutation_eta",
        *_MIXED_LAYOUT,
    ),
}
# The options that are integers of at least 1, and the domain of the other numbers. The configuration
# checks ``prob``, which can also be an expression such as "1/n".
_COUNTS = ("step", "int_mutation_step")
_DOMAINS: dict[str, dict[str, Any]] = {
    "eta": {"minimum": 0.0},
    "sigma": {"minimum": 0.0},
    "perm_crossover_prob": {"minimum": 0.0, "maximum": 1.0},
    "real_crossover_prob": {"minimum": 0.0, "maximum": 1.0},
    "int_crossover_prob": {"minimum": 0.0, "maximum": 1.0},
    "cat_crossover_prob": {"minimum": 0.0, "maximum": 1.0},
    "int_crossover_eta": {"minimum": 0.0},
    "perm_mutation_prob": {"minimum": 0.0, "maximum": 1.0},
    "real_mutation_prob": {"minimum": 0.0, "maximum": 1.0},
    "int_mutation_prob": {"minimum": 0.0, "maximum": 1.0},
    "cat_mutation_prob": {"minimum": 0.0, "maximum": 1.0},
    "real_mutation_sigma_factor": {"minimum": 0.0},
    "real_mutation_eta": {"minimum": 0.0, "strict": True},
    "int_mutation_eta": {"minimum": 0.0, "strict": True},
}


def constructor_options(operator: Any) -> tuple[tuple[str, ...], tuple[str, ...] | None]:
    """The options of the class of a real-coded operator: those that a configuration sets, ``prob`` first, and all it accepts.

    The configurations name ``prob`` the probability that the classes call ``prob_crossover`` or ``prob_mutation``, a name
    that they accept too. ``None`` stands for a class that accepts any option, with ``**options``, or that does not say which
    ones it accepts, as those of a program can.
    """
    try:
        parameters = inspect.signature(operator).parameters
    except (TypeError, ValueError):
        return (), None
    names = tuple(name for name, parameter in parameters.items() if parameter.kind is not parameter.VAR_KEYWORD)
    probability = ("prob",) if any(name in names for name in _PROBABILITIES) else ()
    listed = (*probability, *(name for name in names if name not in _CONTEXT and name not in _PROBABILITIES))
    return listed, (*probability, *names) if len(names) == len(parameters) else None


def discrete_options(operator: Callable[..., Any]) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """The same for a discrete or mixed operator, whose accepted options may replace the segments of the problem."""
    accepted = ("prob", *_DISCRETE_OPTIONS.get(operator, ()))
    return tuple(name for name in accepted if name not in _MIXED_LAYOUT), accepted


def check_constructor_options(kind: str, method: str, operator: Any, params: Mapping[str, Any]) -> None:
    """Raise ``ConfigurationError`` for a parameter that the class of a real-coded operator does not have."""
    listed, accepted = constructor_options(operator)
    if accepted is None:
        return
    check_options(
        f"{method} {kind}",
        params,
        accepted,
        listed=", ".join(listed) or "none",
        suggest=lambda name, _: suggested_option(kind, name, listed),
    )


def check_discrete_options(kind: str, method: str, operator: Callable[..., Any], params: Mapping[str, Any]) -> None:
    """Raise ``ConfigurationError`` for an option that a discrete or mixed ``operator`` does not take, or an impossible value."""
    check_options(f"{method} {kind}", params, discrete_options(operator)[1], suggest=partial(suggested_option, kind))
    for key, value in params.items():
        field = f"{method} {kind} {key}"
        if key in _COUNTS:
            check_positive_int(field, value)
        elif key == "min_step":
            check_positive_int(field, value, or_zero=True)
        elif key in _DOMAINS:
            check_finite(field, value, **_DOMAINS[key])
        elif key == "real_mutation_sigma" and value is not None:  # one for all the variables, or one per variable
            for sigma in np.atleast_1d(value).tolist():
                check_finite(field, sigma, minimum=0.0)


def check_de_options(method: str, params: Mapping[str, Any]) -> None:
    """Raise ``ConfigurationError`` for an option that MOEA/D's DE crossover does not take, or an invalid ``f``."""
    check_options(f"{method} crossover", params, DE_CROSSOVER_OPTIONS)
    for key in ("f", "F"):
        if key in params:
            check_finite(f"crossover {method!r} parameter {key}", params[key], minimum=0.0)


__all__ = [
    "DE_CROSSOVER_OPTIONS",
    "MUTATION_FACTOR_OPTIONS",
    "POLYNOMIAL_MUTATION_OPTIONS",
    "check_constructor_options",
    "check_de_options",
    "check_discrete_options",
    "constructor_options",
    "discrete_options",
]
