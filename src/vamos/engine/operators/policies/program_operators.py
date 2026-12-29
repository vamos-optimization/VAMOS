"""The crossovers and the mutations that a program registers, built and called in the same way for every encoding."""

from __future__ import annotations

import inspect
import math
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Any, cast

import numpy as np
from numpy.typing import NDArray

from vamos.engine.operators.impl.real.utils import with_variation_kernels
from vamos.engine.operators.policies.operator_options import check_constructor_options
from vamos.foundation.exceptions import ConfigurationError

if TYPE_CHECKING:
    from vamos.foundation.kernel.backend import VariationKernels

# What an algorithm offers to the class of an operator, which takes only those that its constructor has.
_CONTEXT = ("allow_inplace", "lower", "upper", "workspace")


class ProgramOperator:
    """A crossover or a mutation of a program, whose result is checked.

    A crossover receives the pairs of parents, with shape ``(pairs, 2, variables)``, and gives as many children; a mutation
    receives the solutions, with shape ``(solutions, variables)``. Without a result, the operator changed them in place.
    A crossover that replaces one of VAMOS with other groups, such as ``pcx``, receives and gives those: ``children`` in each.
    """

    __slots__ = ("kind", "method", "operator", "children")

    def __init__(self, kind: str, method: str, operator: Callable[..., object], children: int = 2) -> None:
        self.kind = kind
        self.method = method
        self.operator = operator
        self.children = children

    def __call__(self, solutions: NDArray[Any], rng: np.random.Generator) -> NDArray[Any]:
        n_var = solutions.shape[-1]
        grouped = self.kind != "crossover" or solutions.ndim == 3
        values = solutions if grouped else solutions.reshape(-1, 2, n_var)
        shape = (len(values), self.children, n_var) if self.kind == "crossover" else values.shape
        returned = self.operator(values, rng)
        result = values if returned is None else np.asarray(returned)
        if result.size != math.prod(shape) or result.shape[-1:] != (n_var,):
            raise ConfigurationError(
                f"The {self.kind} '{self.method}' returned shape {result.shape} for solutions of shape {values.shape}; it has to "
                f"return shape {shape}."
            )
        if not np.can_cast(result.dtype, values.dtype, "same_kind"):
            raise ConfigurationError(f"The {self.kind} '{self.method}' returned {result.dtype} values for {values.dtype} variables.")
        return cast(NDArray[Any], result.reshape(shape if grouped else solutions.shape).astype(values.dtype, copy=False))


def build_program_operator(
    kind: str,
    method: str,
    factory: object,
    options: Mapping[str, Any],
    *,
    default_prob: float | None = None,
    kernels: VariationKernels | None = None,
    children: int = 2,
) -> Callable[..., Any]:
    """The operator that ``factory``, a class or a function, gives with these ``options``.

    ``options`` has the ones of the configuration and what the algorithm offers. The constructor receives the probability,
    ``default_prob`` when the options have none, as ``prob_crossover`` or ``prob_mutation``, or as ``prob``; and the rest of
    the offer if it has a parameter for it.
    """
    if not callable(factory):
        raise ConfigurationError(f"The {kind} '{method}' is registered as {factory!r}, which is not a class or a function.")
    names, any_option = _parameters(factory)
    arguments = dict(options)
    probability = f"prob_{kind}"
    if arguments.get("prob") is not None and probability in arguments:
        raise ValueError(f"Use either 'prob' or '{probability}', not both.")
    prob = arguments.pop("prob", None)
    prob = arguments.pop(probability, default_prob if prob is None else prob)
    for name in (probability, "prob"):
        if name in names or (any_option and name == probability):
            arguments[name] = prob
    for name in _CONTEXT:
        if name in arguments and name not in names and not any_option:
            del arguments[name]
    check_constructor_options(kind, method, factory, arguments)
    arguments = with_variation_kernels(factory, arguments, kernels)
    try:
        operator = factory(**arguments)
    except TypeError as exc:
        raise ConfigurationError(
            f"Failed to initialize {kind} '{method}': {exc}. Register its class, or a function that returns the operator."
        ) from exc
    if not callable(operator):
        raise ConfigurationError(f"The {kind} '{method}' cannot be called with the solutions and a generator.")
    return ProgramOperator(kind, method, operator, children)


def _parameters(factory: Callable[..., object]) -> tuple[frozenset[str], bool]:
    """The names of the parameters, and whether it takes any other option or does not say which ones it takes."""
    try:
        parameters = inspect.signature(factory).parameters
    except (TypeError, ValueError):
        return frozenset(), True
    return frozenset(parameters), any(parameter.kind is parameter.VAR_KEYWORD for parameter in parameters.values())


__all__ = ["ProgramOperator", "build_program_operator"]
