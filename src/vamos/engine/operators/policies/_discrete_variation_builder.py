"""Shared helpers for discrete and mixed variation-policy assembly."""

from __future__ import annotations

from collections.abc import Callable, Container, Mapping
from typing import TYPE_CHECKING, Any, TypeAlias, cast

import numpy as np
from numpy.typing import NDArray

from vamos.engine.config.variation import encoding_operators
from vamos.engine.operators.impl.integer import (
    creep_mutation,
    gaussian_integer_mutation,
    integer_polynomial_mutation,
    integer_sbx_crossover,
)
from vamos.engine.operators.impl.mixed import mixed_crossover, mixed_mutation
from vamos.engine.operators.policies.discrete_operator_maps import (
    BINARY_CROSSOVER_COMMON,
    BINARY_MUTATION_COMMON,
    INT_CROSSOVER_COMMON,
    INT_MUTATION_COMMON,
    PERM_CROSSOVER_COMMON,
    PERM_MUTATION_COMMON,
    BinaryCrossoverOp,
    BinaryMutationOp,
    IntCrossoverOp,
    IntMutationOp,
    PermCrossoverOp,
    PermMutationOp,
)
from vamos.engine.operators.policies.operator_options import check_discrete_options
from vamos.engine.operators.policies.program_operators import build_program_operator
from vamos.engine.variation.helpers import (
    DEFAULT_CROSSOVER_PROB,
    apply_mutation_prob_factor,
    program_operator,
    resolve_prob_expression,
    unsupported_operator_error,
)
from vamos.engine.variation.protocol import RepairConfigValue
from vamos.foundation.encoding import EncodingLike, normalize_encoding

if TYPE_CHECKING:
    from vamos.foundation.kernel.backend import VariationKernels

VariationFn: TypeAlias = Callable[..., NDArray[np.generic]]
RealOperatorBuilder: TypeAlias = Callable[
    [
        str,
        dict[str, Any],
        str,
        dict[str, Any],
        int,
        NDArray[np.generic],
        NDArray[np.generic],
        np.random.Generator,
        RepairConfigValue,
        "VariationKernels | None",
    ],
    tuple[VariationFn, VariationFn],
]


def unpack_variation_methods(
    config: Mapping[str, Any],
    *,
    default_crossover: str = "sbx",
    default_mutation: str = "polynomial",
) -> tuple[str, dict[str, Any], str, dict[str, Any]]:
    cross_method, cross_params = _normalize_operator_entry(config.get("crossover", (default_crossover, {})), default_crossover)
    mut_method, mut_params = _normalize_operator_entry(config.get("mutation", (default_mutation, {})), default_mutation)
    return cross_method, cross_params, mut_method, mut_params


def build_discrete_variation_operators(
    *,
    config: Mapping[str, Any],
    algorithm_label: str,
    encoding: EncodingLike,
    n_var: int,
    xl: NDArray[np.generic],
    xu: NDArray[np.generic],
    rng: np.random.Generator,
    real_builder: RealOperatorBuilder,
    mixed_spec: dict[str, NDArray[np.generic]] | None = None,
    binary_crossover: Mapping[str, BinaryCrossoverOp] = BINARY_CROSSOVER_COMMON,
    binary_mutation: Mapping[str, BinaryMutationOp] = BINARY_MUTATION_COMMON,
    integer_crossover: Mapping[str, IntCrossoverOp] = INT_CROSSOVER_COMMON,
    integer_mutation: Mapping[str, IntMutationOp] = INT_MUTATION_COMMON,
    permutation_crossover: Mapping[str, PermCrossoverOp] = PERM_CROSSOVER_COMMON,
    permutation_mutation: Mapping[str, PermMutationOp] = PERM_MUTATION_COMMON,
    variation_kernels: VariationKernels | None = None,
) -> tuple[VariationFn, VariationFn]:
    cross_method, cross_params, mut_method, mut_params = unpack_variation_methods(config)
    mut_params = apply_mutation_prob_factor(mut_params, n_var, config.get("mutation_prob_factor"))

    normalized = normalize_encoding(encoding)
    repair_cfg = cast(RepairConfigValue, config.get("repair", "auto"))
    if normalized == "real":
        return real_builder(cross_method, cross_params, mut_method, mut_params, n_var, xl, xu, rng, repair_cfg, variation_kernels)
    if repair_cfg != "auto":
        raise ValueError("Repair operators are only supported for real encoding.")
    bounds = {"lower": xl, "upper": xu}
    own_crossover = own_mutation = None
    # The default operators take the place of those that a program registers while VAMOS builds the others.
    registered = program_operator("crossover", cross_method, normalized)
    if registered is not None:
        options = {"allow_inplace": True, **bounds, **cross_params}
        own_crossover = _registered("crossover", cross_method, registered, options, DEFAULT_CROSSOVER_PROB, n_var, rng)
        cross_method, cross_params = encoding_operators(normalized)[0]
    registered = program_operator("mutation", mut_method, normalized)
    if registered is not None:
        own_mutation = _registered("mutation", mut_method, registered, {**bounds, **mut_params}, 1.0 / max(1, n_var), n_var, rng)
        mut_method, mut_params = encoding_operators(normalized)[1]
    if normalized == "binary":
        crossover, mutation = _build_binary_operators(
            algorithm_label,
            cross_method,
            cross_params,
            mut_method,
            mut_params,
            n_var,
            rng,
            binary_crossover,
            binary_mutation,
        )
    elif normalized == "integer":
        crossover, mutation = _build_integer_operators(
            algorithm_label,
            cross_method,
            cross_params,
            mut_method,
            mut_params,
            n_var,
            xl,
            xu,
            rng,
            integer_crossover,
            integer_mutation,
        )
    elif normalized == "permutation":
        crossover, mutation = _build_permutation_operators(
            algorithm_label,
            cross_method,
            cross_params,
            mut_method,
            mut_params,
            n_var,
            rng,
            permutation_crossover,
            permutation_mutation,
        )
    else:
        if mixed_spec is None:
            raise ValueError(f"{algorithm_label} mixed encoding requires problem.mixed_spec.")
        crossover, mutation = _build_mixed_operators(
            algorithm_label,
            cross_method,
            cross_params,
            mut_method,
            mut_params,
            n_var,
            mixed_spec,
            rng,
        )
    return own_crossover or crossover, own_mutation or mutation


def _registered(
    kind: str, method: str, factory: object, options: dict[str, Any], default_prob: float, n_var: int, rng: np.random.Generator
) -> VariationFn:
    """The operator that a program registered, with the call of the others."""
    if options.get("prob") is not None:
        options["prob"] = resolve_prob_expression(options["prob"], n_var, default_prob)
    operator = build_program_operator(kind, method, factory, options, default_prob=default_prob)

    def vary(solutions: NDArray[np.generic], _rng: np.random.Generator = rng) -> NDArray[np.generic]:
        return cast(NDArray[np.generic], operator(solutions, _rng))

    return vary


def _normalize_operator_entry(value: Any, default_method: str) -> tuple[str, dict[str, Any]]:
    if isinstance(value, tuple):
        method, params = value
        return str(method).lower(), dict(params) if params else {}
    return default_method, dict(value or {})


def _check_names(encoding: str, algorithm_label: str, crossover: tuple[str, Container[str]], mutation: tuple[str, Container[str]]) -> None:
    for kind, (method, names) in (("crossover", crossover), ("mutation", mutation)):
        if method not in names:
            raise unsupported_operator_error(kind, method, encoding, algorithm=algorithm_label)


def _build_binary_operators(
    algorithm_label: str,
    cross_method: str,
    cross_params: dict[str, Any],
    mut_method: str,
    mut_params: dict[str, Any],
    n_var: int,
    rng: np.random.Generator,
    crossover_map: Mapping[str, BinaryCrossoverOp],
    mutation_map: Mapping[str, BinaryMutationOp],
) -> tuple[VariationFn, VariationFn]:
    _check_names("binary", algorithm_label, (cross_method, crossover_map), (mut_method, mutation_map))

    cross_fn = crossover_map[cross_method]
    check_discrete_options("crossover", cross_method, cross_fn, cross_params)
    cross_prob = float(cross_params.get("prob", 0.9))
    mut_fn = mutation_map[mut_method]
    check_discrete_options("mutation", mut_method, mut_fn, mut_params)
    mut_prob = resolve_prob_expression(mut_params.get("prob"), n_var, 1.0 / max(1, n_var))

    def crossover(parents: NDArray[np.generic], _rng: np.random.Generator = rng) -> NDArray[np.generic]:
        return cross_fn(parents, cross_prob, _rng)

    def mutation(X_child: NDArray[np.generic], _rng: np.random.Generator = rng) -> NDArray[np.generic]:
        mut_fn(X_child, mut_prob, _rng)
        return X_child

    return crossover, mutation


def _build_integer_operators(
    algorithm_label: str,
    cross_method: str,
    cross_params: dict[str, Any],
    mut_method: str,
    mut_params: dict[str, Any],
    n_var: int,
    xl: NDArray[np.generic],
    xu: NDArray[np.generic],
    rng: np.random.Generator,
    crossover_map: Mapping[str, IntCrossoverOp],
    mutation_map: Mapping[str, IntMutationOp],
) -> tuple[VariationFn, VariationFn]:
    _check_names("integer", algorithm_label, (cross_method, crossover_map), (mut_method, mutation_map))

    cross_fn = crossover_map[cross_method]
    check_discrete_options("crossover", cross_method, cross_fn, cross_params)
    cross_prob = float(cross_params.get("prob", 0.9))
    mut_fn = mutation_map[mut_method]
    check_discrete_options("mutation", mut_method, mut_fn, mut_params)
    mut_prob = resolve_prob_expression(mut_params.get("prob"), n_var, 1.0 / max(1, n_var))
    step = int(mut_params.get("step", 1))

    if cross_fn is integer_sbx_crossover:
        cross_eta = float(cross_params.get("eta", 20.0))

        def crossover(parents: NDArray[np.generic], _rng: np.random.Generator = rng) -> NDArray[np.generic]:
            return integer_sbx_crossover(parents, cross_prob, cross_eta, xl, xu, _rng)

    else:

        def crossover(parents: NDArray[np.generic], _rng: np.random.Generator = rng) -> NDArray[np.generic]:
            return cross_fn(parents, cross_prob, _rng)

    if mut_fn is creep_mutation:

        def mutation(X_child: NDArray[np.generic], _rng: np.random.Generator = rng) -> NDArray[np.generic]:
            creep_mutation(X_child, mut_prob, step, xl, xu, _rng)
            return X_child

    elif mut_fn is integer_polynomial_mutation:
        mut_eta = float(mut_params.get("eta", 20.0))
        min_step = int(mut_params.get("min_step", 0))

        def mutation(X_child: NDArray[np.generic], _rng: np.random.Generator = rng) -> NDArray[np.generic]:
            integer_polynomial_mutation(X_child, mut_prob, mut_eta, xl, xu, _rng, min_step)
            return X_child

    elif mut_fn is gaussian_integer_mutation:
        sigma = float(mut_params.get("sigma", 1.0))

        def mutation(X_child: NDArray[np.generic], _rng: np.random.Generator = rng) -> NDArray[np.generic]:
            gaussian_integer_mutation(X_child, mut_prob, sigma, xl, xu, _rng)
            return X_child

    else:

        def mutation(X_child: NDArray[np.generic], _rng: np.random.Generator = rng) -> NDArray[np.generic]:
            mut_fn(X_child, mut_prob, xl, xu, _rng)
            return X_child

    return crossover, mutation


def _build_permutation_operators(
    algorithm_label: str,
    cross_method: str,
    cross_params: dict[str, Any],
    mut_method: str,
    mut_params: dict[str, Any],
    n_var: int,
    rng: np.random.Generator,
    crossover_map: Mapping[str, PermCrossoverOp],
    mutation_map: Mapping[str, PermMutationOp],
) -> tuple[VariationFn, VariationFn]:
    _check_names("permutation", algorithm_label, (cross_method, crossover_map), (mut_method, mutation_map))

    cross_fn = crossover_map[cross_method]
    check_discrete_options("crossover", cross_method, cross_fn, cross_params)
    cross_prob = float(cross_params.get("prob", 0.9))
    mut_fn = mutation_map[mut_method]
    check_discrete_options("mutation", mut_method, mut_fn, mut_params)
    mut_prob = resolve_prob_expression(mut_params.get("prob"), n_var, 1.0 / max(1, n_var))

    def crossover(parents: NDArray[np.generic], _rng: np.random.Generator = rng) -> NDArray[np.generic]:
        flat_shape = parents.shape
        parents_flat = parents.reshape(-1, flat_shape[-1])
        offspring_flat = cross_fn(parents_flat, cross_prob, _rng)
        return offspring_flat.reshape(flat_shape)

    def mutation(X_child: NDArray[np.generic], _rng: np.random.Generator = rng) -> NDArray[np.generic]:
        mut_fn(X_child, mut_prob, _rng)
        return X_child

    return crossover, mutation


def _build_mixed_operators(
    algorithm_label: str,
    cross_method: str,
    cross_params: dict[str, Any],
    mut_method: str,
    mut_params: dict[str, Any],
    n_var: int,
    mixed_spec: dict[str, NDArray[np.generic]],
    rng: np.random.Generator,
) -> tuple[VariationFn, VariationFn]:
    _check_names("mixed", algorithm_label, (cross_method, {"mixed", "uniform"}), (mut_method, {"mixed", "gaussian"}))
    check_discrete_options("crossover", cross_method, mixed_crossover, cross_params)
    check_discrete_options("mutation", mut_method, mixed_mutation, mut_params)

    cross_prob = float(cross_params.get("prob", 0.9))
    mut_prob = resolve_prob_expression(mut_params.get("prob"), n_var, 1.0 / max(1, n_var))
    # The configuration's segment settings (perm_crossover, real_mutation_prob, ...) join the problem's
    # segment layout, as in the variation pipeline's mixed strategy; without them, the default mixed operators run.
    cross_spec = {**mixed_spec, **{key: value for key, value in cross_params.items() if key != "prob"}}
    mut_spec = {**mixed_spec, **{key: value for key, value in mut_params.items() if key != "prob"}}

    def crossover(parents: NDArray[np.generic], _rng: np.random.Generator = rng) -> NDArray[np.generic]:
        parent_shape = parents.shape
        parents_flat = parents.reshape(-1, parent_shape[-1])
        offspring_flat = mixed_crossover(parents_flat, cross_prob, cross_spec, _rng)
        return offspring_flat.reshape(parent_shape)

    def mutation(X_child: NDArray[np.generic], _rng: np.random.Generator = rng) -> NDArray[np.generic]:
        mixed_mutation(X_child, mut_prob, mut_spec, _rng)
        return X_child

    return crossover, mutation


__all__ = [
    "VariationFn",
    "build_discrete_variation_operators",
    "unpack_variation_methods",
]
