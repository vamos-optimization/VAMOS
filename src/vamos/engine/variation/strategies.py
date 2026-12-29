"""
Encoding-specific variation wiring.

This module isolates encoding differences (operator registries + call signatures)
behind a small strategy interface so `VariationPipeline` stays simple and
extensible.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol, cast

import numpy as np
from numpy.typing import NDArray

from vamos.engine.operators.impl.real.utils import with_variation_kernels
from vamos.engine.operators.impl.registry import get_operator_registry
from vamos.engine.operators.policies.operator_options import check_discrete_options
from vamos.engine.variation.helpers import (
    BINARY_CROSSOVER,
    BINARY_MUTATION,
    DEFAULT_CROSSOVER_PROB,
    INT_CROSSOVER,
    INT_MUTATION,
    MIXED_CROSSOVER,
    MIXED_MUTATION,
    PERM_CROSSOVER,
    PERM_MUTATION,
    THREE_PARENT_REAL_CROSSOVERS,
)
from vamos.engine.variation.protocol import (
    CrossoverName,
    CrossoverOperator,
    MutationName,
    MutationOperator,
    VariationWorkspaceProtocol,
)
from vamos.foundation.encoding import Encoding
from vamos.foundation.problem.types import ProblemProtocol

if TYPE_CHECKING:
    from vamos.foundation.kernel.backend import VariationKernels


@dataclass(frozen=True)
class VariationContext:
    xl: NDArray[np.generic]
    xu: NDArray[np.generic]
    workspace: VariationWorkspaceProtocol | None
    problem: ProblemProtocol | None
    variation_kernels: VariationKernels | None = None


class EncodingStrategy(Protocol):
    @property
    def encoding(self) -> Encoding: ...

    def parents_per_group(self, cross_method: CrossoverName) -> int: ...

    def children_per_group(self, cross_method: CrossoverName) -> int: ...

    def build_crossover(self, method: CrossoverName, params: dict[str, Any]) -> CrossoverOperator: ...

    def build_mutation(self, method: MutationName, params: dict[str, Any]) -> MutationOperator: ...


class GroupedRealCrossover:
    """Apply a real crossover operator to consecutive parent groups.

    ``operator`` is the configured operator instance, exposed so that callers
    can recognize the operator behind a pipeline.
    """

    __slots__ = ("group_size", "operator")

    def __init__(self, operator: Any, group_size: int) -> None:
        self.operator = operator
        self.group_size = group_size

    def __call__(self, parents: NDArray[np.generic], rng: np.random.Generator) -> NDArray[np.generic]:
        group_size = self.group_size
        n_var = parents.shape[1]
        if parents.shape[0] % group_size != 0:
            usable = (parents.shape[0] // group_size) * group_size
            parents = parents[:usable]
        if parents.size == 0:
            return parents

        groups = parents.reshape(-1, group_size, n_var)
        offspring = cast(NDArray[np.generic], self.operator(groups, rng))
        if offspring.ndim == 3:
            offspring = offspring.reshape(-1, n_var)
        return offspring


class RealMutation:
    """Apply a configured real mutation operator; ``operator`` is that instance."""

    __slots__ = ("operator",)

    def __init__(self, operator: Any) -> None:
        self.operator = operator

    def __call__(self, offspring: NDArray[np.generic], rng: np.random.Generator) -> NDArray[np.generic]:
        return cast(NDArray[np.generic], self.operator(offspring, rng))


@dataclass(frozen=True)
class RealEncodingStrategy:
    ctx: VariationContext
    encoding: Encoding = "real"

    def parents_per_group(self, cross_method: CrossoverName) -> int:
        return 3 if cross_method in THREE_PARENT_REAL_CROSSOVERS else 2

    def children_per_group(self, cross_method: CrossoverName) -> int:
        if cross_method == "de":
            return 1
        if cross_method == "undx":
            return 2
        if cross_method in {"pcx", "simplex"}:
            return 3
        return 2

    def build_crossover(self, method: CrossoverName, params: dict[str, Any]) -> CrossoverOperator:
        registry = get_operator_registry()
        try:
            op_cls = cast(type[Any], registry.get(method))
        except KeyError as exc:
            available = ", ".join(registry.list())
            raise ValueError(f"Unknown real crossover '{method}'. Available: {available}") from exc

        kwargs = dict(params)
        prob = kwargs.pop("prob", None)
        if prob is not None and "prob_crossover" in kwargs:
            raise ValueError("Use either 'prob' or 'prob_crossover', not both.")
        kwargs.setdefault("prob_crossover", DEFAULT_CROSSOVER_PROB if prob is None else float(prob))
        kwargs.setdefault("allow_inplace", True)
        kwargs.setdefault("lower", self.ctx.xl)
        kwargs.setdefault("upper", self.ctx.xu)
        kwargs.setdefault("workspace", self.ctx.workspace)
        with_variation_kernels(op_cls, kwargs, self.ctx.variation_kernels)

        try:
            op = op_cls(**kwargs)
        except TypeError as exc:
            raise ValueError(f"Failed to initialize crossover '{method}' with params {kwargs}. Error: {exc}") from exc

        return GroupedRealCrossover(op, self.parents_per_group(method))

    def build_mutation(self, method: MutationName, params: dict[str, Any]) -> MutationOperator:
        registry = get_operator_registry()
        try:
            op_cls = cast(type[Any], registry.get(method))
        except KeyError as exc:
            available = ", ".join(registry.list())
            raise ValueError(f"Unknown real mutation '{method}'. Available: {available}") from exc

        kwargs = dict(params)
        prob = kwargs.pop("prob", None)
        if prob is not None and "prob_mutation" in kwargs:
            raise ValueError("Use either 'prob' or 'prob_mutation', not both.")
        # Without a probability, 1/n, as in the other encodings and in the algorithms that build their own operators.
        kwargs.setdefault("prob_mutation", 1.0 / np.asarray(self.ctx.xl).size if prob is None else float(prob))
        kwargs.setdefault("lower", self.ctx.xl)
        kwargs.setdefault("upper", self.ctx.xu)
        kwargs.setdefault("workspace", self.ctx.workspace)
        with_variation_kernels(op_cls, kwargs, self.ctx.variation_kernels)

        try:
            op = op_cls(**kwargs)
        except TypeError as exc:
            raise ValueError(f"Failed to initialize mutation '{method}' with params {kwargs}. Error: {exc}") from exc

        return RealMutation(op)


@dataclass(frozen=True)
class PairwiseEncodingStrategy:
    """
    Strategy for encodings with pairwise crossover and in-place mutation functions.

    Handles "binary" and "permutation" which share the same signatures:
    - crossover(X_parents, prob, rng) -> NDArray[np.generic]
    - mutation(X, prob, rng) -> None
    """

    ctx: VariationContext
    encoding: Encoding

    def parents_per_group(self, cross_method: CrossoverName) -> int:
        return 2

    def children_per_group(self, cross_method: CrossoverName) -> int:
        return 2

    def build_crossover(self, method: CrossoverName, params: dict[str, Any]) -> CrossoverOperator:
        registry = PERM_CROSSOVER if self.encoding == "permutation" else BINARY_CROSSOVER
        cross_prob = float(params.get("prob", DEFAULT_CROSSOVER_PROB))
        cross_fn = cast(Any, registry[method])
        check_discrete_options("crossover", method, cross_fn, params)

        compiled = self._compiled()

        def crossover(parents: NDArray[np.generic], rng: np.random.Generator) -> NDArray[np.generic]:
            return cast(NDArray[np.generic], cross_fn(parents, cross_prob, rng, **compiled))

        return crossover

    def _compiled(self) -> dict[str, Any]:
        """The compiled operators that the backend offers, for the operators that take them: those of permutations."""
        kernels = self.ctx.variation_kernels
        return {"kernels": kernels.permutations} if kernels is not None and self.encoding == "permutation" else {}

    def build_mutation(self, method: MutationName, params: dict[str, Any]) -> MutationOperator:
        registry = PERM_MUTATION if self.encoding == "permutation" else BINARY_MUTATION
        mut_prob = float(params.get("prob", 0.0))
        mut_fn = cast(Any, registry[method])
        check_discrete_options("mutation", method, mut_fn, params)
        compiled = self._compiled()

        def mutate(offspring: NDArray[np.generic], rng: np.random.Generator) -> NDArray[np.generic]:
            mut_fn(offspring, mut_prob, rng, **compiled)
            return offspring

        return mutate


@dataclass(frozen=True)
class IntegerEncodingStrategy:
    ctx: VariationContext
    encoding: Encoding = "integer"

    def parents_per_group(self, cross_method: CrossoverName) -> int:
        return 2

    def children_per_group(self, cross_method: CrossoverName) -> int:
        return 2

    def build_crossover(self, method: CrossoverName, params: dict[str, Any]) -> CrossoverOperator:
        cross_prob = float(params.get("prob", DEFAULT_CROSSOVER_PROB))
        cross_fn = cast(Any, INT_CROSSOVER[method])
        check_discrete_options("crossover", method, cross_fn, params)
        if method == "sbx":
            eta = float(params.get("eta", 20.0))
        else:
            eta = None
        xl, xu, compiled = self.ctx.xl, self.ctx.xu, self._compiled()

        def crossover(parents: NDArray[np.generic], rng: np.random.Generator) -> NDArray[np.generic]:
            if eta is not None:
                return cast(NDArray[np.generic], cross_fn(parents, cross_prob, float(eta), xl, xu, rng, **compiled))
            return cast(NDArray[np.generic], cross_fn(parents, cross_prob, rng))

        return crossover

    def _compiled(self) -> dict[str, Any]:
        """The compiled operators that the backend offers, for SBX and the polynomial mutation."""
        kernels = self.ctx.variation_kernels
        return {} if kernels is None else {"kernels": kernels.integers}

    def build_mutation(self, method: MutationName, params: dict[str, Any]) -> MutationOperator:
        mut_prob = float(params.get("prob", 0.0))
        mut_fn = cast(Any, INT_MUTATION[method])
        check_discrete_options("mutation", method, mut_fn, params)
        xl, xu = self.ctx.xl, self.ctx.xu
        last: dict[str, Any] = {}
        if method == "creep":
            step = int(params.get("step", 1))
            extra: float | int | None = step
        elif method in {"pm", "polynomial"}:
            extra = float(params.get("eta", 20.0))
            last = {"min_step": int(params.get("min_step", 0)), **self._compiled()}
        elif method == "gaussian":
            extra = float(params.get("sigma", 1.0))
        else:
            extra = None

        def mutate(offspring: NDArray[np.generic], rng: np.random.Generator) -> NDArray[np.generic]:
            if extra is not None:
                mut_fn(offspring, mut_prob, extra, xl, xu, rng, **last)
            else:
                mut_fn(offspring, mut_prob, xl, xu, rng)
            return offspring

        return mutate


@dataclass(frozen=True)
class MixedEncodingStrategy:
    ctx: VariationContext
    encoding: Encoding = "mixed"

    def parents_per_group(self, cross_method: CrossoverName) -> int:
        return 2

    def children_per_group(self, cross_method: CrossoverName) -> int:
        return 2

    def _merged_spec(self, params: dict[str, Any]) -> dict[str, Any]:
        base_spec = getattr(self.ctx.problem, "mixed_spec", None)
        if base_spec is None:
            raise ValueError("Mixed-encoding problems must define 'mixed_spec'.")
        merged = dict(base_spec)
        for key, value in params.items():
            if key == "prob":
                continue
            merged[key] = value
        return merged

    def build_crossover(self, method: CrossoverName, params: dict[str, Any]) -> CrossoverOperator:
        spec = self._merged_spec(params)
        cross_prob = float(params.get("prob", DEFAULT_CROSSOVER_PROB))
        cross_fn = cast(Any, MIXED_CROSSOVER[method])
        check_discrete_options("crossover", method, cross_fn, params)

        def crossover(parents: NDArray[np.generic], rng: np.random.Generator) -> NDArray[np.generic]:
            return cast(NDArray[np.generic], cross_fn(parents, cross_prob, spec, rng))

        return crossover

    def build_mutation(self, method: MutationName, params: dict[str, Any]) -> MutationOperator:
        spec = self._merged_spec(params)
        mut_prob = float(params.get("prob", 0.0))
        mut_fn = cast(Any, MIXED_MUTATION[method])
        check_discrete_options("mutation", method, mut_fn, params)

        def mutate(offspring: NDArray[np.generic], rng: np.random.Generator) -> NDArray[np.generic]:
            mut_fn(offspring, mut_prob, spec, rng)
            return offspring

        return mutate


def make_encoding_strategy(encoding: Encoding, ctx: VariationContext) -> EncodingStrategy:
    if encoding == "real":
        return RealEncodingStrategy(ctx)
    if encoding == "binary":
        return PairwiseEncodingStrategy(ctx, encoding="binary")
    if encoding == "permutation":
        return PairwiseEncodingStrategy(ctx, encoding="permutation")
    if encoding == "integer":
        return IntegerEncodingStrategy(ctx)
    if encoding == "mixed":
        return MixedEncodingStrategy(ctx)
    raise ValueError(f"Unsupported encoding '{encoding}'.")


__all__ = [
    "EncodingStrategy",
    "GroupedRealCrossover",
    "RealMutation",
    "VariationContext",
    "make_encoding_strategy",
]
