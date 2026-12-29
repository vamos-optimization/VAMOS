"""
VariationPipeline class leveraging shared registries/helpers.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

import numpy as np
from numpy.typing import NDArray

from vamos.engine.config.variation import ensure_operator_tuple
from vamos.engine.operators.impl.registry import replaces_vamos_operator
from vamos.engine.operators.policies.program_operators import build_program_operator
from vamos.engine.variation.helpers import (
    DEFAULT_CROSSOVER_PROB,
    apply_mutation_prob_factor,
    prepare_mutation_params,
    program_operator,
    resolve_prob_expression,
    validate_operator_support,
)
from vamos.engine.variation.operator_checks import build_repair
from vamos.engine.variation.protocol import (
    CrossoverName,
    CrossoverOperator,
    MutationName,
    MutationOperator,
    RepairConfigValue,
    RepairOperator,
    VariationWorkspaceProtocol,
)
from vamos.engine.variation.strategies import (
    EncodingStrategy,
    GroupedRealCrossover,
    RealMutation,
    VariationContext,
    make_encoding_strategy,
)
from vamos.foundation.encoding import EncodingLike, normalize_encoding
from vamos.foundation.problem.types import ProblemProtocol

if TYPE_CHECKING:
    from vamos.foundation.kernel.backend import VariationKernels


class VariationPipeline:
    """
    Encapsulates crossover + mutation (+ optional repair) for a given encoding.
    Builds encoding-specific operators that share a common call signature.

    VAMOS 1.5.3: ``cross_method=None`` builds a pipeline that only mutates, for an
    algorithm without recombination such as PAES; its :meth:`mutate` works as usual and
    :meth:`recombine` raises ``RuntimeError``.
    """

    def __init__(
        self,
        *,
        encoding: EncodingLike,
        cross_method: CrossoverName | None,
        cross_params: dict[str, Any],
        mut_method: MutationName,
        mut_params: dict[str, Any],
        xl: NDArray[np.generic],
        xu: NDArray[np.generic],
        workspace: VariationWorkspaceProtocol | None,
        repair_cfg: RepairConfigValue = "auto",
        problem: ProblemProtocol | None = None,
        variation_kernels: VariationKernels | None = None,
    ) -> None:
        self.encoding = normalize_encoding(encoding)
        n_var = int(getattr(problem, "n_var", None) or np.asarray(xl).size)
        # Operators receive numeric probabilities: "k/n" expressions are resolved here.
        cross_params = _with_resolved_prob(cross_params, n_var)
        if self.encoding == "real" or "prob_mutation" in mut_params:
            # The probability may also come as `prob_mutation`, so the strategy sets the default one.
            mut_params = _with_resolved_prob(apply_mutation_prob_factor(mut_params, n_var, None), n_var)
        else:
            mut_params = prepare_mutation_params(mut_params, self.encoding, n_var)
        self.cross_method = cross_method
        self.cross_params = cross_params
        self.mut_method = mut_method
        self.mut_params = mut_params
        self.xl = xl
        self.xu = xu
        self.workspace = workspace
        self.problem = problem
        self.repair_cfg = repair_cfg

        validate_operator_support(self.encoding, cross_method, mut_method)

        ctx = VariationContext(
            xl=xl,
            xu=xu,
            workspace=workspace,
            problem=problem,
            variation_kernels=variation_kernels,
        )
        strategy = make_encoding_strategy(self.encoding, ctx)
        # Without a crossover, each child is the mutation of one parent.
        self.parents_per_group = 1 if cross_method is None else strategy.parents_per_group(cross_method)
        self.children_per_group = 1 if cross_method is None else strategy.children_per_group(cross_method)

        # Build operators
        self.crossover_op = None if cross_method is None else self._build_crossover(cross_method, cross_params, strategy, variation_kernels)
        self.mutation_op = self._build_mutation(mut_method, mut_params, strategy, variation_kernels)
        self.repair_op = self._resolve_repair()

    def _build_crossover(
        self, method: CrossoverName, params: dict[str, Any], strategy: EncodingStrategy, kernels: VariationKernels | None
    ) -> CrossoverOperator:
        registered = program_operator("crossover", method, self.encoding)
        if registered is None:
            return strategy.build_crossover(method, params)
        operator = self._build_registered("crossover", method, registered, params, DEFAULT_CROSSOVER_PROB, kernels)
        return GroupedRealCrossover(operator, self.parents_per_group)

    def _build_mutation(
        self, method: MutationName, params: dict[str, Any], strategy: EncodingStrategy, kernels: VariationKernels | None
    ) -> MutationOperator:
        registered = program_operator("mutation", method, self.encoding)
        if registered is None:
            return strategy.build_mutation(method, params)
        return RealMutation(self._build_registered("mutation", method, registered, params, 1.0 / np.asarray(self.xl).size, kernels))

    def _build_registered(
        self, kind: str, method: str, registered: object, params: dict[str, Any], prob: float, kernels: VariationKernels | None
    ) -> Any:
        """The operator that a program registered, with the probability ``prob`` when the configuration sets none."""
        offer: dict[str, Any] = {"lower": self.xl, "upper": self.xu, "workspace": self.workspace}
        if kind == "crossover":
            offer["allow_inplace"] = True
        checked = self.encoding != "real" or not replaces_vamos_operator(method)
        return build_program_operator(kind, method, registered, {**offer, **params}, default_prob=prob, kernels=kernels, checked=checked)

    def _resolve_repair(self) -> RepairOperator | None:
        if self.encoding != "real":
            if self.repair_cfg == "auto":
                return None
            raise ValueError("Repair operators are only supported for real encoding.")
        # A name, a (name, params) pair or a mapping with the name: the forms that every algorithm takes.
        method, params = ensure_operator_tuple("clip" if self.repair_cfg == "auto" else self.repair_cfg, key="repair")
        return build_repair(method, params)

    def gather_parents(self, population: NDArray[np.generic], parent_idx: NDArray[np.integer[Any]]) -> NDArray[np.generic]:
        if self.workspace is None:
            return cast(NDArray[np.generic], population[parent_idx])
        shape = (parent_idx.size, population.shape[1])
        buffer = self.workspace.request("parent_buffer", shape, population.dtype)
        np.take(population, parent_idx, axis=0, out=buffer)
        return buffer

    def produce_offspring(self, parents: NDArray[np.generic], rng: np.random.Generator) -> NDArray[np.generic]:
        """Crossover, then mutation: :meth:`recombine` followed by :meth:`mutate`."""
        return self.mutate(self.recombine(parents, rng), rng)

    def recombine(self, parents: NDArray[np.generic], rng: np.random.Generator) -> NDArray[np.generic]:
        """Crossover of consecutive groups of ``parents_per_group`` rows, repaired for real encoding.

        The children of each group are consecutive, ``children_per_group`` rows per group, so an
        algorithm can keep some of them before :meth:`mutate`.
        """
        if self.crossover_op is None:
            raise RuntimeError("This variation pipeline only mutates: it was built without a crossover.")
        offspring = self.crossover_op(parents, rng)
        if self.encoding == "real":
            assert self.repair_op is not None
            offspring = self.repair_op(offspring, self.xl, self.xu, rng)
        return offspring

    def mutate(self, offspring: NDArray[np.generic], rng: np.random.Generator) -> NDArray[np.generic]:
        """Mutation of every row, then the repair of real encoding."""
        offspring = self.mutation_op(offspring, rng)
        if self.repair_op is not None:
            offspring = self.repair_op(offspring, self.xl, self.xu, rng)
        return offspring


def _with_resolved_prob(params: dict[str, Any], n_var: int) -> dict[str, Any]:
    """``params`` with a numeric ``prob``; ``"k/n"`` becomes ``k / n_var``."""
    if params.get("prob") is None:
        return params
    return {**params, "prob": resolve_prob_expression(params["prob"], n_var, default=0.0)}


__all__ = ["VariationPipeline"]
