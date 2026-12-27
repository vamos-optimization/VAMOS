"""
VariationPipeline class leveraging shared registries/helpers.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

import numpy as np
from numpy.typing import NDArray

from vamos.engine.config.variation import ensure_operator_tuple
from vamos.engine.operators.impl.registry import get_operator_registry
from vamos.engine.variation.helpers import (
    apply_mutation_prob_factor,
    prepare_mutation_params,
    resolve_prob_expression,
    validate_operator_support,
)
from vamos.engine.variation.protocol import (
    CrossoverName,
    MutationName,
    RepairConfigValue,
    RepairOperator,
    VariationWorkspaceProtocol,
)
from vamos.engine.variation.strategies import VariationContext, make_encoding_strategy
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
        if self.encoding == "real":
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
        self.crossover_op = None if cross_method is None else strategy.build_crossover(cross_method, cross_params)
        self.mutation_op = strategy.build_mutation(mut_method, mut_params)
        self.repair_op = self._resolve_repair()

    def _resolve_repair(self) -> RepairOperator | None:
        if self.encoding != "real":
            if self.repair_cfg == "auto":
                return None
            raise ValueError("Repair operators are only supported for real encoding.")
        # A name, a (name, params) pair or a mapping with the name: the forms that every algorithm takes.
        method, params = ensure_operator_tuple("clip" if self.repair_cfg == "auto" else self.repair_cfg, key="repair")
        try:
            op_cls = cast(type[Any], get_operator_registry().get(method.lower()))
        except KeyError as exc:
            available = ", ".join(get_operator_registry().list())
            raise ValueError(f"Unknown repair operator '{method}'. Available: {available}") from exc
        try:
            op = op_cls(**params) if params else op_cls()
        except TypeError as exc:
            raise ValueError(f"Failed to initialize repair '{method}' with params {params}. Error: {exc}") from exc
        return cast(RepairOperator, op)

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
