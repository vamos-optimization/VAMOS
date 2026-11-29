"""PAES's mutation of a copy of the current solution, one row per step."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

from vamos.engine.operators.impl.real.mutation import PolynomialMutation
from vamos.engine.operators.impl.real.repair import ClampRepair
from vamos.engine.variation.pipeline import VariationPipeline
from vamos.foundation.kernel.operator_primitives import polynomial_mutation_population

if TYPE_CHECKING:
    from vamos.foundation.kernel.paes_kernels import PAESKernels

Mutate = Callable[[NDArray[Any], np.random.Generator], NDArray[Any]]


class PolynomialClipMutation:
    """PAES's default real-coded mutation: polynomial mutation of one row, then clipping to the bounds.

    It reproduces ``VariationPipeline.mutate`` for a polynomial mutation and the clip repair, without
    the checks that the pipeline repeats at every call: the same two draw grids, the mask then the
    deltas; the same arithmetic, compiled when the backend provides PAES kernels and otherwise the
    operator's own (with its compiled kernels when the backend has them); and ``np.clip``.
    """

    def __init__(self, operator: PolynomialMutation, clip_lower: Any, clip_upper: Any, kernels: PAESKernels | None) -> None:
        self.pm_lower = np.ascontiguousarray(operator.lower, dtype=np.float64)
        self.pm_upper = np.ascontiguousarray(operator.upper, dtype=np.float64)
        self.prob = float(operator.prob)
        self.eta = float(operator.eta)
        self.variation_kernels = operator.variation_kernels
        self.clip_lower = np.ascontiguousarray(clip_lower, dtype=np.float64)
        self.clip_upper = np.ascontiguousarray(clip_upper, dtype=np.float64)
        self.kernels = kernels
        self.draws = np.empty((2, self.pm_lower.size), dtype=np.float64)

    def __call__(self, current: NDArray[Any], rng: np.random.Generator) -> NDArray[np.float64]:
        X = np.array(current, dtype=np.float64, order="C")
        if self.kernels is not None:
            # One call draws the two grids in the reference order: the mask, then the deltas.
            rng.random(out=self.draws)
            self.kernels.mutate_polynomial_clip(
                X, self.draws, self.prob, self.eta, self.pm_lower, self.pm_upper, self.clip_lower, self.clip_upper
            )
            return X
        polynomial_mutation_population(
            X,
            rng=rng,
            lower=self.pm_lower,
            upper=self.pm_upper,
            prob_mutation=self.prob,
            eta=self.eta,
            inplace=True,
            kernels=self.variation_kernels,
        )
        np.clip(X, self.clip_lower, self.clip_upper, out=X)
        return X


def build_paes_mutation(pipeline: VariationPipeline, kernels: PAESKernels | None) -> Mutate:
    """The mutation of a PAES run: :class:`PolynomialClipMutation` for its default real-coded mutation, else the pipeline's.

    The pipeline mutates a copy of the current solution, as its operators may work in place.
    """
    operator = getattr(pipeline.mutation_op, "operator", None)
    # Exact types: a subclass of either operator may change what it does.
    repair: object = pipeline.repair_op
    if pipeline.encoding == "real" and type(operator) is PolynomialMutation and operator.workspace is None and type(repair) is ClampRepair:
        return PolynomialClipMutation(operator, pipeline.xl, pipeline.xu, kernels)

    def mutate(current: NDArray[Any], rng: np.random.Generator) -> NDArray[Any]:
        return pipeline.mutate(np.array(current, copy=True), rng)

    return mutate


__all__ = ["Mutate", "PolynomialClipMutation", "build_paes_mutation"]
