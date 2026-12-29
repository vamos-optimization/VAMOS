"""The repair of the trial vectors of differential evolution for one objective, which DE, SHADE and L-SHADE share."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

from vamos.engine.config.variation import ensure_operator_tuple
from vamos.engine.operators.policies.real_repair import resolve_policy_repair
from vamos.engine.variation.helpers import ensure_supported_repair_name

if TYPE_CHECKING:
    from vamos.engine.variation.protocol import RepairOperator
    from vamos.foundation.kernel.single_objective_kernels import SingleObjectiveKernels

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]


class TrialRepair:
    """Bring trial vectors inside the bounds.

    ``"auto"`` puts a variable outside its bounds halfway between the bound and the value of the target vector (Zhang and
    Sanderson, 2009). A named repair for real variables, or a ``(name, parameters)`` pair, replaces that rule.
    """

    def __init__(self, repair: Any, xl: NDArray[Any], xu: NDArray[Any]) -> None:
        self.xl = np.asarray(xl, dtype=np.float64)
        self.xu = np.asarray(xu, dtype=np.float64)
        self._operator: RepairOperator | None = None
        if (repair or "auto") != "auto":
            name, params = ensure_operator_tuple(repair, key="repair")
            self._operator = resolve_policy_repair("real", (ensure_supported_repair_name("real", name), dict(params)))

    def __call__(self, trial: FloatArray, target: FloatArray, rng: np.random.Generator) -> FloatArray:
        """The trial vectors inside the bounds; ``target`` has the target vector of each one."""
        if self._operator is not None:
            return np.asarray(self._operator(trial, self.xl, self.xu, rng), dtype=np.float64)
        trial = np.where(trial < self.xl, (self.xl + target) / 2.0, trial)
        return np.asarray(np.where(trial > self.xu, (self.xu + target) / 2.0, trial), dtype=np.float64)

    def compiled_trials(
        self,
        kernels: SingleObjectiveKernels,
        X: FloatArray,
        archive: FloatArray,
        donors: tuple[IntArray, IntArray, IntArray, IntArray],
        f: FloatArray,
        cr: FloatArray,
        rng: np.random.Generator,
    ) -> FloatArray:
        """The trial vectors inside the bounds, one for each row of ``X``, from the compiled kernel.

        ``donors`` has the rows of the base, the goal, the vector that adds and the one that takes away; see
        ``vamos.foundation.kernel._numba_differential.trial_vectors``. The draws are those of the binomial crossover.
        """
        n, n_var = X.shape
        forced = rng.integers(0, n_var, size=n, dtype=np.int64)
        uniforms = rng.random((n, n_var))
        halfway = self._operator is None
        X = np.ascontiguousarray(X)
        trial = kernels.trial_vectors(X, archive, *donors, f, cr, forced, uniforms, self.xl, self.xu, halfway)
        return trial if self._operator is None else np.asarray(self._operator(trial, self.xl, self.xu, rng), dtype=np.float64)


__all__ = ["TrialRepair"]
