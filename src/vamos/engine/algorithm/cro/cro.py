"""CRO, coral reefs optimization, for one objective and every encoding.

Reference:
    S. Salcedo-Sanz, J. Del Ser, I. Landa-Torres, S. Gil-Lopez and J. A. Portilla-Figueras, "The Coral Reefs Optimization
    Algorithm: A Novel Metaheuristic for Efficiently Solving Optimization Problems," The Scientific World Journal,
    vol. 2014, art. 739768, 2014, doi:10.1155/2014/739768. Section 3 and Figure 3.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
from numpy.typing import NDArray

from vamos.engine.algorithm.config.cro import CROConfig
from vamos.foundation.constraints.utils import compute_violation

from .base import ReefAlgorithm, ReefState
from .reef import Corals, share

if TYPE_CHECKING:
    from vamos.foundation.kernel.backend import KernelBackend
    from vamos.foundation.problem.types import ProblemProtocol

FloatArray = NDArray[np.float64]


@dataclass
class CROState(ReefState):
    """A CRO run: its reef, and the crossover, the mutation and the repair that make its larvae."""


class CRO(ReefAlgorithm[CROState]):
    """Coral reefs optimization: larvae that fight for the squares of a reef with some of them empty.

    Each step evaluates the larvae of all the corals as one batch: one of each couple of the corals that spawn, by
    crossover, and one of each other coral, by mutation. The larvae settle one after another; then the best corals copy
    themselves, and some of the worst ones may die. The number of corals changes, and with it the evaluations of a step.

    ``config`` is what ``CROConfig.to_dict()`` builds.

    Examples
    --------
    >>> cro = CRO(CROConfig.default(n_var=30).to_dict(), kernel)
    >>> result = cro.run(problem, ("max_evaluations", 25000), seed=1)
    """

    name: ClassVar[str] = "cro"

    def __init__(self, config: dict[str, Any], kernel: KernelBackend | None = None) -> None:
        super().__init__(CROConfig.from_dict(config).to_dict(), kernel)

    def _first_state(self, problem: ProblemProtocol, rng: np.random.Generator, budget: int) -> CROState:
        return CROState(**self._reef_fields(problem, rng, budget))

    def _propose(self, st: CROState) -> NDArray[Any]:
        """The larvae of the corals: those of the couples, then those of the corals on their own."""
        variation = st.variation
        assert variation is not None
        corals = st.X.shape[0]
        order = st.rng.permutation(corals)
        mates = variation.parents_per_group
        spawners = share(float(self.cfg["spawning_fraction"]), corals) // mates * mates
        larvae = []
        if spawners:
            # A crossover that makes several children gives the first one.
            larvae.append(variation.recombine(st.X[order[:spawners]], st.rng)[:: variation.children_per_group])
        if spawners < corals:
            larvae.append(variation.mutate(st.X[order[spawners:]], st.rng))
        return np.concatenate(larvae)

    def _receive(self, st: CROState, X: NDArray[Any], F: FloatArray, G: FloatArray | None) -> bool:
        self._end_step(st, Corals(X, F, G, compute_violation(G, n=X.shape[0])))
        return True


__all__ = ["CRO", "CROState"]
