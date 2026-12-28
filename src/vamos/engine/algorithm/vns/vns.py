"""VNS, variable neighbourhood search for one objective.

References:
    N. Mladenović and P. Hansen, "Variable Neighborhood Search," Computers & Operations Research, vol. 24, no. 11,
    pp. 1097-1100, 1997, doi:10.1016/S0305-0548(97)00031-2.

    P. Hansen and N. Mladenović, "Variable Neighborhood Search: Principles and Applications," European Journal of
    Operational Research, vol. 130, no. 3, pp. 449-467, 2001, doi:10.1016/S0377-2217(00)00100-4.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np

from vamos.engine.algorithm.components.iterated_descent import IteratedDescent, IteratedDescentState
from vamos.engine.algorithm.components.move_search import IntArray, Solution
from vamos.engine.algorithm.components.perturbation import perturb
from vamos.engine.algorithm.config.vns import VNSConfig

if TYPE_CHECKING:
    from vamos.foundation.kernel.backend import KernelBackend
    from vamos.foundation.problem.types import ProblemProtocol


@dataclass
class VNSState(IteratedDescentState):
    """A VNS run. ``k`` is the size of the next shaking, from ``k_min`` to ``k_max``."""

    k: int = 1
    k_max: int = 1


class VNS(IteratedDescent[VNSState]):
    """Basic variable neighbourhood search (Mladenović and Hansen, 1997).

    It starts with a random solution and descends to a local optimum. Each iteration then takes a random solution of the
    ``k``-th neighbourhood of the current local optimum, the shaking, and descends from there. When the new local optimum
    is better, it becomes the current one and ``k`` goes back to ``k_min``; when it is not, ``k`` grows by ``k_step``, and
    after ``k_max`` it starts again at ``k_min``. One evaluation is one solution or one move whose objective is computed,
    made or not.

    ``run`` evaluates the moves of a problem with an incremental objective in the kernel. :meth:`ask` gives one whole
    solution at a time; with the same evaluations, it makes the same moves. ``config`` is what ``VNSConfig.to_dict()``
    builds.

    Examples
    --------
    >>> vns = VNS(VNSConfig.default().to_dict(), kernel)
    >>> result = vns.run(problem, ("max_evaluations", 10_000_000), seed=1)
    """

    name: ClassVar[str] = "vns"

    def __init__(self, config: dict[str, Any], kernel: KernelBackend | None = None) -> None:
        self._config = VNSConfig.from_dict(dict(config))
        super().__init__(self._config.to_dict(), kernel)

    def _first_state(self, problem: ProblemProtocol, rng: np.random.Generator, budget: int) -> VNSState:
        fields = self._first_descent(problem, rng, budget)
        k_max = self.cfg["k_max"]
        return VNSState(
            **fields,
            k=self.cfg["k_min"],
            k_max=int(problem.n_var) if k_max is None else k_max,
        )

    def _change(self, st: VNSState, x: IntArray) -> IntArray:
        return perturb(x, self.cfg["shaking"], st.k, st.rng)

    def _decide(self, st: VNSState, current: Solution, found: Solution) -> Solution:
        if st.generation == 0:  # The descent from the first solution, before any shaking.
            return found
        better = found.improves(current)
        st.k += self.cfg["k_step"]
        if better or st.k > st.k_max:
            st.k = self.cfg["k_min"]
        return found if better else current

    def _result_rows(self, st: VNSState) -> dict[str, Any]:
        """The best solution, the current one, and the size of the next shaking."""
        return {**super()._result_rows(st), "k": st.k}


__all__ = ["VNS", "VNSState"]
