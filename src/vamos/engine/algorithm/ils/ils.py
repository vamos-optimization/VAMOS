"""ILS, iterated local search for one objective.

Reference:
    H. R. Lourenço, O. C. Martin and T. Stützle, "Iterated Local Search," in F. Glover and G. A. Kochenberger (eds.),
    Handbook of Metaheuristics, pp. 321-353, Kluwer, 2003, doi:10.1007/0-306-48056-5_11.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np

from vamos.engine.algorithm.components.iterated_descent import IteratedDescent, IteratedDescentState
from vamos.engine.algorithm.components.move_search import IntArray, Solution
from vamos.engine.algorithm.components.perturbation import perturb
from vamos.engine.algorithm.config.ils import ILSConfig

if TYPE_CHECKING:
    from vamos.foundation.kernel.backend import KernelBackend
    from vamos.foundation.problem.types import ProblemProtocol


class ILS(IteratedDescent[IteratedDescentState]):
    """Iterated local search (Lourenço, Martin and Stützle, 2003).

    It starts with a random solution and descends to a local optimum. Each iteration then changes the current local
    optimum (see :mod:`vamos.engine.algorithm.components.perturbation`), descends from there and decides whether the new
    local optimum becomes the current one. One evaluation is one solution or one move whose objective is computed, made
    or not.

    ``run`` evaluates the moves of a problem with an incremental objective in the kernel. :meth:`ask` gives one whole
    solution at a time; with the same evaluations, it makes the same moves. ``config`` is what ``ILSConfig.to_dict()``
    builds.

    Examples
    --------
    >>> ils = ILS(ILSConfig.default().to_dict(), kernel)
    >>> result = ils.run(problem, ("max_evaluations", 10_000_000), seed=1)
    """

    name: ClassVar[str] = "ils"

    def __init__(self, config: dict[str, Any], kernel: KernelBackend | None = None) -> None:
        self._config = ILSConfig.from_dict(dict(config))
        super().__init__(self._config.to_dict(), kernel)

    def _first_state(self, problem: ProblemProtocol, rng: np.random.Generator, budget: int) -> IteratedDescentState:
        return IteratedDescentState(**self._first_descent(problem, rng, budget))

    def _change(self, st: IteratedDescentState, x: IntArray) -> IntArray:
        name, params = self.cfg["perturbation"]
        return perturb(x, name, int(params.get("strength", 0)), st.rng)

    def _decide(self, st: IteratedDescentState, current: Solution, found: Solution) -> Solution:
        return found if self.cfg["acceptance"] == "random_walk" or found.improves(current) else current


__all__ = ["ILS"]
