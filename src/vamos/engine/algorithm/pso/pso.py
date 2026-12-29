"""PSO, particle swarm optimization for one objective, with the standard of Bratton and Kennedy.

References:
    D. Bratton and J. Kennedy, "Defining a Standard for Particle Swarm Optimization," in 2007 IEEE Swarm Intelligence
    Symposium, pp. 120-127, 2007, doi:10.1109/SIS.2007.368035.

    M. Clerc and J. Kennedy, "The Particle Swarm - Explosion, Stability, and Convergence in a Multidimensional Complex
    Space," IEEE Transactions on Evolutionary Computation, vol. 6, no. 1, pp. 58-73, 2002, doi:10.1109/4235.985692.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
from numpy.typing import NDArray

from vamos.engine.algorithm.components.results import wants_population_result
from vamos.engine.algorithm.components.single_objective import SingleObjectiveAlgorithm, SingleObjectiveState, best_row, better
from vamos.engine.algorithm.components.termination import validate_initial_budget
from vamos.engine.algorithm.config.base import normalize_constraint_mode
from vamos.engine.algorithm.config.pso import PSOConfig
from vamos.foundation.constraints.utils import compute_violation

if TYPE_CHECKING:
    from vamos.foundation.kernel.backend import KernelBackend
    from vamos.foundation.problem.types import ProblemProtocol

FloatArray = NDArray[np.float64]

# Moves of the swarm in a row without any particle inside the bounds. Runs from a random start need a few tens at most.
_LONGEST_FLIGHT = 100


def constriction(c1: float, c2: float) -> float:
    """The factor of Clerc and Kennedy that keeps the swarm from exploding, for ``c1 + c2 > 4``: 0.72984 for 2.05 and 2.05."""
    phi = c1 + c2
    return 2 / (phi - 2 + math.sqrt(phi**2 - 4 * phi))


def best_neighbors(f: FloatArray, violation: FloatArray, topology: str) -> NDArray[np.int64]:
    """The particle whose best position attracts each one: the best of itself and its two neighbours in a ring, or of the swarm."""
    n = f.shape[0]
    if topology == "global":
        return np.full(n, np.lexsort((f, violation))[0], dtype=np.int64)
    itself = np.arange(n)
    best = itself.copy()
    for neighbor in (np.roll(itself, 1), np.roll(itself, -1)):
        wins = better(violation[neighbor], f[neighbor], violation[best], f[best])
        best[wins] = neighbor[wins]
    return best


@dataclass
class PSOState(SingleObjectiveState):
    """A PSO run. ``X``, ``F``, ``G`` and ``V`` are the best position that each particle has found.

    ``position`` and ``velocity`` are those of the particles, which may be outside the bounds, and ``inside`` the particles
    of the last move that are not.
    """

    position: FloatArray = field(default_factory=lambda: np.zeros((0, 0)))
    velocity: FloatArray = field(default_factory=lambda: np.zeros((0, 0)))
    inside: NDArray[np.int64] = field(default_factory=lambda: np.zeros(0, dtype=np.int64))
    xl: FloatArray = field(default_factory=lambda: np.zeros(0))
    xu: FloatArray = field(default_factory=lambda: np.zeros(0))


class PSO(SingleObjectiveAlgorithm[PSOState]):
    """The standard particle swarm of Bratton and Kennedy (2007), with the constriction of Clerc and Kennedy (2002).

    Each particle keeps its velocity, multiplied by the constriction factor, and is attracted by the best position it has
    found and by the best one of its neighbours. Every generation moves the whole swarm and evaluates, as one batch, the
    particles within the bounds; the others keep flying, without an evaluation, until the attraction brings them back.
    When the whole swarm has been outside for 100 moves in a row, every particle lands on the bounds that it has passed.
    Constraints follow the feasibility rule. The result is the best position of the swarm.

    ``config`` is what ``PSOConfig.to_dict()`` builds.

    Examples
    --------
    >>> pso = PSO(PSOConfig.default().to_dict(), kernel)
    >>> result = pso.run(problem, ("max_evaluations", 300000), seed=1)
    """

    name: ClassVar[str] = "pso"

    def __init__(self, config: dict[str, Any], kernel: KernelBackend | None = None) -> None:
        super().__init__(PSOConfig.from_dict({"pop_size": PSOConfig.default().pop_size, **config}).to_dict(), kernel)

    def _generation_size(self) -> int | None:
        return None

    def _first_state(self, problem: ProblemProtocol, rng: np.random.Generator, budget: int) -> PSOState:
        size = int(self.cfg["pop_size"])
        validate_initial_budget(budget, size, self.label)
        constraint_mode = normalize_constraint_mode(self.cfg["constraint_mode"])
        rows = self._initial_rows(problem, rng, size, budget, constraint_mode)
        xl, xu = np.asarray(rows.xl, dtype=np.float64), np.asarray(rows.xu, dtype=np.float64)
        X = np.asarray(rows.X, dtype=np.float64)
        return PSOState(
            X=X,
            F=rows.F,
            G=rows.G,
            V=rows.V,
            rng=rng,
            pop_size=size,
            offspring_size=size,
            constraint_mode=constraint_mode,
            n_constraints=0 if rows.G is None else rows.G.shape[1],
            n_eval=rows.evaluations,
            max_evals=budget,
            result_mode=str(self.cfg["result_mode"]),
            position=X,
            velocity=rng.uniform(-0.5, 0.5, size=X.shape) * (xu - xl),
            xl=xl,
            xu=xu,
        )

    def _propose(self, st: PSOState) -> NDArray[Any]:
        for _ in range(_LONGEST_FLIGHT):
            self._move(st)
            if st.inside.size:
                return st.position[st.inside]
        # Around a best position on the bounds of many variables, a particle is outside in some of them at almost every
        # move, so none might ever come back.
        landed = np.clip(st.position, st.xl, st.xu)
        st.velocity = np.where(landed == st.position, st.velocity, 0.0)
        st.position, st.inside = landed, np.arange(st.pop_size)
        return st.position

    def _move(self, st: PSOState) -> None:
        """One step of the swarm: equations 5 and 2 of the standard, with an independent random number for every variable."""
        c1, c2, topology = float(self.cfg["c1"]), float(self.cfg["c2"]), str(self.cfg["topology"])
        largest = float(self.cfg["vmax_fraction"]) * (st.xu - st.xl)
        own, social = st.rng.random((2, *st.X.shape))
        kernels = self.kernel.single_objective_kernels()
        if kernels is not None:
            f, violation = np.ascontiguousarray(st.F[:, 0]), st.V
            leaders = kernels.best_ring_neighbors(f, violation) if topology == "ring" else best_neighbors(f, violation, topology)
            rows = tuple(np.ascontiguousarray(array) for array in (st.position, st.velocity, st.X))
            st.position, st.velocity, st.inside = kernels.move_swarm(
                *rows, leaders, own, social, c1, c2, constriction(c1, c2), largest, st.xl, st.xu
            )
            return
        attraction = st.X[best_neighbors(st.F[:, 0], st.V, topology)]
        velocity = st.velocity + c1 * own * (st.X - st.position) + c2 * social * (attraction - st.position)
        st.velocity = np.clip(constriction(c1, c2) * velocity, -largest, largest)
        st.position = st.position + st.velocity
        st.inside = np.flatnonzero(((st.position >= st.xl) & (st.position <= st.xu)).all(axis=1))

    def _receive(self, st: PSOState, X: NDArray[Any], F: FloatArray, G: FloatArray | None) -> bool:
        V = compute_violation(G, n=X.shape[0])
        moved = st.inside[: X.shape[0]]
        won = better(V, F[:, 0], st.V[moved], st.F[moved, 0])
        rows = moved[won]
        # New arrays: a live callback may keep the rows of an earlier generation.
        st.X, st.F, st.V = st.X.copy(), st.F.copy(), st.V.copy()
        st.X[rows], st.F[rows], st.V[rows] = X[won], F[won], V[won]
        if st.G is not None and G is not None:
            st.G = st.G.copy()
            st.G[rows] = G[won]
        return True

    def _result_rows(self, st: PSOState) -> dict[str, Any]:
        """The best position of the swarm or, with ``result_mode="population"``, that of every particle, which ``population`` has too."""
        population = {"X": st.X.copy(), "F": st.F.copy(), "G": None if st.G is None else st.G.copy()}
        if wants_population_result(st):
            return {**population, "population": population}
        row = [best_row(st.F, st.V)]
        return {**{key: None if rows is None else rows[row] for key, rows in population.items()}, "population": population}


__all__ = ["PSO", "PSOState", "best_neighbors", "constriction"]
