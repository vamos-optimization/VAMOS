"""Random moves of one solution accepted by the Metropolis rule. Development after 1.6.0: new."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from vamos.engine.algorithm.components.move_search import FloatArray, IntArray, MoveSearch
from vamos.foundation.constraints.utils import compute_violation
from vamos.foundation.eval import EvaluationBackend
from vamos.foundation.exceptions import ConfigurationError
from vamos.foundation.kernel.annealing import (
    ACCEPTED,
    CHAMPION,
    CLIMBED,
    COUNTS_LENGTH,
    IMPROVED,
    RECORD_LENGTH,
    RISE,
    TRIED,
    WORSE,
    annealing_loop,
    metropolis,
)
from vamos.foundation.kernel.backend import KernelBackend
from vamos.foundation.kernel.local_moves import Neighborhood

# Evaluations of one call of the loop, which needs three random numbers for each.
_SLICE = 4096


class MetropolisWalk(MoveSearch):
    """A walk over random moves of a neighbourhood, all equally likely, at one temperature at a time.

    A move that does not worsen the solution is made; one that raises its objective by d is made with probability
    exp(-d / T). With constraints, less violation comes first: a move that lowers the violation is made, one that raises
    it is not, and the rule applies to the objective when the violation does not change.

    Each evaluation takes three numbers of ``rng``, so :meth:`run` and a loop of :meth:`ask` and :meth:`tell` with the
    same generator make the same moves. The counts are those of the current temperature.
    """

    def __init__(
        self,
        problem: Any,
        neighborhood: str | Neighborhood,
        *,
        kernel: KernelBackend | None = None,
        eval_strategy: EvaluationBackend | None = None,
        validate: bool = False,
    ) -> None:
        super().__init__(
            problem,
            neighborhood,
            annealing_loop,
            lambda moves: (moves.random_move, moves.apply),
            slice_size=_SLICE,
            record_length=RECORD_LENGTH,
            kernel=kernel,
            eval_strategy=eval_strategy,
            validate=validate,
        )
        self._counts = np.zeros(COUNTS_LENGTH, dtype=np.int64)
        self.set_temperature(np.inf)  # Every move is made.
        self._champion_violation = np.inf
        self._asked: tuple[tuple[int, int], float] | None = None

    @property
    def tried(self) -> int:
        """The moves evaluated at this temperature."""
        return int(self._counts[TRIED])

    @property
    def acceptance(self) -> float:
        """The fraction of the moves evaluated at this temperature that were made."""
        return float(self._counts[ACCEPTED] / max(1, self._counts[TRIED]))

    @property
    def climbed(self) -> bool:
        """Whether a move that worsens the solution was made at this temperature."""
        return bool(self._counts[CLIMBED] > 0)

    @property
    def improved(self) -> bool:
        """Whether this temperature found a solution better than every earlier one since :meth:`start`."""
        return bool(self._counts[IMPROVED] > 0)

    @property
    def mean_rise(self) -> float:
        """The mean increase of the objective among the worsening moves evaluated at this temperature, 0 without any."""
        return float(self._record[RISE] / max(1, self._counts[WORSE]))

    def start(self, x: NDArray[np.generic], objective: float | None = None, constraints: FloatArray | None = None) -> None:
        """Begin to walk from ``x``. Without its ``objective``, evaluate it, which costs one evaluation."""
        super().start(x, objective, constraints)
        self._record[CHAMPION], self._champion_violation = self.objective, self.violation
        self._asked = None

    def set_temperature(self, temperature: float) -> None:
        """Go on at ``temperature``, with its counts at zero."""
        self.temperature = float(temperature)
        self._counts[:] = 0
        self._record[RISE] = 0.0

    def run(self, budget: int, rng: np.random.Generator) -> int:
        """Evaluate ``budget`` random moves and return how many they were."""
        self._current()
        if self._asked is not None:
            raise ConfigurationError("tell() the evaluation of the asked neighbour before run().")
        used = 0
        while used < budget:
            if self._loop is None:
                result = self.eval_strategy.evaluate(self.ask(rng), self.problem)
                self._take(result.F, result.G)
                used += 1
            else:
                used += self._walk(rng.random((min(_SLICE, budget - used), 3)))
        return used

    def ask(self, rng: np.random.Generator) -> IntArray:
        """A random neighbour to evaluate, one row."""
        if self._asked is not None:
            raise ConfigurationError("tell() the evaluation of the asked neighbour before asking for another.")
        X = self.x[None, :]
        u, v, draw = rng.random(3).tolist()
        move = self.neighborhood.random_move(X.shape[1], u, v)
        self.neighborhood.apply(X[0], *move)
        self._asked = move, draw
        return X

    def tell(self, eval_result: Any) -> None:
        """Take the evaluation of the neighbour of the last :meth:`ask`: ``F``, or a result with ``F`` and ``G``."""
        self._take(*self._evaluated(eval_result, 1))

    def _walk(self, draws: FloatArray) -> int:
        used, logged = self._call(
            self._x,
            self._state,
            self._best_x,
            self._counts,
            self._record,
            self.temperature,
            self._gain(),
            draws,
            self._data,
            self._log_at,
            self._log_f,
        )
        self._count(used, logged)
        return int(used)

    def _take(self, F: FloatArray, G: FloatArray | None) -> None:
        """Decide whether to make the evaluated move, as the loop does."""
        assert self._asked is not None
        (move, draw), self._asked = self._asked, None
        violations = compute_violation(G, n=1)
        self._see_moves([move], F, G, violations)
        self.evaluations += 1
        objective, violation = float(F[0, 0]), float(violations[0])
        change, same = objective - self.objective, violation == self.violation
        self._counts[TRIED] += 1
        if (violation, objective) > (self.violation, self.objective):
            self._counts[WORSE] += same
            self._record[RISE] += change if same else 0.0
            if not same or not metropolis(change, self.temperature, draw):
                return
            self._counts[CLIMBED] += 1
        self._counts[ACCEPTED] += 1
        gain = self._gain()
        self._move(move, objective, violation, None if G is None else G[0])
        if violation < self._champion_violation or (violation == self._champion_violation and objective < self._record[CHAMPION] - gain):
            self._record[CHAMPION], self._champion_violation = objective, violation
            self._counts[IMPROVED] += 1


__all__ = ["MetropolisWalk"]
