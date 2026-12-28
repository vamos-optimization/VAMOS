"""Scalable functions of one objective with bounds and a known optimum.

They are functions f1 to f6 and f8 to f13 of Table II of J. Zhang and A. C. Sanderson, "JADE: Adaptive Differential
Evolution With Optional External Archive," IEEE Transactions on Evolutionary Computation, vol. 13, no. 5, pp. 945-958,
2009, doi:10.1109/TEVC.2009.2014613, with its ranges. Its noisy quartic, f7, is left out: it adds a random number to
every evaluation, so a run could not be reproduced. Development after 1.6.0: new.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import numpy as np
from numpy.typing import NDArray

from vamos.foundation.problem._output import objective_output
from vamos.foundation.problem.base import Problem
from vamos.foundation.problem.optimum import KnownOptimum

FloatArray = NDArray[np.float64]

_SOURCE = "Zhang and Sanderson (2009), Table II"


def _sphere(x: FloatArray) -> FloatArray:
    return np.asarray(np.sum(x**2, axis=1))


def _schwefel222(x: FloatArray) -> FloatArray:
    a = np.abs(x)
    return np.asarray(np.sum(a, axis=1) + np.prod(a, axis=1))


def _schwefel12(x: FloatArray) -> FloatArray:
    return np.asarray(np.sum(np.cumsum(x, axis=1) ** 2, axis=1))


def _schwefel221(x: FloatArray) -> FloatArray:
    return np.asarray(np.max(np.abs(x), axis=1))


def _rosenbrock(x: FloatArray) -> FloatArray:
    return np.asarray(np.sum(100.0 * (x[:, 1:] - x[:, :-1] ** 2) ** 2 + (x[:, :-1] - 1.0) ** 2, axis=1))


def _step(x: FloatArray) -> FloatArray:
    return np.asarray(np.sum(np.floor(x + 0.5) ** 2, axis=1))


def _schwefel226(x: FloatArray) -> FloatArray:
    return np.asarray(np.sum(-x * np.sin(np.sqrt(np.abs(x))), axis=1) + x.shape[1] * 418.98288727243369)


def _rastrigin(x: FloatArray) -> FloatArray:
    return np.asarray(np.sum(x**2 - 10.0 * np.cos(2.0 * np.pi * x) + 10.0, axis=1))


def _ackley(x: FloatArray) -> FloatArray:
    root = np.sqrt(np.mean(x**2, axis=1))
    return np.asarray(-20.0 * np.exp(-0.2 * root) - np.exp(np.mean(np.cos(2.0 * np.pi * x), axis=1)) + 20.0 + math.e)


def _griewank(x: FloatArray) -> FloatArray:
    index = np.sqrt(np.arange(1, x.shape[1] + 1, dtype=np.float64))
    return np.asarray(np.sum(x**2, axis=1) / 4000.0 - np.prod(np.cos(x / index), axis=1) + 1.0)


def _penalty(x: FloatArray, a: float) -> FloatArray:
    """The sum of u(x_i, a, 100, 4), which is positive outside [-a, a]."""
    return np.asarray(100.0 * np.sum(np.maximum(np.abs(x) - a, 0.0) ** 4, axis=1))


def _penalized1(x: FloatArray) -> FloatArray:
    y = 1.0 + (x + 1.0) / 4.0
    inner = np.sum((y[:, :-1] - 1.0) ** 2 * (1.0 + 10.0 * np.sin(np.pi * y[:, 1:]) ** 2), axis=1)
    ends = 10.0 * np.sin(np.pi * y[:, 0]) ** 2 + (y[:, -1] - 1.0) ** 2
    return np.asarray(np.pi / x.shape[1] * (ends + inner) + _penalty(x, 10.0))


def _penalized2(x: FloatArray) -> FloatArray:
    inner = np.sum((x[:, :-1] - 1.0) ** 2 * (1.0 + np.sin(3.0 * np.pi * x[:, 1:]) ** 2), axis=1)
    last = (x[:, -1] - 1.0) ** 2 * (1.0 + np.sin(2.0 * np.pi * x[:, -1]) ** 2)
    return np.asarray(0.1 * (np.sin(3.0 * np.pi * x[:, 0]) ** 2 + inner + last) + _penalty(x, 5.0))


# Name: function, half-width of its symmetric range, fewest variables.
_FUNCTIONS: dict[str, tuple[Callable[[FloatArray], FloatArray], float, int]] = {
    "sphere": (_sphere, 100.0, 1),
    "schwefel222": (_schwefel222, 10.0, 1),
    "schwefel12": (_schwefel12, 100.0, 1),
    "schwefel221": (_schwefel221, 100.0, 1),
    "rosenbrock": (_rosenbrock, 30.0, 2),
    "step": (_step, 100.0, 1),
    "schwefel226": (_schwefel226, 500.0, 1),
    "rastrigin": (_rastrigin, 5.12, 1),
    "ackley": (_ackley, 32.0, 1),
    "griewank": (_griewank, 600.0, 1),
    "penalized1": (_penalized1, 50.0, 1),
    "penalized2": (_penalized2, 50.0, 1),
}


def single_objective_function_names() -> tuple[str, ...]:
    """The names that :class:`SingleObjectiveFunction` takes."""
    return tuple(_FUNCTIONS)


class SingleObjectiveFunction(Problem):
    """A scalable function of one objective, by name, whose optimal value is 0."""

    def __init__(self, name: str, n_var: int = 30) -> None:
        if name not in _FUNCTIONS:
            raise ValueError(f"Unknown function '{name}'. Available: {', '.join(_FUNCTIONS)}.")
        self._function, width, fewest = _FUNCTIONS[name]
        if n_var < fewest:
            raise ValueError(f"The function '{name}' needs n_var >= {fewest}, got {n_var}.")
        self.name = name
        self.n_var = int(n_var)
        self.n_obj = 1
        self.xl = -width
        self.xu = width
        self.encoding = "real"
        self.known_optimum = KnownOptimum(0.0, _SOURCE)

    def evaluate(self, X: np.ndarray[Any, Any], out: dict[str, np.ndarray[Any, Any]]) -> None:
        F = objective_output(out, len(X), 1)
        F[:, 0] = self._function(np.asarray(X, dtype=np.float64))


__all__ = ["SingleObjectiveFunction", "single_objective_function_names"]
