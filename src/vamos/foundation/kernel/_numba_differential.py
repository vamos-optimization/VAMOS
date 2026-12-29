"""The compiled arithmetic of the vectors that move in a space of real variables: DE, SHADE, L-SHADE and PSO.

The random numbers come drawn from the run's generator, so the engines take the same ones. Each function computes its
expression in the order in which the NumPy reference does, and gives the same floats.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from .numba_ops import njit

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]


@njit(cache=True)
def distinct_donors(draws: IntArray) -> IntArray:
    """The donors of each target vector, a column of ``draws``: see ``vamos.engine.variation.differential.draw_donors``.

    The ``k``-th number of a column is the place of a donor among the vectors that are neither the target nor one of its
    first ``k`` donors.
    """
    count, n = draws.shape
    donors = np.empty((count, n), dtype=np.int64)
    taken = np.empty(count + 1, dtype=np.int64)  # The vectors of this target already taken, in increasing order.
    for target in range(n):
        taken[0] = target
        for k in range(count):
            index = draws[k, target]
            place = 0
            while place <= k and index >= taken[place]:
                index += 1
                place += 1
            donors[k, target] = index
            for later in range(k + 1, place, -1):
                taken[later] = taken[later - 1]
            taken[place] = index
    return donors


@njit(cache=True)
def trial_vectors(
    X: FloatArray,
    archive: FloatArray,
    base: IntArray,
    goal: IntArray,
    plus: IntArray,
    minus: IntArray,
    f: FloatArray,
    cr: FloatArray,
    forced: IntArray,
    uniforms: FloatArray,
    xl: FloatArray,
    xu: FloatArray,
    halfway: bool,
) -> FloatArray:
    """``base + f (goal - base) + f (plus - minus)``, crossed with the target vector, the row of ``X``.

    The first four are rows of ``X``, and ``minus`` goes on into the ``archive``. A negative ``goal`` leaves its term out. A
    variable comes from the mutant when its uniform is below ``cr`` or it is the ``forced`` one. With ``halfway``, a variable
    outside its bounds goes halfway between the bound and the target vector.
    """
    n, n_var = X.shape
    trial = np.empty((n, n_var))
    for i in range(n):
        start, end, away = X[base[i]], X[plus[i]], X[minus[i]] if minus[i] < n else archive[minus[i] - n]
        toward = X[goal[i]] if goal[i] >= 0 else start
        for j in range(n_var):
            if uniforms[i, j] < cr[i] or j == forced[i]:
                value = start[j]
                if goal[i] >= 0:
                    value = value + f[i] * (toward[j] - start[j])
                value = value + f[i] * (end[j] - away[j])
            else:
                value = X[i, j]
            if halfway:
                if value < xl[j]:
                    value = (xl[j] + X[i, j]) / 2.0
                if value > xu[j]:
                    value = (xu[j] + X[i, j]) / 2.0
            trial[i, j] = value
    return trial


@njit(cache=True)
def best_ring_neighbors(objective: FloatArray, violation: FloatArray) -> IntArray:
    """The best of each particle, the one before it and the one after it, by the feasibility rule."""
    n = objective.shape[0]
    best = np.empty(n, dtype=np.int64)
    for i in range(n):
        leader = i
        for other in ((i - 1) % n, (i + 1) % n):
            if violation[other] < violation[leader] or (violation[other] == violation[leader] and objective[other] < objective[leader]):
                leader = other
        best[i] = leader
    return best


@njit(cache=True)
def move_swarm(
    position: FloatArray,
    velocity: FloatArray,
    best: FloatArray,
    attraction: IntArray,
    own: FloatArray,
    social: FloatArray,
    c1: float,
    c2: float,
    constriction: float,
    largest: FloatArray,
    xl: FloatArray,
    xu: FloatArray,
) -> tuple[FloatArray, FloatArray, IntArray]:
    """The positions and the velocities of a swarm after a step, and the particles that are inside the bounds."""
    n, n_var = position.shape
    moved, speed = np.empty((n, n_var)), np.empty((n, n_var))
    inside = np.empty(n, dtype=np.int64)
    count = 0
    for i in range(n):
        leader = best[attraction[i]]
        within = True
        for j in range(n_var):
            x = position[i, j]
            v = velocity[i, j] + c1 * own[i, j] * (best[i, j] - x) + c2 * social[i, j] * (leader[j] - x)
            v = constriction * v
            if v < -largest[j]:
                v = -largest[j]
            elif v > largest[j]:
                v = largest[j]
            x = x + v
            speed[i, j], moved[i, j] = v, x
            within = within and xl[j] <= x <= xu[j]
        if within:
            inside[count] = i
            count += 1
    return moved, speed, inside[:count]


__all__ = ["best_ring_neighbors", "distinct_donors", "move_swarm", "trial_vectors"]
