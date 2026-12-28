"""The substrates of CRO-SL: the ways in which a coral that spawns gives a larva (Salcedo-Sanz et al., 2016, section IV)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, TypeAlias

import numpy as np
from numpy.typing import NDArray

from vamos.engine.algorithm.components.operator_variation import build_operator_variation
from vamos.engine.algorithm.components.utils import resolve_bounds_array
from vamos.engine.algorithm.config.crosl import SUBSTRATE_DEFAULTS, Substrate
from vamos.engine.variation.differential import draw_donors
from vamos.engine.variation.helpers import resolve_prob_expression

if TYPE_CHECKING:
    from vamos.foundation.kernel.backend import VariationKernels
    from vamos.foundation.problem.types import ProblemProtocol

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]
LarvaeFn: TypeAlias = Callable[[FloatArray, IntArray, float, np.random.Generator], FloatArray]


@dataclass(frozen=True)
class Layer:
    """A substrate ready to use.

    ``larvae(corals, spawners, progress, rng)`` gives one larva for each group of ``group`` consecutive ``spawners``, rows of
    ``corals``, the variables of the whole reef; ``progress`` is the share of the budget already spent.
    """

    group: int
    larvae: LarvaeFn


def harmony(
    corals: FloatArray,
    spawners: IntArray,
    xl: FloatArray,
    xu: FloatArray,
    rng: np.random.Generator,
    *,
    memory_rate: float,
    adjust_rate: float,
    width: float,
) -> FloatArray:
    """The improvisation of harmony search (Geem et al., 2001), with the reef as its memory.

    Each variable takes the value of a random coral with probability ``memory_rate`` and, if it does, moves up to ``width``
    times its range with probability ``adjust_rate``; otherwise it takes a random value of its range.
    """
    shape = (spawners.shape[0], corals.shape[1])
    larvae = corals[rng.integers(0, corals.shape[0], size=shape), np.arange(shape[1])]
    remembered = rng.random(shape) < memory_rate
    adjusted = rng.random(shape) < adjust_rate
    places = rng.random(shape)
    larvae = np.where(adjusted, larvae + (2.0 * places - 1.0) * width * (xu - xl), larvae)
    return np.where(remembered, larvae, xl + places * (xu - xl))


def differential(corals: FloatArray, spawners: IntArray, rng: np.random.Generator, *, f: float) -> FloatArray:
    """The mutation of differential evolution, ``x1 + f (x2 - x3)``, with three random corals, none of them the spawner."""
    if corals.shape[0] > 3:
        base, plus, minus = draw_donors(corals.shape[0], rng, targets=spawners)
    else:
        base, plus, minus = rng.integers(0, corals.shape[0], size=(3, spawners.shape[0]))
    return corals[base] + f * (corals[plus] - corals[minus])


def cut_points(corals: FloatArray, spawners: IntArray, rng: np.random.Generator, *, points: int) -> FloatArray:
    """The crossover that takes the variables of one parent and of the other in turn, with ``points`` random cuts between them."""
    couples = spawners.shape[0] // 2
    places = corals.shape[1] - 1
    cuts = np.zeros((couples, places + 1), dtype=np.int64)
    points = min(points, places)
    if points:
        # The places of the smallest random numbers are different places, any of them equally likely.
        chosen = np.argpartition(rng.random((couples, places)), points - 1, axis=1)[:, :points]
        np.put_along_axis(cuts, chosen + 1, 1, axis=1)
    from_second = np.cumsum(cuts, axis=1) % 2 == 1
    return np.where(from_second, corals[spawners[1::2]], corals[spawners[::2]])


def gaussian(corals: FloatArray, spawners: IntArray, deviation: FloatArray, rng: np.random.Generator, *, prob: float) -> FloatArray:
    """Normal noise of that ``deviation`` in each variable, with probability ``prob``."""
    larvae = corals[spawners]
    noise = rng.normal(0.0, 1.0, size=larvae.shape) * deviation
    if prob < 1.0:
        noise *= rng.random(larvae.shape) < prob
    return larvae + noise


def build_layer(substrate: Substrate, config: dict[str, Any], problem: ProblemProtocol, kernels: VariationKernels | None) -> Layer:
    """The substrate of a configuration, for a problem. Its larvae are inside the bounds."""
    name, params = substrate
    if name not in SUBSTRATE_DEFAULTS:
        variation = build_operator_variation({**config, "crossover": substrate}, problem, kernels)
        children = variation.children_per_group

        def cross(corals: FloatArray, spawners: IntArray, _: float, rng: np.random.Generator) -> FloatArray:
            # A crossover that makes several children gives the first one.
            return np.asarray(variation.recombine(corals[spawners], rng)[::children], dtype=np.float64)

        return Layer(variation.parents_per_group, cross)

    xl, xu = real_bounds(problem)
    repair = build_operator_variation(config, problem, kernels).repair_op
    assert repair is not None
    own = _own_substrate(name, params, xl, xu)

    def vary(corals: FloatArray, spawners: IntArray, progress: float, rng: np.random.Generator) -> FloatArray:
        return np.asarray(repair(own(corals, spawners, progress, rng), xl, xu, rng), dtype=np.float64)

    return Layer(2 if name in ("two_point", "multi_point") else 1, vary)


def _own_substrate(name: str, params: dict[str, Any], xl: FloatArray, xu: FloatArray) -> LarvaeFn:
    if name == "harmony":
        return lambda corals, spawners, _, rng: harmony(corals, spawners, xl, xu, rng, **params)
    if name == "differential":
        return lambda corals, spawners, _, rng: differential(corals, spawners, rng, **params)
    if name == "gaussian":
        start, end = float(params["start"]), float(params["end"])
        prob = resolve_prob_expression(params["prob"], xl.shape[0], default=1.0)
        return lambda corals, spawners, progress, rng: gaussian(
            corals, spawners, (start + (end - start) * progress) * (xu - xl), rng, prob=prob
        )
    points = 2 if name == "two_point" else int(params["points"])
    return lambda corals, spawners, _, rng: cut_points(corals, spawners, rng, points=points)


def real_bounds(problem: ProblemProtocol) -> tuple[FloatArray, FloatArray]:
    """The bounds of the real variables of ``problem``."""
    xl, xu = resolve_bounds_array(problem, "real")
    return np.asarray(xl, dtype=np.float64), np.asarray(xu, dtype=np.float64)


__all__ = ["Layer", "build_layer", "cut_points", "differential", "gaussian", "harmony", "real_bounds"]
