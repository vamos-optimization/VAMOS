"""C-TAEA's archive updates written as plain loops, to check VAMOS's array code against.

They follow algorithms 2 and 3 of Li et al. (2019). ``port=True`` takes the choices of jMetal's port, on
which the fixture ``data/ctaea_jmetal_archives.json`` was recorded, and of VAMOS 1.6.0 and earlier. They
differ from VAMOS's in three points:

- the ideal point of the Tchebycheff function: in the port, the minimum of the few solutions compared
  each time; in the paper and VAMOS, that of the solutions associated with the subregions, which are the
  fronts admitted before the truncation of the convergence archive starts, or all the candidates of the
  diversity archive;
- the subregions in that truncation: the port associates the objectives normalized with the ideal and
  nadir points of the solutions left; VAMOS, the objectives as they are, unless ``normalize``;
- the distance between two equal solutions, zero: the port ignores it, while in the paper and VAMOS they
  are the closest ones.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

Vector = Sequence[float]


def _dot(a: Vector, b: Vector) -> float:
    # Not sum(), which rounds differently since Python 3.12: the ties would not be jMetal's.
    total = 0.0
    for x, y in zip(a, b):
        total += x * y
    return total


def _distance(a: Vector, b: Vector) -> float:
    difference = [x - y for x, y in zip(a, b)]
    return math.sqrt(_dot(difference, difference))


def _region(f: Vector, weights: Sequence[Vector]) -> int:
    best, largest = 0, -math.inf
    for k, w in enumerate(weights):
        norms = math.sqrt(_dot(f, f)) * math.sqrt(_dot(w, w))
        cosine = _dot(f, w) / norms if norms else math.nan
        if cosine > largest:
            best, largest = k, cosine
    return best


def _ideal(rows: Sequence[Vector]) -> list[float]:
    return [min(column) for column in zip(*rows)]


def _tchebycheff(f: Vector, weights: Sequence[Vector], ideal: Vector) -> float:
    return max(abs(v - z) / w for v, z, w in zip(f, ideal, weights[_region(f, weights)]))


def _dominates(a: Vector, b: Vector) -> bool:
    return all(x <= y for x, y in zip(a, b)) and any(x < y for x, y in zip(a, b))


def _fronts(rows: list[int], F: Sequence[Vector]) -> list[list[int]]:
    left, fronts = list(rows), []
    while left:
        front = [i for i in left if not any(_dominates(F[j], F[i]) for j in left)]
        fronts.append(front)
        left = [i for i in left if i not in front]
    return fronts


def _normalized(rows: Sequence[Vector]) -> list[list[float]]:
    low, high = _ideal(rows), [max(column) for column in zip(*rows)]
    return [[(v - a) / (b - a) if b > a else math.nan for v, a, b in zip(f, low, high)] for f in rows]


def worst_of_the_most_crowded_subregion(
    kept: list[int], F: Sequence[Vector], weights: Sequence[Vector], ideal: Vector | None, *, normalize: bool = False
) -> int:
    """The solution of ``kept`` that the truncation removes; without ``ideal``, that of the port."""
    port = ideal is None
    rows = [F[i] for i in kept]
    regions = [_region(f, weights) for f in (_normalized(rows) if port or normalize else rows)]
    crowded = max(range(len(weights)), key=lambda k: (regions.count(k), -k))
    members = [i for i, region in zip(kept, regions) if region == crowded]
    pairs = {(i, j): _distance(F[i], F[j]) for j in members for i in members}
    counted = [d for (i, j), d in pairs.items() if (d > 0.0 if port else i != j)]
    closest = [i for (i, j), d in pairs.items() if not counted or (d == min(counted) and (port or i != j))]
    z = _ideal([F[i] for i in closest]) if ideal is None else ideal
    return max(closest, key=lambda i: (_tchebycheff(F[i], weights, z), -closest.index(i)))


def convergence_update(
    F: Sequence[Vector], violation: Vector, weights: Sequence[Vector], *, port: bool = False, normalize: bool = False
) -> list[int]:
    size = len(weights)
    kept = [i for i, cv in enumerate(violation) if cv == 0.0]
    infeasible = [i for i, cv in enumerate(violation) if cv != 0.0]
    if len(kept) > size:
        fronts = _fronts(kept, F)
        kept = []
        while len(kept) < size:
            kept += fronts.pop(0)
        ideal = None if port else _ideal([F[i] for i in kept])
        while len(kept) > size:
            kept.remove(worst_of_the_most_crowded_subregion(kept, F, weights, ideal, normalize=normalize))
    elif len(kept) < size and infeasible:
        z = _ideal([F[i] for i in infeasible])
        criteria = {i: (violation[i], _tchebycheff(F[i], weights, z)) for i in infeasible}
        fronts = _fronts(infeasible, [criteria.get(i, ()) for i in range(len(F))])
        front: list[int] = []
        while len(kept) < size and fronts:
            front = fronts.pop(0)
            kept += front
        for i in sorted(front, key=lambda i: -violation[i])[: max(len(kept) - size, 0)]:
            kept.remove(i)
    return kept


def diversity_update(convergence_F: Sequence[Vector], F: Sequence[Vector], weights: Sequence[Vector], *, port: bool = False) -> list[int]:
    size = len(weights)
    in_convergence = [_region(f, weights) for f in convergence_F]
    left: list[list[int]] = [[] for _ in weights]
    for i, f in enumerate(F):
        left[_region(f, weights)].append(i)
    selected: list[int] = []
    iteration = 1
    while len(selected) < size and any(left):
        for region in range(size):
            for _ in range(iteration - in_convergence.count(region)):
                if left[region]:
                    front = _fronts(left[region], F)[0]
                    z = _ideal([F[i] for i in front] if port else F)
                    best = min(front, key=lambda i: _tchebycheff(F[i], weights, z))
                    left[region].remove(best)
                    selected.append(best)
        iteration += 1
    return selected[:size]


def port_second_parent_share(convergence_F: Sequence[Vector]) -> float:
    """The probability with which the port takes the second parent from the convergence archive: the share of its
    solutions that no other one of them dominates."""
    return len(_fronts(list(range(len(convergence_F))), convergence_F)[0]) / len(convergence_F)
