"""GDE3's constraint-domination (Kukkonen and Lampinen, 2005, Section 2) and its selection (Eq. 3).

A problem minimizes ``f_1 .. f_M`` subject to ``g_1 .. g_K <= 0``. ``a`` constraint-dominates ``b``
(``a ≺c b``) when any of the following holds:

- ``a`` is feasible and ``b`` is not;
- both are infeasible and ``a`` dominates ``b`` in constraint violation space, the space of the
  violations ``max(g_k, 0)`` of the ``K`` constraints;
- both are feasible and ``a`` dominates ``b`` in objective space.

Weak constraint-domination (``a ⪯c b``) is the same with weak dominance (``<=`` in every
coordinate). Between two infeasible vectors this is not Deb's rule, which compares the sums of the
violations: GDE3 compares the violations of each constraint, so a vector that violates one
constraint less and another more than a second vector neither dominates nor is dominated by it.
A NaN constraint value is an infinite violation of that constraint.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]


def constraint_violations(G: NDArray[Any] | None, n: int, constraint_mode: str) -> FloatArray:
    """The violation ``max(g_k, 0)`` of each constraint of each of ``n`` rows, shape ``(n, K)``.

    A NaN constraint value is an infinite violation. Without constraint values, or with
    ``constraint_mode="none"``, the array has no columns and every row is feasible.
    """
    if G is None or constraint_mode == "none":
        return np.zeros((n, 0), dtype=np.float64)
    values = np.asarray(G, dtype=np.float64).reshape(n, -1)
    return np.asarray(np.where(np.isnan(values), np.inf, np.maximum(values, 0.0)), dtype=np.float64)


def feasible_rows(C: FloatArray) -> BoolArray:
    """Whether each row violates no constraint (every row is feasible without constraints)."""
    return np.asarray(~np.any(C > 0.0, axis=-1), dtype=np.bool_)


def _weakly(a: FloatArray, b: FloatArray) -> BoolArray:
    return np.asarray(np.all(a <= b, axis=-1), dtype=np.bool_)


def _strictly(a: FloatArray, b: FloatArray) -> BoolArray:
    return np.asarray(np.all(a <= b, axis=-1) & np.any(a < b, axis=-1), dtype=np.bool_)


def _constraint_relation(F_a: FloatArray, C_a: FloatArray, F_b: FloatArray, C_b: FloatArray, *, weak: bool) -> BoolArray:
    relation = _weakly if weak else _strictly
    feasible_a, feasible_b = feasible_rows(C_a), feasible_rows(C_b)
    infeasible_pair = ~feasible_a & ~feasible_b
    feasible_pair = feasible_a & feasible_b
    return np.asarray(
        (feasible_a & ~feasible_b) | (infeasible_pair & relation(C_a, C_b)) | (feasible_pair & relation(F_a, F_b)),
        dtype=np.bool_,
    )


def constraint_dominates(F_a: FloatArray, C_a: FloatArray, F_b: FloatArray, C_b: FloatArray) -> BoolArray:
    """Row-wise ``a ≺c b``: whether each row of ``a`` constraint-dominates the same row of ``b``."""
    return _constraint_relation(F_a, C_a, F_b, C_b, weak=False)


def weakly_constraint_dominates(F_a: FloatArray, C_a: FloatArray, F_b: FloatArray, C_b: FloatArray) -> BoolArray:
    """Row-wise ``a ⪯c b``: whether each row of ``a`` weakly constraint-dominates the same row of ``b``."""
    return _constraint_relation(F_a, C_a, F_b, C_b, weak=True)


def constraint_dominance_matrix(F: FloatArray, C: FloatArray) -> BoolArray:
    """``D[a, b]``: whether row ``a`` constraint-dominates row ``b``, for every pair of rows."""
    return _constraint_relation(F[:, None, :], C[:, None, :], F[None, :, :], C[None, :, :], weak=False)


def gde3_selection(F: FloatArray, C: FloatArray, F_trial: FloatArray, C_trial: FloatArray) -> tuple[BoolArray, BoolArray]:
    """GDE3's selection of Eq. 3 between each old vector and its trial vector: ``(replaced, added)``.

    - ``replaced[i]``: the trial weakly constraint-dominates the old vector and takes its place, as
      a trial with equal objective values does ("equal or better").
    - ``added[i]``: the old vector stays, the trial is feasible and the old vector does not dominate
      it. The old vector is then feasible too (a feasible trial weakly constraint-dominates an
      infeasible one), so the two are feasible and mutually non-dominated, and both go to the next
      generation.

    Otherwise the old vector stays and the trial is discarded: between infeasible vectors, the
    trial is kept only when it weakly dominates the old one in constraint violation space.
    """
    replaced = weakly_constraint_dominates(F_trial, C_trial, F, C)
    added = ~replaced & feasible_rows(C_trial) & ~_strictly(F, F_trial)
    return replaced, np.asarray(added, dtype=np.bool_)


__all__ = [
    "constraint_dominance_matrix",
    "constraint_dominates",
    "constraint_violations",
    "feasible_rows",
    "gde3_selection",
    "weakly_constraint_dominates",
]
