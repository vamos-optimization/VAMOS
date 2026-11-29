"""PAES's acceptance and archiving logic (Knowles and Corne, 1999, Figures 1 and 2).

Each step compares the mutant ``m`` with the current solution ``c`` and, when neither dominates
the other, with the archive:

- ``c`` dominates ``m``: ``m`` is discarded.
- ``m`` dominates ``c``: ``m`` replaces ``c`` ("acceptance is simple if one solution dominates the
  other") and is offered to the archive, as jMetal's PAES does.
- An archive member dominates ``m``, or has its objective values: ``m`` is rejected. The paper
  removes "repeated phenotypes" from the archive.
- ``m`` dominates archive members: they are removed, and ``m`` is archived and accepted (Figure 2).
- The archive is not full: ``m`` is archived.
- The archive is full: ``m`` replaces a member of the most crowded grid cell when its own cell holds
  fewer members than that one, "so long as its own grid-location count is lower"; otherwise it is
  rejected (Figure 2).
- An archived ``m`` that did not dominate any member is accepted when its cell holds fewer archive
  members than the cell of ``c``.

Solutions are compared by constrained dominance, as jMetal's PAES does: the smaller overall
violation dominates, and equal violations fall back to Pareto dominance. The overall violation is
the sum of the positive constraint values, infinite when one is NaN, and 0 without constraint
handling.

The numerical work of a step is in three functions, :func:`assess`, :func:`crowded_members` and
:func:`less_crowded`, the NumPy reference. A kernel backend may provide compiled versions of them
(``KernelBackend.paes_kernels``) that make the same decisions; :func:`paes_step` runs either.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from numpy.typing import NDArray

from .grid import bounds_of, grid_cells, member_crowding, point_crowding

if TYPE_CHECKING:
    from .state import PAESState

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]
BoolArray = NDArray[np.bool_]

#: What a step did with the mutant: dominated by the current solution, rejected by the archive,
#: archived while the current solution stays, or accepted as the new current solution.
Outcome = Literal["discarded", "rejected", "archived", "accepted"]


def violations(G: NDArray[Any] | None, n: int, constraint_mode: str) -> FloatArray:
    """The overall violation of each of ``n`` rows: the sum of the positive constraint values.

    A NaN constraint value makes the violation infinite; without constraint values, or with
    ``constraint_mode="none"``, every violation is 0.
    """
    if G is None or constraint_mode == "none":
        return np.zeros(n, dtype=np.float64)
    values = np.asarray(G, dtype=np.float64).reshape(n, -1)
    total = np.sum(np.maximum(values, 0.0), axis=1)
    return np.where(np.isnan(total), np.inf, total)


def dominance(f_a: NDArray[Any], v_a: float, f_b: NDArray[Any], v_b: float) -> int:
    """1 when ``a`` dominates ``b``, -1 when ``b`` dominates ``a``, and 0 otherwise (constrained dominance)."""
    if v_a < v_b:
        return 1
    if v_b < v_a:
        return -1
    # Python floats compare as NumPy does, NaN included, and faster for a few objectives.
    a, b = f_a.tolist(), f_b.tolist()
    a_better = any(x < y for x, y in zip(a, b))
    b_better = any(y < x for x, y in zip(a, b))
    if a_better and not b_better:
        return 1
    if b_better and not a_better:
        return -1
    return 0


def compare_with_archive(F: NDArray[Any], V: FloatArray, f: NDArray[Any], v: float) -> tuple[bool, BoolArray]:
    """Whether a member dominates the point ``(f, v)`` or equals it, and which members the point dominates."""
    same = V == v
    no_worse = np.all(F <= f, axis=1)
    no_better = np.all(F >= f, axis=1)
    beats = (V < v) | (same & no_worse & ~no_better)
    equal = same & no_worse & no_better
    beaten = (V > v) | (same & no_better & ~no_worse)
    return bool(np.any(beats | equal)), beaten


def assess(F: FloatArray, V: FloatArray, cur_f: FloatArray, cur_v: float, f: FloatArray, v: float) -> tuple[int, bool, BoolArray]:
    """``(relation, rejected, beaten)`` for the mutant ``(f, v)``.

    ``relation`` is :func:`dominance` of the current solution over the mutant. When the current
    solution dominates the mutant the archive is not consulted; otherwise ``rejected`` and ``beaten``
    are :func:`compare_with_archive`'s.
    """
    relation = dominance(cur_f, cur_v, f, v)
    if relation > 0:
        return 1, False, np.zeros(F.shape[0], dtype=np.bool_)
    rejected, beaten = compare_with_archive(F, V, f, v)
    return relation, rejected, beaten


def crowded_members(F: FloatArray, f: FloatArray, bisections: int) -> IntArray:
    """The members of the most crowded cells of a full archive, when the mutant's cell holds fewer members.

    The grid spans the archive and the mutant. Returns no member when the mutant's cell is as crowded
    as the most crowded one, so the mutant does not increase the archive's diversity.
    """
    lower, upper = bounds_of(np.vstack([F, f.reshape(1, -1)]))
    member_cells, _ = grid_cells(F, lower, upper, bisections)
    m_cell, _ = grid_cells(f, lower, upper, bisections)
    counts = member_crowding(member_cells, bisections)
    most = int(counts.max())
    if point_crowding(member_cells, m_cell[0], True) >= most:
        return np.empty(0, dtype=np.int64)
    return np.flatnonzero(counts == most).astype(np.int64)


def less_crowded(F: FloatArray, f: FloatArray, cur_f: FloatArray, bisections: int) -> bool:
    """Whether the mutant's cell holds fewer archive members than the current solution's, in the grid over ``F``."""
    lower, upper = bounds_of(F)
    member_cells, _ = grid_cells(F, lower, upper, bisections)
    cells, inside = grid_cells(np.vstack([f, cur_f]), lower, upper, bisections)
    return point_crowding(member_cells, cells[0], bool(inside[0])) < point_crowding(member_cells, cells[1], bool(inside[1]))


class ReferenceKernels:
    """The NumPy reference of a PAES step's numerical work, the interface of ``KernelBackend.paes_kernels``."""

    name = "numpy"
    assess = staticmethod(assess)
    crowded_members = staticmethod(crowded_members)
    less_crowded = staticmethod(less_crowded)


# The class itself serves as the kernels object: its methods are static.
REFERENCE_KERNELS = ReferenceKernels


def _remove(st: PAESState, rows: BoolArray) -> None:
    keep = ~rows
    st.X, st.F, st.V = st.X[keep], st.F[keep], st.V[keep]
    if st.G is not None:
        st.G = st.G[keep]


def _append(st: PAESState, x: NDArray[Any], f: NDArray[Any], g: NDArray[Any] | None, v: float) -> None:
    st.X = np.vstack([st.X, x.reshape(1, -1)])
    st.F = np.vstack([st.F, f.reshape(1, -1)])
    st.V = np.append(st.V, v)
    if st.G is not None and g is not None:
        st.G = np.vstack([st.G, g.reshape(1, -1)])


def _make_current(st: PAESState, x: NDArray[Any], f: NDArray[Any], g: NDArray[Any] | None, v: float) -> None:
    st.current_X = x.reshape(1, -1).copy()
    st.current_F = f.reshape(1, -1).copy()
    st.current_G = None if g is None else g.reshape(1, -1).copy()
    st.current_V = float(v)


def _archive(st: PAESState, x: NDArray[Any], f: FloatArray, g: NDArray[Any] | None, v: float, beaten: BoolArray) -> tuple[bool, bool]:
    """Let ``m``, which no member dominates or repeats, into the archive; return whether it joined and whether it dominated members.

    In a full archive, the member that leaves is drawn uniformly at random from the members of the
    most crowded cells; the paper does not say which one.
    """
    if np.any(beaten):
        _remove(st, beaten)
        _append(st, x, f, g, v)
        return True, True
    if st.F.shape[0] < st.pop_size:
        _append(st, x, f, g, v)
        return True, False
    crowded = st.kernels.crowded_members(st.F, f, st.bisections)
    if crowded.size == 0:
        return False, False
    victim = int(crowded[st.rng.integers(crowded.size)]) if crowded.size > 1 else int(crowded[0])
    leaving = np.zeros(st.F.shape[0], dtype=bool)
    leaving[victim] = True
    _remove(st, leaving)
    _append(st, x, f, g, v)
    return True, False


def paes_step(st: PAESState, x: NDArray[Any], f: NDArray[Any], g: NDArray[Any] | None) -> Outcome:
    """Compare the evaluated mutant ``(x, f, g)`` with the current solution and the archive, and update both."""
    f = np.ascontiguousarray(f, dtype=np.float64).reshape(-1)
    g_row = None if g is None or st.G is None else np.asarray(g, dtype=np.float64).reshape(-1)
    v = 0.0 if g_row is None else float(violations(g_row.reshape(1, -1), 1, st.constraint_mode)[0])
    kernels = st.kernels
    relation, rejected, beaten = kernels.assess(st.F, st.V, st.current_F[0], st.current_V, f, v)
    if relation > 0:
        return "discarded"
    if relation < 0:
        if not rejected:
            _archive(st, x, f, g_row, v, beaten)
        _make_current(st, x, f, g_row, v)
        return "accepted"
    if rejected:
        return "rejected"
    joined, dominated_members = _archive(st, x, f, g_row, v, beaten)
    if not joined:
        return "rejected"
    if dominated_members or kernels.less_crowded(st.F, f, st.current_F[0], st.bisections):
        _make_current(st, x, f, g_row, v)
        return "accepted"
    return "archived"


__all__ = [
    "REFERENCE_KERNELS",
    "Outcome",
    "ReferenceKernels",
    "assess",
    "compare_with_archive",
    "crowded_members",
    "dominance",
    "less_crowded",
    "paes_step",
    "violations",
]
