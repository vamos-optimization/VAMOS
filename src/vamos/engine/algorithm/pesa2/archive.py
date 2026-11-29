"""PESA's archive incorporation (Corne, Knowles and Oates, 2000, section 2), which PESA-II keeps.

PESA-II "is a version of PESA which uses region-based selection" (Corne et al., 2001, section 3):
its archive, the external population EP of at most ``pop_size`` (the paper's ``P_E``) solutions,
is updated as PESA's. "In the 'archive incorporation' step (step 2), the current set of new
candidate solutions (IP) are incorporated into the archive one by one. A candidate may enter the
archive if it is non-dominated within IP, and if is not dominated by any current member of the
archive. Once a candidate has entered the archive, members of the archive which it dominated (if
any) will be removed. If the addition of a candidate renders the archive over-full (its size
temporarily becomes P_E + 1), then a current member of EP is removed." The member removed is chosen
"by first finding the maximal squeeze factor in the population, and removing an arbitrary
chromosome which has this squeeze factor"; the squeeze factor is the number of archive members in
a member's hyperbox. So:

1. The candidates that another candidate of the internal population dominates do not enter.
2. The others are offered in their order. A candidate that an archive member dominates does not
   enter. A candidate with the objective values and the violation of a member is not dominated, so
   it may enter like any other, as the text reads (PAES, unlike PESA, removes "repeated phenotypes").
3. A candidate that enters removes the members it dominates.
4. An archive that it leaves with ``P_E + 1`` members loses one of the members of its most crowded
   hyperboxes, drawn uniformly at random among them, the candidate included: the grid spans the
   over-full archive, and the candidate itself may be the member that leaves.

Solutions are compared by constrained dominance (VAMOS's choice; the papers have no constraints):
the smaller overall violation dominates, and equal violations fall back to Pareto dominance.

The comparisons with the archive and the grid are the run's kernels: the NumPy reference
(:data:`REFERENCE_KERNELS`) or a backend's compiled ones (``KernelBackend.pesa2_kernels``), which
make the same decisions.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

from vamos.engine.algorithm.components.grid_archive import most_crowded, violations

if TYPE_CHECKING:
    from .state import PESA2State

BoolArray = NDArray[np.bool_]


def dominated_by_archive(F: NDArray[Any], V: NDArray[Any], f: NDArray[Any], v: float) -> tuple[bool, BoolArray]:
    """Whether a member dominates the candidate ``(f, v)``, and which members the candidate dominates (rules 2 and 3).

    A member with the candidate's objective values and violation dominates neither way. PAES's
    ``compare_with_archive`` rejects such a candidate too; PESA-II does not.
    """
    same = V == v
    no_worse = np.all(F <= f, axis=1)
    no_better = np.all(F >= f, axis=1)
    beats = (V < v) | (same & no_worse & ~no_better)
    beaten = (V > v) | (same & no_better & ~no_worse)
    return bool(np.any(beats)), beaten


class ReferenceKernels:
    """The NumPy reference of PESA-II's archive decisions, the interface of ``KernelBackend.pesa2_kernels``."""

    name = "numpy"
    dominated_by_archive = staticmethod(dominated_by_archive)
    most_crowded = staticmethod(most_crowded)


# The class itself serves as the kernels object: its methods are static.
REFERENCE_KERNELS = ReferenceKernels


def non_dominated_within(F: NDArray[Any], V: NDArray[Any]) -> BoolArray:
    """Which rows of an internal population no other row dominates, under constrained dominance (rule 1)."""
    values = np.asarray(F, dtype=np.float64)
    smaller_violation = V[:, None] < V[None, :]
    same_violation = V[:, None] == V[None, :]
    no_worse = np.all(values[:, None, :] <= values[None, :, :], axis=2)
    better = np.any(values[:, None, :] < values[None, :, :], axis=2)
    # dominates[j, i]: row j dominates row i.
    dominates = smaller_violation | (same_violation & no_worse & better)
    return np.asarray(~np.any(dominates, axis=0), dtype=np.bool_)


def _remove(st: PESA2State, rows: BoolArray) -> None:
    keep = ~rows
    st.X, st.F, st.V = st.X[keep], st.F[keep], st.V[keep]
    if st.G is not None:
        st.G = st.G[keep]


def _append(st: PESA2State, x: NDArray[Any], f: NDArray[Any], g: NDArray[Any] | None, v: float) -> None:
    st.X = np.vstack([st.X, x.reshape(1, -1)])
    st.F = np.vstack([st.F, f.reshape(1, -1)])
    st.V = np.append(st.V, v)
    if st.G is not None and g is not None:
        st.G = np.vstack([st.G, g.reshape(1, -1)])


def offer(st: PESA2State, x: NDArray[Any], f: NDArray[Any], g: NDArray[Any] | None, v: float) -> bool:
    """Offer one candidate, non-dominated within its internal population, to the archive (rules 2 to 4).

    Returns whether the candidate is in the archive afterwards.
    """
    f = np.ascontiguousarray(f, dtype=np.float64).reshape(-1)
    dominated, beaten = st.kernels.dominated_by_archive(st.F, st.V, f, v)
    if dominated:
        return False
    if np.any(beaten):
        _remove(st, beaten)
    _append(st, x, f, g, v)
    if st.F.shape[0] <= st.pop_size:
        return True
    # Over-full: an arbitrary member with the maximal squeeze factor leaves, perhaps the candidate (the last row).
    crowded = st.kernels.most_crowded(st.F, st.bisections)
    victim = int(crowded[st.rng.integers(crowded.size)]) if crowded.size > 1 else int(crowded[0])
    leaving = np.zeros(st.F.shape[0], dtype=bool)
    leaving[victim] = True
    _remove(st, leaving)
    return victim != leaving.size - 1


def incorporate(st: PESA2State, X: NDArray[Any], F: NDArray[Any], G: NDArray[Any] | None) -> int:
    """Incorporate the evaluated internal population ``(X, F, G)`` into the archive; return how many candidates entered it.

    A candidate counts when it entered and the archive did not lose it at once; a later candidate
    may still remove it.
    The candidates that another candidate dominates are left out (rule 1); the others are offered
    one by one, in their order (:func:`offer`).
    """
    G_rows = None if G is None or st.G is None else np.asarray(G, dtype=np.float64).reshape(X.shape[0], -1)
    V = violations(G_rows, X.shape[0], st.constraint_mode)
    candidates = np.flatnonzero(non_dominated_within(F, V))
    entered = 0
    for i in candidates:
        entered += offer(st, X[i], F[i], None if G_rows is None else G_rows[i], float(V[i]))
    return entered


__all__ = ["REFERENCE_KERNELS", "ReferenceKernels", "dominated_by_archive", "incorporate", "non_dominated_within", "offer"]
