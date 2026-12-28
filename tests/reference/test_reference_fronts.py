"""Packaged reference fronts: mutual non-dominance, analytic residuals, feasibility and sample quality."""

from __future__ import annotations

import zlib
from collections.abc import Callable
from importlib import resources
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from scipy.spatial import cKDTree  # type: ignore[import-untyped]

from vamos.foundation.eval.population import evaluate_population_with_constraints
from vamos.foundation.problem.registry import get_problem_specs, make_problem_selection
from vamos.foundation.problem.resolver import resolve_reference_front_path
from vamos.resources import reference_front_path

_FRONTS = resources.files("vamos.resources.reference_fronts")
_PACKAGED = sorted(entry.name[: -len(".csv")] for entry in _FRONTS.iterdir() if entry.name.endswith(".csv"))
# Minimum f1 of ZDT6's front: min over x of 1 - exp(-4x) sin(6 pi x)^6.
_ZDT6_F1_MIN = 0.28077531881536977


def _load(name: str) -> np.ndarray:
    return np.loadtxt(reference_front_path(name), delimiter=",", ndmin=2)


def _dominated_by(A: np.ndarray, B: np.ndarray, chunk: int = 256) -> np.ndarray:
    """Mask of the rows of B that some row of A dominates (minimization)."""
    A = A[np.lexsort(A.T[::-1])]
    # Only the rows of A up to ``reach`` are no worse than a row of B in the first objective.
    reach = np.searchsorted(A[:, 0], B[:, 0], side="right")
    if A.shape[1] == 2:
        best = np.concatenate([[np.inf], np.minimum.accumulate(A[:, 1])])
        better_first = np.searchsorted(A[:, 0], B[:, 0], side="left")
        return np.asarray((best[reach] < B[:, 1]) | (best[better_first] <= B[:, 1]))
    mask = np.zeros(B.shape[0], dtype=bool)
    order = np.argsort(B[:, 0])
    for start in range(0, order.size, chunk):
        rows = order[start : start + chunk]
        block, candidates = B[rows], A[: reach[rows].max()]
        no_worse = candidates[:, 0] <= block[:, :1]
        for j in range(1, A.shape[1]):
            no_worse &= candidates[:, j] <= block[:, j : j + 1]
        i, k = np.nonzero(no_worse)
        mask[rows[i[np.any(candidates[k] < block[i], axis=1)]]] = True
    return mask


@pytest.mark.parametrize("m", [2, 3, 5])
def test_dominated_by_matches_its_definition(m: int) -> None:
    rng = np.random.default_rng(m)
    for size in (1, 7, 60, 600):
        A, B = (rng.integers(0, 6, (size, m)).astype(float) for _ in range(2))  # Few values, so ties are common.
        for left, right in ((A, B), (A, A)):
            expected = [any(np.all(a <= b) and np.any(a < b) for a in left) for b in right[:80]]
            np.testing.assert_array_equal(_dominated_by(left, right)[:80], expected)


def _wfg_position(f1: np.ndarray) -> np.ndarray:
    # WFG1 and WFG2 with M = 2: f1 = 2 * (1 - cos(pi x / 2)).
    return np.arccos(np.clip(1.0 - f1 / 2.0, -1.0, 1.0)) * 2.0 / np.pi


def _wfg1(F: np.ndarray) -> np.ndarray:
    x = _wfg_position(F[:, 0])
    return F[:, 1] - 4.0 * (1.0 - x - np.cos(10.0 * np.pi * x + np.pi / 2.0) / (10.0 * np.pi))


def _wfg2(F: np.ndarray) -> np.ndarray:
    x = _wfg_position(F[:, 0])
    return F[:, 1] - 4.0 * (1.0 - x * np.cos(5.0 * np.pi * x) ** 2)


def _dtlz7(F: np.ndarray) -> np.ndarray:
    head = F[:, :-1]
    return F[:, -1] - 2.0 * (F.shape[1] - np.sum(head / 2.0 * (1.0 + np.sin(3.0 * np.pi * head)), axis=1))


def _uf9(F: np.ndarray) -> np.ndarray:
    # CEC2009 UF9: f = (x1 x2, (1 - x1) x2, 1 - x2) with x1 in [0, 1/4] or [3/4, 1].
    off_plane = np.abs(F.sum(axis=1) - 1.0)
    share = F[:, 0] / np.maximum(1.0 - F[:, 2], 1e-300)
    in_gap = (F[:, 2] < 1.0) & (share > 0.25 + 1e-12) & (share < 0.75 - 1e-12)
    return np.where(in_gap, 1.0, off_plane)


def _sum(target: float) -> Callable[[np.ndarray], np.ndarray]:
    return lambda F: F.sum(axis=1) - target


def _sphere(F: np.ndarray) -> np.ndarray:
    return np.sum(F * F, axis=1) - 1.0


def _zdt_convex(F: np.ndarray) -> np.ndarray:
    return F[:, 1] - (1.0 - np.sqrt(F[:, 0]))


def _zdt_concave(F: np.ndarray) -> np.ndarray:
    return F[:, 1] - (1.0 - F[:, 0] ** 2)


_RESIDUALS: dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "zdt1": _zdt_convex,
    "zdt2": _zdt_concave,
    "zdt3": lambda F: F[:, 1] - (1.0 - np.sqrt(F[:, 0]) - F[:, 0] * np.sin(10.0 * np.pi * F[:, 0])),
    "zdt4": _zdt_convex,
    "zdt6": lambda F: np.where(F[:, 0] >= _ZDT6_F1_MIN - 1e-12, _zdt_concave(F), 1.0),
    "dtlz1": _sum(0.5),
    "dtlz2": _sphere,
    "dtlz3": _sphere,
    "dtlz4": _sphere,
    "dtlz5": lambda F: np.maximum(np.abs(_sphere(F)), np.abs(F[:, 0] - F[:, 1])),
    "dtlz6": lambda F: np.maximum(np.abs(_sphere(F)), np.abs(F[:, 0] - F[:, 1])),
    "dtlz7": _dtlz7,
    # With M = 2, DTLZ5 and DTLZ6 do not degenerate: their front is DTLZ2's quarter circle.
    "dtlz1.2d": _sum(0.5),
    **{f"dtlz{k}.2d": _sphere for k in range(2, 7)},
    "dtlz7.2d": _dtlz7,
    # VAMOS 1.5.0: the inverted DTLZ1 and DTLZ2, f = (1 - w) / 2 and f = 1 - w / norm(w).
    "idtlz1.2d": _sum(0.5),
    "idtlz1.3d": _sum(1.0),
    **{f"idtlz2.{m}d": (lambda F: np.sum((1.0 - F) ** 2, axis=1) - 1.0) for m in (2, 3)},
    # VAMOS 1.5.0: with 4, 6 and 8 objectives, DTLZ3 and DTLZ4 share DTLZ2's sample.
    **{f"dtlz1.{m}d": _sum(0.5) for m in (4, 6, 8)},
    **{f"dtlz2.{m}d": _sphere for m in (4, 6, 8)},
    **{f"dtlz7.{m}d": _dtlz7 for m in (4, 6, 8)},
    "wfg1": _wfg1,
    "wfg2": _wfg2,
    "wfg3": lambda F: F[:, 0] / 2.0 + F[:, 1] / 4.0 - 1.0,
    **{f"wfg{i}": (lambda F: (F[:, 0] / 2.0) ** 2 + (F[:, 1] / 4.0) ** 2 - 1.0) for i in range(4, 10)},
    "cec2009_uf1": _zdt_convex,
    "cec2009_uf2": _zdt_convex,
    "cec2009_uf3": _zdt_convex,
    "cec2009_uf4": _zdt_concave,
    "cec2009_uf5": _sum(1.0),
    "cec2009_uf6": _sum(1.0),
    "cec2009_uf7": _sum(1.0),
    "cec2009_uf8": _sphere,
    "cec2009_uf9": _uf9,
    "cec2009_uf10": _sphere,
    **{f"lsmop{i}": _sum(1.0) for i in range(1, 5)},
    **{f"lsmop{i}": _sphere for i in range(5, 9)},
    "lsmop9": lambda F: F[:, 1] - 2.0 * (2.0 - F[:, 0] / 2.0 * (1.0 + np.sin(3.0 * np.pi * F[:, 0]))),
    # C-DTLZ and DC-DTLZ fronts are parts of DTLZ's fronts, except C3-DTLZ1's, which lies on its constraints.
    **{f"{name}.{m}d": _sum(0.5) for name in ("c1dtlz1", "dc1dtlz1", "dc2dtlz1", "dc3dtlz1") for m in (2, 3)},
    **{f"{name}.{m}d": _sphere for name in ("c1dtlz3", "c2dtlz2", "dc1dtlz3", "dc2dtlz3", "dc3dtlz3") for m in (2, 3)},
    **{f"c3dtlz1.{m}d": (lambda F: F.sum(axis=1) + F.min(axis=1) - 1.0) for m in (2, 3)},
    **{f"c3dtlz4.{m}d": (lambda F: np.sum(F * F, axis=1) - 0.75 * np.max(F * F, axis=1) - 1.0) for m in (2, 3)},
}


@pytest.mark.parametrize("name", _PACKAGED)
def test_packaged_reference_fronts_are_mutually_nondominated(name: str) -> None:
    front = _load(name)
    assert np.isfinite(front).all()
    dominated = _dominated_by(front, front)
    assert not dominated.any(), f"{dominated.mean():.1%} of {name} is dominated within the file"


@pytest.mark.parametrize("name", sorted(_RESIDUALS))
def test_analytic_reference_fronts_lie_on_their_fronts(name: str) -> None:
    front = _load(name)
    assert np.max(np.abs(_RESIDUALS[name](front))) <= 1e-9
    # UF5's front is 21 isolated points; every other analytic sample is dense.
    assert front.shape[0] >= (21 if name == "cec2009_uf5" else 1000)


def test_uf6_reference_front_includes_its_isolated_point() -> None:
    # CEC2009 UF6's front is {0} U [1/4, 1/2] U [3/4, 1] in f1, with f2 = 1 - f1.
    front = _load("cec2009_uf6")
    assert np.any(np.all(np.isclose(front, [0.0, 1.0], rtol=0.0, atol=1e-12), axis=1))


CONSTRAINED_DTLZ = (
    "c1dtlz1",
    "c1dtlz3",
    "c2dtlz2",
    "c3dtlz1",
    "c3dtlz4",
    "dc1dtlz1",
    "dc1dtlz3",
    "dc2dtlz1",
    "dc2dtlz3",
    "dc3dtlz1",
    "dc3dtlz3",
)
CONSTRAINED_DTLZ_FRONTS = [(name, m) for name in CONSTRAINED_DTLZ for m in (2, 3)]


def _dtlz_designs(name: str, F: np.ndarray, n_var: int) -> np.ndarray:
    """Designs whose objectives are ``F`` under DTLZ1's (``*dtlz1``) or DTLZ2-4's closed form.

    The distance variables sit at 0.5, where g = 0, except one that moves C3-DTLZ1 out to g = 2 sum(f) - 1.
    """
    n, m = F.shape
    linear = name.endswith("dtlz1")
    g = 2.0 * F.sum(axis=1) - 1.0 if linear else np.linalg.norm(F, axis=1) - 1.0
    X = np.full((n, n_var), 0.5)
    if linear:
        s = F / F.sum(axis=1, keepdims=True)
        rest = np.ones(n)
        for j in range(m - 1):
            X[:, j] = 1.0 - np.divide(s[:, m - 1 - j], rest, out=np.zeros(n), where=rest > 1e-15)
            rest = rest * X[:, j]
    else:
        # DTLZ4 raises its position variables to alpha = 100 before the trigonometric mapping.
        power = 0.01 if name.endswith("dtlz4") else 1.0
        for j in range(m - 1):
            i = m - 1 - j
            X[:, j] = (2.0 / np.pi * np.arctan2(F[:, i], np.linalg.norm(F[:, :i], axis=1))) ** power
    if name == "c3dtlz1":
        # One distance variable at 0.5 + d gives g = 100 (d^2 - cos(20 pi d) + 1), increasing on [0, 0.05].
        lo, hi = np.zeros(n), np.full(n, 0.05)
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            below = 100.0 * (mid * mid - np.cos(20.0 * np.pi * mid) + 1.0) < g
            lo, hi = np.where(below, mid, lo), np.where(below, hi, mid)
        X[:, m - 1] = 0.5 + 0.5 * (lo + hi)
    elif name == "c3dtlz4":
        # DTLZ2's g, shared by every distance variable.
        X[:, m - 1 :] = 0.5 + np.sqrt(np.maximum(g, 0.0) / (n_var - m + 1))[:, None]
    return np.clip(X, 0.0, 1.0)


def _evaluate(problem: object, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    F, G = evaluate_population_with_constraints(problem, X)
    assert G is not None
    return np.asarray(F), np.asarray(G)


def _two_objective_dtlz_designs(k: int, front: np.ndarray, n_var: int) -> np.ndarray:
    """Pareto-optimal designs of DTLZ<k> with M = 2 whose objectives are ``front``."""
    if k == 1:
        position = 2.0 * front[:, 0]
    elif k == 7:
        position = front[:, 0]
    else:
        position = np.arctan2(front[:, 1], front[:, 0]) * 2.0 / np.pi
        if k == 4:
            position = position ** (1.0 / 100.0)
    X = np.full((front.shape[0], n_var), 0.0 if k in (6, 7) else 0.5)
    X[:, 0] = position
    return X


@pytest.mark.parametrize("k", range(1, 8))
def test_two_objective_dtlz_fronts_are_reached_by_pareto_optimal_designs(k: int) -> None:
    problem = make_problem_selection(f"dtlz{k}", n_obj=2).instantiate()
    front = _load(f"dtlz{k}.2d")
    assert front.shape[1] == 2

    F, _ = evaluate_population_with_constraints(problem, _two_objective_dtlz_designs(k, front, problem.n_var))

    assert np.max(np.abs(np.asarray(F) - front)) <= 1e-9


@pytest.mark.parametrize(("k", "m"), [(k, m) for k in (1, 2, 3, 4, 7) for m in (4, 6, 8)])
def test_many_objective_dtlz_fronts_are_reached_by_pareto_optimal_designs(k: int, m: int) -> None:
    # VAMOS 1.5.0: the resolved sample of DTLZ<k> with M = 4, 6 or 8 (DTLZ3 and DTLZ4: DTLZ2's) is the
    # image of designs on the Pareto set, as VAMOS's problem evaluates them.
    problem = make_problem_selection(f"dtlz{k}", n_obj=m).instantiate()
    path = resolve_reference_front_path(f"dtlz{k}", None, n_obj=m)
    assert path is not None
    front = np.loadtxt(path, delimiter=",", ndmin=2)
    assert front.shape[1] == m
    if k == 7:
        # f_i = x_i for i < M, and the distance variables at 0 give g = 1.
        X = np.zeros((front.shape[0], problem.n_var))
        X[:, : m - 1] = front[:, :-1]
    else:
        X = _dtlz_designs(f"dtlz{k}", front, problem.n_var)

    F, _ = evaluate_population_with_constraints(problem, X)

    assert np.max(np.abs(np.asarray(F) - front)) <= 1e-9


@pytest.mark.parametrize(("name", "m"), CONSTRAINED_DTLZ_FRONTS)
def test_constrained_dtlz_fronts_are_reached_by_feasible_designs(name: str, m: int) -> None:
    problem = make_problem_selection(name, n_obj=m).instantiate()
    front = _load(f"{name}.{m}d")
    assert front.shape[1] == m

    F, G = _evaluate(problem, _dtlz_designs(name, front, problem.n_var))

    assert np.max(np.abs(F - front)) <= 1e-9
    # C3-DTLZ1's points lie on a constraint boundary, where G is 0 up to rounding.
    assert np.max(G) <= 1e-9


@pytest.mark.parametrize(("name", "m"), CONSTRAINED_DTLZ_FRONTS)
def test_constrained_dtlz_fronts_cover_their_feasible_pareto_sets(name: str, m: int) -> None:
    problem = make_problem_selection(name, n_obj=m).instantiate()
    front = _load(f"{name}.{m}d")
    rng = np.random.default_rng(m)
    X = np.full((4_000, problem.n_var), 0.5)
    X[:, : m - 1] = rng.random((4_000, m - 1))
    if name == "c3dtlz1":
        # Its Pareto set leaves g = 0: try every distance as well, through one distance variable.
        X[:, m - 1] = 0.5 + 0.05 * rng.random(4_000)
    elif name == "c3dtlz4":
        # Likewise, with DTLZ2's g shared by the distance variables.
        X[:, m - 1 :] = 0.5 + 0.35 * rng.random(4_000)[:, None]
    F, G = _evaluate(problem, X)
    F = F[np.all(G <= 0.0, axis=1)]
    assert F.shape[0] >= 100

    # No feasible design dominates the front, and the feasible Pareto-optimal designs lie next to it.
    assert not _dominated_by(F, front).any()
    if not name.startswith("c3"):
        gap, _ = cKDTree(front).query(F)
        assert np.max(gap) <= (0.005 if m == 2 else 0.03)


def _lircmop_designs(k: int, F: np.ndarray, n_var: int) -> np.ndarray:
    """Designs whose objectives are ``F`` on LIR-CMOP``k``: the position variables from the closed form, and
    the distance terms g1 and g2 (LIR-CMOP13 and 14: g) moved by one variable each."""
    n = F.shape[0]
    X = np.empty((n, n_var))
    odd, even = np.arange(2, n_var, 2), np.arange(1, n_var, 2)
    if k >= 13:
        radius = np.linalg.norm(F, axis=1)
        X[:, 0] = 2.0 / np.pi * np.arctan2(F[:, 2], np.linalg.norm(F[:, :2], axis=1))
        X[:, 1] = 2.0 / np.pi * np.arctan2(F[:, 1], F[:, 0])
        X[:, 2:] = 0.5
        X[:, 2] = 0.5 + np.sqrt(np.maximum(radius - 1.7057, 0.0) / 10.0)
        return X
    concave = k in {1, 3, 6, 8, 9, 12}

    def shape(x: np.ndarray) -> np.ndarray:
        return 1.0 - x * x if concave else 1.0 - np.sqrt(x)

    if k <= 4:
        x0 = F[:, 0] - 0.5
        g1, g2 = np.full(n, 0.5), F[:, 1] - shape(x0)
    elif k <= 8:
        x0 = np.clip(F[:, 0] - 0.7057, 0.0, 1.0)
        g1, g2 = (F[:, 0] - 0.7057 - x0) / 10.0, (F[:, 1] - 0.7057 - shape(x0)) / 10.0
    else:
        # f = 1.7057 * h * (10 g + 1): take g1 = 0 and solve x0 from f1, or, where that leaves g2 < 0 or
        # x0 > 1, take g2 = 0 and solve x0 from f2.

        def g_for(f: np.ndarray, h: np.ndarray) -> np.ndarray:
            return np.divide(f / np.where(h > 0.0, h, 1.0) - 1.0, 10.0, out=np.zeros(n), where=h > 0.0)

        x0 = np.clip(F[:, 0] / 1.7057, 0.0, 1.0)
        g1, g2 = g_for(F[:, 0], 1.7057 * x0), g_for(F[:, 1], 1.7057 * shape(x0))
        level = np.clip(1.0 - F[:, 1] / 1.7057, 0.0, 1.0)
        x0_b = np.sqrt(level) if concave else level**2
        use_b = (g1 < -1e-12) | (g2 < -1e-12) | (F[:, 0] > 1.7057)
        x0 = np.where(use_b, x0_b, x0)
        g1 = np.where(use_b, g_for(F[:, 0], 1.7057 * x0_b), g1)
        g2 = np.where(use_b, 0.0, g2)
    X[:, 0] = x0
    if k <= 4:
        sine, cosine = np.sin(0.5 * np.pi * x0)[:, None], np.cos(0.5 * np.pi * x0)[:, None]
        sine, cosine = np.broadcast_to(sine, (n, odd.size)), np.broadcast_to(cosine, (n, even.size))
    else:
        sine = np.sin(0.5 * (odd + 1) / n_var * np.pi * x0[:, None])
        cosine = np.cos(0.5 * (even + 1) / n_var * np.pi * x0[:, None])
    X[:, odd], X[:, even] = sine, cosine
    for columns, target, g in ((odd, sine, g1), (even, cosine, g2)):
        # One variable away from its target by sqrt(g), towards whichever bound leaves room.
        step = np.sqrt(np.maximum(g, 0.0))
        up = target[:, 0] + step <= 1.0
        X[:, columns[0]] = np.where(up, target[:, 0] + step, target[:, 0] - step)
    return X


@pytest.mark.parametrize("k", range(1, 15))
def test_lircmop_fronts_are_reached_by_feasible_designs(k: int) -> None:
    problem = make_problem_selection(f"lircmop{k}").instantiate()
    front = _load(f"lircmop{k}")

    F, G = _evaluate(problem, _lircmop_designs(k, front, problem.n_var))

    assert np.max(np.abs(F - front)) <= 1e-9
    assert G.max() <= 1e-9


@pytest.mark.parametrize("k", range(1, 10))
def test_dascmop_fronts_avoid_the_infeasible_regions_of_objective_space(k: int) -> None:
    # The constraints on the first variables and on the distance need the design; those on the objectives
    # (rotated ellipses with two objectives, spheres with three) can be checked on the front itself.
    from vamos.foundation.problem import dascmop

    problem = dascmop.DASCMOPProblem(k)
    front = _load(f"dascmop{k}")
    assert front.shape[1] == problem.n_obj
    if problem.n_obj == 2:
        dx, dy = front[:, :1] - np.asarray(dascmop._P), front[:, 1:2] - np.asarray(dascmop._Q)
        u = dx * np.cos(dascmop._THETA) - dy * np.sin(dascmop._THETA)
        v = dx * np.sin(dascmop._THETA) + dy * np.cos(dascmop._THETA)
        outside = u * u / dascmop._SQUARED_A + v * v / dascmop._SQUARED_B - problem._r
    else:
        outside = np.sum((front[:, None, :] - np.asarray(dascmop._CENTERS)[None]) ** 2, axis=2) - problem._r**2
    assert outside.min() >= -1e-8


CLASSICS = ("binh2", "constrex", "srinivas", "tanaka", "osyczka2", "golinski", "water", "car_side_impact")


@pytest.mark.parametrize("name", CLASSICS)
def test_classic_fronts_are_not_dominated_by_random_feasible_designs(name: str) -> None:
    problem = make_problem_selection(name).instantiate()
    rng = np.random.default_rng(len(name))
    X = problem.xl + rng.random((50_000, problem.n_var)) * (problem.xu - problem.xl)
    F, G = _evaluate(problem, X)
    feasible = F[np.all(G <= 0.0, axis=1)]
    front = _load(name)

    assert front.shape[1] == problem.n_obj and feasible.shape[0] >= 100
    assert not _dominated_by(feasible, front).any()


def _osyczka2_pareto_set() -> np.ndarray:
    """Designs on the five pieces of Osyczka2's Pareto set (Deb 2001), from the least f1 to the least f2."""
    t = np.linspace(0.0, 1.0, 20_001)
    one, zero = np.ones_like(t), np.zeros_like(t)
    # The third and the fourth piece have the same objectives at x1 = 4.0565 and x3 = 3.7317.
    x1, x3 = 5.0 + t * (4.05654301243128 - 5.0), 3.73168475605747 + t * (1.0 - 3.73168475605747)
    pieces = [
        [5 * one, one, 5 - 4 * t, zero, 5 * one, zero],
        [5 * one, one, 5 - 4 * t, zero, one, zero],
        [x1, (x1 - 2) / 3, one, zero, one, zero],
        [zero, 2 * one, x3, zero, one, zero],
        [t, 2 - t, one, zero, one, zero],
    ]
    return np.vstack([np.column_stack(piece) for piece in pieces])


def test_osyczka2_front_is_exact() -> None:
    # jMetal's front, which VAMOS 1.6.0 and earlier packaged, lay above the exact one by up to 1.5 % of the range of f2.
    problem = make_problem_selection("osyczka2").instantiate()
    X, front = _osyczka2_pareto_set(), _load("osyczka2")
    F, G = _evaluate(problem, X)
    assert np.all(G <= 1e-12)
    # A feasible design reaches every point, from one end of the front to the other, without gaps.
    np.testing.assert_allclose(np.interp(front[:, 0], F[:, 0], F[:, 1]), front[:, 1], rtol=0, atol=1e-5)
    np.testing.assert_allclose(front[[0, -1]], [[-274.0, 76.0], [-42.0, 4.0]])
    steps = np.linalg.norm(np.diff(front, axis=0) / np.ptp(front, axis=0), axis=1)
    assert len(front) == 1000 and steps.max() < 0.002

    # No feasible design around the Pareto set or on a grid with x4 = x6 = 0 dominates a point.
    rng = np.random.default_rng(1)
    near = np.clip(X[rng.integers(len(X), size=50_000)] + rng.normal(0.0, 0.1, (50_000, 6)), problem.xl, problem.xu)
    axes = np.meshgrid(np.linspace(0, 5, 41), np.linspace(0, 2, 17), np.linspace(1, 5, 17), [0.0], np.linspace(1, 5, 17), [0.0])
    F, G = _evaluate(problem, np.vstack([near, np.column_stack([axis.ravel() for axis in axes])]))
    feasible = F[np.all(G <= 0.0, axis=1)]
    assert len(feasible) > 10_000
    reached = np.interp(feasible[:, 0], front[:, 0], front[:, 1], left=np.inf, right=front[-1, 1])
    # Between two points of the sample the front is below their chord by less than this.
    assert np.all(feasible[:, 1] >= reached - 0.002)


# jMetal's CRE and RCM fronts. Uniform random designs of many of these problems are almost never feasible (those
# with equality constraints never are), so their fronts cannot be checked this way. Where the feasible set is
# easy to sample, 50 000 random designs on it are added.
CRE_RCM = tuple(name for name in _PACKAGED if name.startswith(("cre", "rcm")))


def _small_bars(problem: Any, rng: np.random.Generator, n: int) -> np.ndarray[Any, Any]:
    # CRE21 and RCM03 (two-bar truss): the volume bound 0.1 needs bar areas far below their upper bound 100.
    X: np.ndarray[Any, Any] = problem.xl + rng.random((n, 3)) * (problem.xu - problem.xl)
    X[:, :2] = 10.0 ** rng.uniform(-5.0, 2.0, (n, 2))
    return X


def _one_reactor(problem: Any, rng: np.random.Generator, n: int) -> np.ndarray[Any, Any]:
    # RCM28: y1 + y2 = 1 selects one reactor; its volume v sets the flow that converts 10 units.
    first, v = rng.random(n) < 0.5, rng.uniform(0.0, 10.0, n)
    flow = np.where(first, 10.0 / (0.9 * (1.0 - np.exp(-0.5 * v))), 10.0 / (0.8 * (1.0 - np.exp(-0.4 * v))))
    zero = np.zeros(n)
    columns = [np.where(first, flow, zero), np.where(first, zero, flow), np.where(first, v, zero), np.where(first, zero, v)]
    return np.column_stack([*columns, first.astype(float), (~first).astype(float), flow])


def _small_flows(problem: Any, rng: np.random.Generator, n: int) -> np.ndarray[Any, Any]:
    # RCM29: the constraints on x1^2 + x2^2 + x3^2 keep the continuous variables small.
    return np.column_stack([rng.uniform(0.0, 2.5, (n, 3)), rng.uniform(-0.49, 1.49, (n, 4))])


def _sorted_angles(problem: Any, rng: np.random.Generator, n: int) -> np.ndarray[Any, Any]:
    # RCM30-RCM35 (SOPWM): increasing switching angles are feasible.
    return np.sort(rng.uniform(0.0, 90.0, (n, problem.n_var)), axis=1)


_FEASIBLE_SAMPLERS: dict[str, Callable[[Any, np.random.Generator, int], np.ndarray[Any, Any]]] = {
    "cre21": _small_bars,
    "rcm03": _small_bars,
    "rcm28": _one_reactor,
    "rcm29": _small_flows,
    **{f"rcm{k}": _sorted_angles for k in range(30, 36)},
}


@pytest.mark.parametrize("name", CRE_RCM)
def test_cre_rcm_fronts_are_not_dominated_by_random_feasible_designs(name: str) -> None:
    problem = make_problem_selection(name).instantiate()
    rng = np.random.default_rng(zlib.crc32(name.encode()))
    X = problem.xl + rng.random((50_000, problem.n_var)) * (problem.xu - problem.xl)
    if name in _FEASIBLE_SAMPLERS:
        X = np.clip(np.vstack([X, _FEASIBLE_SAMPLERS[name](problem, rng, 50_000)]), problem.xl, problem.xu)
    F, G = evaluate_population_with_constraints(problem, X)
    # RCM09 has no constraints.
    feasible = F if G is None else F[np.all(G <= 0.0, axis=1)]
    front = _load(name)

    assert front.shape[1] == problem.n_obj
    if feasible.shape[0] < 100:
        pytest.skip(f"only {feasible.shape[0]} of {X.shape[0]} random designs of {name} are feasible")
    # jMetal's files keep ten significant digits: a design must beat a row by more than that in every objective.
    # (A design on RCM28's feasible set matches the f1 of its first point to 1e-11 and improves its f2 by 9e-6.)
    precision = 1e-9 * np.maximum(1.0, np.abs(front).max(axis=0))
    assert not _dominated_by(feasible + precision, front).any()


def test_srinivas_front_reaches_the_least_feasible_f1() -> None:
    # The textbook segment x1 = -2.5 starts at f1 = 24.5; the least feasible f1 is 10.1, at (1.1, 3.7).
    front = _load("srinivas")
    assert front[:, 0].min() == pytest.approx(10.1, abs=1e-3)


@pytest.mark.parametrize("name", [name for name, spec in sorted(get_problem_specs().items())])
def test_a_resolved_reference_front_has_the_requested_number_of_objectives(name: str) -> None:
    default = get_problem_specs()[name].default_n_obj
    for n_obj in (None, 2, 3, 4, 6, 8):
        path = resolve_reference_front_path(name, None, n_obj=n_obj)
        if path is not None:
            assert np.loadtxt(path, delimiter=",", ndmin=2).shape[1] == (default if n_obj is None else n_obj)


def test_reference_fronts_are_chosen_by_number_of_objectives() -> None:
    def resolved(name: str, n_obj: int | None) -> str | None:
        path = resolve_reference_front_path(name, None, n_obj=n_obj)
        return None if path is None else Path(path).name

    assert resolved("c1dtlz1", None) == "c1dtlz1.3d.csv"
    assert resolved("c1dtlz1", 2) == "c1dtlz1.2d.csv"
    assert resolved("c1dtlz1", 5) is None
    assert resolved("zcat1", 4) == "zcat1.4d.csv"
    assert resolved("dtlz2", None) == "dtlz2.csv"
    for k in range(1, 8):
        assert resolved(f"dtlz{k}", 2) == f"dtlz{k}.2d.csv"
        assert resolved(f"dtlz{k}", 3) == f"dtlz{k}.csv"
    for k in (1, 2):
        assert resolved(f"idtlz{k}", None) == f"idtlz{k}.3d.csv"
        assert resolved(f"idtlz{k}", 2) == f"idtlz{k}.2d.csv"
        assert resolved(f"idtlz{k}", 4) is None
    # WFG's packaged front has two objectives, and the problem three by default.
    assert resolved("wfg4", None) is None
    assert resolved("wfg4", 2) == "wfg4.csv"
    assert resolve_reference_front_path("wfg4", "my_front.csv", n_obj=3) == "my_front.csv"


@pytest.mark.parametrize("m", [4, 6, 8])
def test_many_objective_dtlz_fronts_are_chosen_by_number_of_objectives(m: int) -> None:
    # VAMOS 1.5.0: DTLZ1-4 and DTLZ7 with 4, 6 and 8 objectives. DTLZ3 and DTLZ4 share DTLZ2's front, whose
    # sample is packaged once; DTLZ5 and DTLZ6 have none with more than three objectives.
    def resolved(name: str, n_obj: int) -> str | None:
        path = resolve_reference_front_path(name, None, n_obj=n_obj)
        return None if path is None else Path(path).name

    for k in (1, 2, 7):
        assert resolved(f"dtlz{k}", m) == f"dtlz{k}.{m}d.csv"
    assert resolved("dtlz3", m) == resolved("dtlz4", m) == f"dtlz2.{m}d.csv"
    assert resolved("dtlz5", m) is None and resolved("dtlz6", m) is None
    assert resolved(f"dtlz3.{m}d", m) == f"dtlz2.{m}d.csv"
    assert not {f"dtlz3.{m}d", f"dtlz4.{m}d"} & set(_PACKAGED)
    # Other numbers of objectives still need a supplied front, and the two- and three-objective files keep their names.
    assert resolved("dtlz2", m + 1) is None
    assert resolved("dtlz3", 3) == "dtlz3.csv" and resolved("dtlz4", 2) == "dtlz4.2d.csv"


@pytest.mark.parametrize(("name", "seed"), [("rwa3", 3), ("rwa9", 9), ("rwa10", 10), ("re91", 91)])
def test_sampled_reference_fronts_are_not_dominated_by_random_designs(name: str, seed: int) -> None:
    problem = make_problem_selection(name).instantiate()
    xl = np.broadcast_to(np.asarray(problem.xl, dtype=float), (problem.n_var,))
    xu = np.broadcast_to(np.asarray(problem.xu, dtype=float), (problem.n_var,))
    X = xl + np.random.default_rng(seed).random((4_000, problem.n_var)) * (xu - xl)
    out = {"F": np.empty((X.shape[0], problem.n_obj))}
    problem.evaluate(X, out)
    front = _load(name)
    assert front.shape[1] == problem.n_obj
    dominated = _dominated_by(out["F"], front)
    assert not dominated.any(), f"{dominated.mean():.1%} of {name} is dominated by random designs"


def _zcat_positions(k: int, front: np.ndarray) -> np.ndarray:
    """The position variables of the rows of ZCAT13's or ZCAT16's front, from all their objectives but the last."""
    m = front.shape[1]
    F = front / np.arange(1.0, m + 1.0) ** 2
    if k == 16:
        return np.arcsin(np.clip(F[:, :1], 0.0, 1.0)) * 2.0 / np.pi
    # ZCAT13: f1 has the sum of the sines of all the variables; fj, that of the first m - j and the cosine of the next.
    Y = np.empty((len(F), m - 1))
    sines = (1.0 - F[:, 0]) * (m - 1)
    for j in range(2, m):
        cosine_term = (1.0 - F[:, j - 1]) * (m - j + 1)
        Y[:, m - j] = np.arcsin(np.clip((sines - cosine_term) / np.sqrt(2.0), -1.0, 1.0)) + np.pi / 4.0
        sines = sines - np.sin(Y[:, m - j])
    Y[:, 0] = np.arcsin(np.clip(sines, 0.0, 1.0))
    return Y * 2.0 / np.pi


def _zcat_objectives(k: int, positions: np.ndarray, m: int) -> np.ndarray:
    problem = make_problem_selection(f"zcat{k}", n_obj=m).instantiate()
    Y = np.full((len(positions), problem.n_var), 0.2210)  # Distance zero.
    Y[:, : positions.shape[1]] = positions
    out = {"F": np.empty((len(Y), m))}
    problem.evaluate(problem.xl + Y * (problem.xu - problem.xl), out)
    return out["F"]


@pytest.mark.parametrize(
    ("k", "m", "intervals"),
    [
        *[(13, m, [(0.0, 0.1826), (0.3561, 0.5826), (0.7561, 1.0)]) for m in (2, 3, 4, 6)],
        (16, 2, None),
        *[(16, m, None) for m in (3, 4, 6)],
    ],
)
def test_zcat13_and_zcat16_fronts_cover_their_pareto_sets(k: int, m: int, intervals: list[tuple[float, float]] | None) -> None:
    # Up to VAMOS 1.6.0, ZCAT13 had the intervals of ZCAT12, and ZCAT16 those of two objectives with any number of them.
    front = _load(f"zcat{k}.{m}d")
    positions = _zcat_positions(k, front)

    # y1 is optimal when no other value, with the same y2, y3..., is better.
    grid = np.linspace(0.0, 1.0, 4_001)
    others = np.full((grid.size, 0 if k == 16 else m - 2), 0.5)
    F = _zcat_objectives(k, np.column_stack([grid, others]), m)
    optimal = grid[~_dominated_by(F, F)]
    if intervals is not None:
        ends = np.flatnonzero(np.diff(optimal) > 0.001)
        found = list(zip(optimal[[0, *(ends + 1)]], optimal[[*ends, -1]], strict=True))
        np.testing.assert_allclose(found, intervals, atol=5e-4)
    y1 = np.sort(positions[:, 0])
    assert np.abs(y1[:, None] - optimal[None]).min(axis=1).max() < 6e-4
    assert np.abs(y1[:, None] - optimal[None]).min(axis=0).max() < 0.012

    # A design at distance zero reaches every point. ZCAT16's file for two objectives is the authors', with six decimals.
    np.testing.assert_allclose(_zcat_objectives(k, positions, m), front, rtol=0, atol=5e-4 if (k, m) == (16, 2) else 1e-6)


CEC2009_CF = tuple(range(2, 11))
# Only CF7's front from jMetal lies on the feasible front of ZXH-CF; the others are not packaged.
ZXH_CF = tuple(k for k in range(1, 17) if f"zxh_cf{k}.3d" in _PACKAGED)


def _cec2009_cf_designs(k: int, n_var: int, x1: np.ndarray, x2: np.ndarray) -> np.ndarray:
    """Designs on the Pareto set of CEC2009 CF``k``: y_j = 0, except y2 and y4 where CF4-CF7 move the front."""
    X = np.empty((x1.shape[0], n_var))
    X[:, 0] = x1
    if k >= 8:
        X[:, 1] = x2
        j = np.arange(3, n_var + 1)
        X[:, 2:] = 2.0 * x2[:, None] * np.sin(2.0 * np.pi * x1[:, None] + j * np.pi / n_var)
        return X
    j = np.arange(2, n_var + 1)
    angle = 6.0 * np.pi * x1[:, None] + j * np.pi / n_var
    odd = j % 2 == 1
    if k == 2:
        X[:, 1:] = np.where(odd, np.sin(angle), np.cos(angle))
    elif k in (3, 4):
        X[:, 1:] = np.sin(angle)
    else:
        X[:, 1:] = (0.8 * x1[:, None] if k in (5, 6) else 1.0) * np.where(odd, np.cos(angle), np.sin(angle))
    if k in (4, 5):
        # y2 = 0, then on the constraint boundary 0.5 x1 - 0.25, then at the local minimum 1 of h2.
        X[:, 1] += np.where(x1 <= 0.5, 0.0, np.where(x1 <= 0.75, 0.5 * x1 - 0.25, 1.0))
    elif k in (6, 7):
        # y2 and y4 on the boundaries of their constraints where those leave 0 infeasible.
        X[:, 1] += np.sqrt(np.maximum((x1 - 0.5) * (1.0 - x1), 0.0))
        X[:, 3] += np.sqrt(np.maximum(0.25 * np.sqrt(1.0 - x1) - 0.5 * (1.0 - x1), 0.0))
    return X


def _cec2009_cf_x2(k: int, x2: np.ndarray) -> np.ndarray:
    """x2 on the Pareto set of CF8 ({0, 1/3, 1/2, 2/3, 1}) or CF9 and CF10 ([0, 1/3], [1/2, 2/3] and {1})."""
    pieces = np.array(
        [[0.0, 0.0], [1 / 3, 1 / 3], [0.5, 0.5], [2 / 3, 2 / 3], [1.0, 1.0]] if k == 8 else [[0.0, 1 / 3], [0.5, 2 / 3], [1.0, 1.0]]
    )
    nearest = np.clip(x2[:, None], pieces[:, 0], pieces[:, 1])
    return np.asarray(nearest[np.arange(x2.size), np.argmin(np.abs(nearest - x2[:, None]), axis=1)])


def _zxh_cf_designs(problem: Any, F: np.ndarray, n_var: int) -> np.ndarray:
    """Three-objective ZXH-CF designs on the Pareto set (S = 1, h = 0) whose front shape is ``F``.

    ``problem`` is Any: the registry returns a ProblemProtocol, which does not declare ZXH-CF's ``shape``.
    """
    if problem.shape == "linear":
        total = F[:, 1] + F[:, 2]
        theta1 = np.divide(F[:, 2], total, out=np.zeros_like(total), where=total > 0.0)
        a0, a1 = 0.5 * np.pi * (1.0 - F[:, 0]), 0.5 * np.pi * theta1
    else:
        G = F if problem.shape == "concave" else 1.0 - F
        if problem.shape == "mixed":
            # The mixed shape replaces f1 by theta1 + sin(4 pi theta1) / (4 pi), which increases with theta1.
            # arcsin of the other two objectives loses precision as theta1 nears 1, and inverting f1 where it is
            # flat (theta1 = 1/4 and 3/4): take the first above 7/8 and the second below.
            a0 = np.arcsin(np.clip(np.hypot(G[:, 1], G[:, 2]), 0.0, 1.0))
            lo, hi = np.full(F.shape[0], 0.875), np.ones(F.shape[0])
            for _ in range(60):
                mid = 0.5 * (lo + hi)
                below = mid + np.sin(4.0 * np.pi * mid) / (4.0 * np.pi) < F[:, 0]
                lo, hi = np.where(below, mid, lo), np.where(below, hi, mid)
            a0 = np.where(a0 > 0.875 * 0.5 * np.pi, 0.25 * np.pi * (lo + hi), a0)
        else:
            a0 = np.arctan2(np.hypot(G[:, 1], G[:, 2]), G[:, 0])
        a1 = np.arctan2(G[:, 2], G[:, 1])
    X = np.full((F.shape[0], n_var), 0.2)
    X[:, :3] = np.column_stack([np.cos(a0), np.sin(a0) * np.cos(a1), np.sin(a0) * np.sin(a1)])
    return np.clip(X, problem.xl, problem.xu)


@pytest.mark.parametrize("k", CEC2009_CF)
def test_cec2009_cf_fronts_are_reached_by_feasible_designs(k: int) -> None:
    problem = make_problem_selection(f"cec2009_cf{k}").instantiate()
    front = _load(f"cec2009_cf{k}")
    assert front.shape[1] == problem.n_obj
    if k >= 8:
        x1 = 2.0 / np.pi * np.arctan2(front[:, 2], np.hypot(front[:, 0], front[:, 1]))
        x2 = _cec2009_cf_x2(k, 2.0 / np.pi * np.arctan2(front[:, 1], front[:, 0]))
    else:
        x1, x2 = front[:, 0], front[:, 0]

    F, G = _evaluate(problem, _cec2009_cf_designs(k, problem.n_var, x1, x2))

    # jMetal's files keep ten significant digits.
    assert np.max(np.abs(F - front)) <= 1e-9
    assert G.max() <= 1e-9


@pytest.mark.parametrize("k", ZXH_CF)
def test_zxh_cf_fronts_are_reached_by_feasible_designs(k: int) -> None:
    problem = make_problem_selection(f"zxh_cf{k}").instantiate()
    front = _load(f"zxh_cf{k}.3d")
    assert front.shape[1] == problem.n_obj == 3

    F, G = _evaluate(problem, _zxh_cf_designs(problem, front, problem.n_var))

    assert np.max(np.abs(F - front)) <= 1e-9
    assert G.max() <= 1e-9


def _cf_samples(name: str, problem: Any, rng: np.random.Generator, n: int) -> np.ndarray:
    """Uniform designs, and as many next to the Pareto set, where uniform designs are seldom feasible."""
    uniform = problem.xl + rng.random((n, problem.n_var)) * (problem.xu - problem.xl)
    near = problem.xl + rng.random((n, problem.n_var)) * (problem.xu - problem.xl)
    noise = 10.0 ** rng.uniform(-5.0, -1.5, size=(n, 1)) * rng.standard_normal((n, problem.n_var))
    if name.startswith("zxh"):
        # Directions of the first M variables scaled to S in [r - 0.05, 1.02], the others near 0.2.
        m, low = problem.n_obj, max(problem.radius - 0.05, 0.0)
        direction = rng.random((n, m)) + 1e-3
        scale = np.sqrt(low + rng.random((n, 1)) * (1.02 - low))
        near[:, :m] = scale * direction / np.linalg.norm(direction, axis=1, keepdims=True)
        near[:, m:] = 0.2 + noise[:, m:]
    else:
        # The Pareto-set designs of the position variables, plus noise on the others.
        k = int(name.removeprefix("cec2009_cf"))
        near = _cec2009_cf_designs(k, problem.n_var, near[:, 0], near[:, 1])
        near[:, problem.n_obj - 1 :] += noise[:, problem.n_obj - 1 :]
    return np.clip(np.vstack([uniform, near]), problem.xl, problem.xu)


@pytest.mark.parametrize("name", [f"cec2009_cf{k}" for k in CEC2009_CF] + [f"zxh_cf{k}" for k in ZXH_CF])
def test_cf_fronts_are_not_dominated_by_random_feasible_designs(name: str) -> None:
    problem = make_problem_selection(name).instantiate()
    F, G = _evaluate(problem, _cf_samples(name, problem, np.random.default_rng(len(name)), 25_000))
    feasible = F[np.all(G <= 0.0, axis=1)]
    front = _load(name if name.startswith("cec") else f"{name}.3d")

    assert front.shape[1] == problem.n_obj and feasible.shape[0] >= 100
    assert not _dominated_by(feasible, front).any()


# CTP1-CTP7 (Deb, Pratap and Meyarivan, 2001): fronts generated from the unconstrained front at g = 1 and the
# constraint boundaries.
CTP = tuple(range(1, 8))


def _ctp_designs(problem: Any, front: np.ndarray) -> np.ndarray:
    """CTP designs whose objectives are ``front``: x1 = f1 and x2 in [0, 1/4] for the g that f2 needs (CTP1:
    ``g exp(-f1 / g) = f2``; CTP2-CTP7: ``g = f1 + f2``), through ``g = 1 + x2^2 + 20 sin^2(2 pi x2)``; the
    other variables at 0."""
    f1, f2 = front[:, 0], front[:, 1]
    if problem.variant == 1:
        lo, hi = np.ones_like(f2), np.full_like(f2, 22.0)
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            below = mid * np.exp(-f1 / mid) < f2
            lo, hi = np.where(below, mid, lo), np.where(below, hi, mid)
        g = 0.5 * (lo + hi)
    else:
        g = f1 + f2
    lo, hi = np.zeros_like(g), np.full_like(g, 0.25)
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        below = mid * mid + 20.0 * np.sin(2.0 * np.pi * mid) ** 2 < g - 1.0
        lo, hi = np.where(below, mid, lo), np.where(below, hi, mid)
    X = np.zeros((front.shape[0], problem.n_var))
    X[:, 0], X[:, 1] = f1, 0.5 * (lo + hi)
    return X


def _ctp_rotated(problem: Any, F: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``u = cos(theta) (f2 - e) - sin(theta) f1`` (the paper's eq. 6 is u = 0) and ``v = sin(theta) (f2 - e) +
    cos(theta) f1``, the argument of the sine of CTP2-CTP7's constraint ``u >= a |sin(b pi v^c)|^d``."""
    sine, cosine = np.sin(problem.theta), np.cos(problem.theta)
    return cosine * (F[:, 1] - problem.e) - sine * F[:, 0], sine * (F[:, 1] - problem.e) + cosine * F[:, 0]


def _ctp_constraint(problem: Any, F: np.ndarray) -> np.ndarray:
    u, v = _ctp_rotated(problem, F)
    return np.asarray(u - problem.a * np.abs(np.sin(problem.b * np.pi * v**problem.c)) ** problem.d)


def _nondominated_rows(F: np.ndarray) -> np.ndarray:
    """The rows of a two-objective set that no other row dominates."""
    F = F[np.lexsort((F[:, 1], F[:, 0]))]
    best = np.minimum.accumulate(F[:, 1])
    return F[np.concatenate([[True], F[1:, 1] < best[:-1]])]


@pytest.mark.parametrize("k", CTP)
def test_ctp_fronts_are_reached_by_feasible_designs(k: int) -> None:
    problem = make_problem_selection(f"ctp{k}").instantiate()
    front = _load(f"ctp{k}")
    assert front.shape[1] == 2

    F, G = _evaluate(problem, _ctp_designs(problem, front))

    assert np.max(np.abs(F - front)) <= 1e-12
    # Where d < 1 (CTP3-CTP5), |sin(b pi v)|^d turns the rounding of the sine at its zeros, about 1e-14, into a G of
    # up to about 1e-7; elsewhere the points on a constraint boundary are feasible up to rounding.
    assert G.max() <= (1e-6 if k in (3, 4, 5) else 1e-12)


@pytest.mark.parametrize("k", CTP)
def test_ctp_fronts_cover_their_feasible_pareto_sets(k: int) -> None:
    problem = make_problem_selection(f"ctp{k}").instantiate()
    front = _load(f"ctp{k}")
    rng = np.random.default_rng(100 + k)
    # Designs around the Pareto set: x1 uniform and g from 1 to 21 through x2, denser near g = 1; half of them with
    # the other variables slightly off 0.
    X = np.zeros((200_000, problem.n_var))
    X[:, 0] = rng.random(200_000)
    X[:, 1] = 0.25 * rng.random(200_000) ** 3
    X[:100_000, 2:] = rng.normal(0.0, 0.005, (100_000, problem.n_var - 2))
    F, G = _evaluate(problem, X)
    feasible = _nondominated_rows(F[np.all(G <= 0.0, axis=1)])

    # No feasible design dominates the front, and the feasible ones it does not dominate lie next to it. (The front
    # of CTP3 and CTP4 is 13 isolated points, which random designs do not reach: it dominates every one of them.)
    assert feasible.shape[0] >= 10
    assert not _dominated_by(feasible, front).any()
    outside = feasible[~_dominated_by(front, feasible)]
    assert outside.shape[0] == 0 if k in (3, 4) else outside.shape[0] > 0
    if outside.shape[0]:
        gap, _ = cKDTree(front).query(outside)
        assert np.max(gap) <= 0.005


def test_ctp1_front_is_the_envelope_of_its_constraint_boundaries() -> None:
    # f2 = g exp(-f1 / g) grows with g, so the least feasible f2 is exp(-f1) (g = 1) or a boundary a_j exp(-b_j f1).
    # With J = 2, the boundaries meet the unconstrained front at f1 = 1/3 and each other at f1 = 2/3.
    problem = make_problem_selection("ctp1").instantiate()
    front = _load("ctp1")
    f1, f2 = front[:, 0], front[:, 1]
    (a1, a2), (b1, b2) = problem.a_j, problem.b_j

    np.testing.assert_allclose(f2, np.maximum.reduce([np.exp(-f1), a1 * np.exp(-b1 * f1), a2 * np.exp(-b2 * f1)]), rtol=1e-15)
    assert front.shape[0] == 1000 and (f1.min(), f1.max()) == (0.0, 1.0)
    first, second, third = f1 <= 1.0 / 3.0, (f1 >= 1.0 / 3.0) & (f1 <= 2.0 / 3.0), f1 >= 2.0 / 3.0
    np.testing.assert_allclose(f2[first], np.exp(-f1[first]), rtol=1e-15)
    np.testing.assert_allclose(f2[second], a1 * np.exp(-b1 * f1[second]), rtol=1e-15)
    np.testing.assert_allclose(f2[third], a2 * np.exp(-b2 * f1[third]), rtol=1e-15)


def _ctp_zeros(problem: Any) -> np.ndarray:
    """The points of the paper's line u = 0 (its eq. 6) where the constraint's sine is 0, v^c = n / b, and f1 <= 1."""
    n = np.arange(0, 100)
    v = (n / problem.b) ** (1.0 / problem.c)
    points = np.column_stack([v * np.cos(problem.theta), problem.e + v * np.sin(problem.theta)])
    return points[points[:, 0] <= 1.0]


@pytest.mark.parametrize("k", (2, 3, 4, 5))
def test_ctp2_to_ctp5_fronts_hold_the_zeros_of_their_constraint_on_the_papers_line(k: int) -> None:
    # The paper's eq. 6, (f2 - e) cos(theta) = f1 sin(theta), is u = 0: the constraint holds there only where its
    # sine is 0. Every front point lies on or above the line, and on the constraint boundary.
    problem = make_problem_selection(f"ctp{k}").instantiate()
    front = _load(f"ctp{k}")
    u, _ = _ctp_rotated(problem, front)
    zeros = _ctp_zeros(problem)

    assert u.min() >= -1e-12
    # With d = 0.5 (CTP3-CTP5), the rounding of the sine at its zeros, about 1e-14, leaves c at up to about 1e-7 there.
    assert np.max(np.abs(_ctp_constraint(problem, front))) <= (1e-6 if problem.d < 1.0 else 1e-12)
    gap, _ = cKDTree(front).query(zeros)
    assert np.max(gap) <= 1e-12
    assert zeros.shape[0] == (16 if k == 5 else 13)
    if k in (3, 4):
        # d = 0.5 gives the boundary a cusp at each zero, and the arches between them are dominated: the front is the
        # 13 isolated points.
        assert front.shape[0] == 13 and np.max(np.abs(u)) <= 1e-12
    elif k == 2:
        # d = 6 flattens the boundary at each zero: 13 short segments that stay within 0.005 of the line.
        assert u.max() <= 0.005 and np.count_nonzero(np.diff(front[:, 0]) > 0.05) == 12
    else:
        # c = 2: the boundary leaves the zero at v = 0 with slope 0.1 sqrt(10 pi) < tan(0.2 pi), so the first arch, up
        # to the f1 of the next zero, is part of the front; beyond it the front is the 15 isolated zeros.
        beyond = front[front[:, 0] > zeros[1, 0]]
        np.testing.assert_allclose(beyond, zeros[2:], rtol=0.0, atol=1e-12)
        assert np.max(u[front[:, 0] < zeros[1, 0]]) == pytest.approx(0.1, abs=1e-6)


def test_ctp6_front_lies_in_the_papers_band_on_its_constraint_boundary() -> None:
    # The paper: the Pareto-optimal region is where 1 <= (f2 - e) sin(theta) + f1 cos(theta) <= 2.
    problem = make_problem_selection("ctp6").instantiate()
    front = _load("ctp6")
    _, v = _ctp_rotated(problem, front)

    assert v.min() >= 1.0 and v.max() <= 2.0
    assert (front[:, 0].min(), front[:, 0].max()) == (0.0, 1.0)
    assert np.max(np.abs(_ctp_constraint(problem, front))) <= 1e-12
    assert np.all(front[:, 1] > 1.0 - front[:, 0])


def test_ctp7_front_is_on_the_unconstrained_front_but_for_its_first_point() -> None:
    # CTP7's feasible windows cut the unconstrained front f2 = 1 - f1 into six pieces. (0, 1) is infeasible, so the
    # least feasible f2 at f1 = 0, on the constraint boundary, is a Pareto-optimal point too.
    problem = make_problem_selection("ctp7").instantiate()
    front = _load("ctp7")
    first, rest = front[0], front[1:]

    assert first[0] == 0.0 and 1.0 < first[1] < 1.1
    assert abs(_ctp_constraint(problem, first[None, :])[0]) <= 1e-12
    np.testing.assert_allclose(rest[:, 1], 1.0 - rest[:, 0], rtol=0.0, atol=1e-15)
    assert np.all(_ctp_constraint(problem, rest) >= -1e-15)
    assert np.count_nonzero(np.diff(rest[:, 0]) > 0.05) == 5 and rest[-1, 0] == 1.0
