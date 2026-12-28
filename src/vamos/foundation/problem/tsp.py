# problem/tsp.py
from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np

from vamos.foundation.problem._output import objective_output
from vamos.foundation.problem.base import Problem
from vamos.foundation.problem.incremental import IncrementalObjective
from vamos.foundation.problem.optimum import KnownOptimum

from .tsplib import load_tsplib_coords, tsplib_optimum


def _default_coordinates() -> np.ndarray[Any, Any]:
    # Simple layout with a few asymmetric points to avoid symmetry degeneracy.
    return np.array(
        [
            (0.0, 0.0),
            (1.0, 0.0),
            (1.3, 0.8),
            (0.5, 1.5),
            (-0.3, 1.0),
            (-0.6, 0.2),
        ],
        dtype=float,
    )


def _circle_coordinates(n_cities: int) -> np.ndarray[Any, Any]:
    if n_cities < 3:
        raise ValueError("TSP problems require at least 3 cities.")
    angles = np.linspace(0.0, 2.0 * math.pi, num=n_cities, endpoint=False)
    return np.stack([np.cos(angles), np.sin(angles)], axis=1)


def _validate_routes(routes: np.ndarray[Any, Any], n_cities: int) -> None:
    expected = np.arange(n_cities, dtype=int)
    if np.any(routes < 0) or np.any(routes >= n_cities):
        raise ValueError(f"TSP routes must contain city labels in [0, {n_cities - 1}].")
    for row in routes:
        if not np.array_equal(np.sort(row), expected):
            raise ValueError("TSP routes must be valid permutations of each city exactly once.")


def _tour_coordinates(n_cities: int | None, coordinates: Sequence[Sequence[float]] | None, dataset: str | None) -> np.ndarray[Any, Any]:
    if dataset is not None:
        coords = load_tsplib_coords(dataset)
    elif coordinates is not None:
        coords = np.asarray(coordinates, dtype=float)
    elif n_cities is not None:
        coords = _circle_coordinates(int(n_cities))
    else:
        coords = _default_coordinates()
    if coords.ndim != 2 or coords.shape[1] != 2:
        raise ValueError("Coordinates must be an array-like of shape (n_cities, 2).")
    return coords


def _coerce_routes(X: np.ndarray[Any, Any], n_cities: int) -> np.ndarray[Any, Any]:
    try:
        raw_routes = np.asarray(X)
    except ValueError as exc:
        raise ValueError(f"Expected routes of shape (N, {n_cities}).") from exc
    if raw_routes.ndim != 2 or raw_routes.shape[1] != n_cities:
        raise ValueError(f"Expected routes of shape (N, {n_cities}).")
    try:
        numeric_routes = raw_routes.astype(float, copy=False)
    except (TypeError, ValueError) as exc:
        raise ValueError("TSP routes must contain integer city labels.") from exc
    if not np.all(np.isfinite(numeric_routes)) or not np.all(numeric_routes == np.floor(numeric_routes)):
        raise ValueError("TSP routes must contain integer city labels.")
    if np.any(numeric_routes < 0) or np.any(numeric_routes >= n_cities):
        raise ValueError(f"TSP routes must contain city labels in [0, {n_cities - 1}].")
    routes = numeric_routes.astype(int)
    _validate_routes(routes, n_cities)
    return routes


class TSPProblem(Problem):
    """
    Toy multi-objective travelling salesman problem.
    Objective 1: total tour length (closed tour).
    Objective 2: maximum edge length in the tour (encourages balanced legs).
    """

    def __init__(
        self,
        n_cities: int | None = None,
        coordinates: Sequence[Sequence[float]] | None = None,
        dataset: str | None = None,
    ) -> None:
        coords = _tour_coordinates(n_cities, coordinates, dataset)
        self.coordinates = coords
        self.n_var = coords.shape[0]
        self.n_obj = 2
        self.xl = 0
        self.xu = self.n_var - 1
        self.encoding = "permutation"
        self.labels = [f"City {i}" for i in range(self.n_var)]

    def evaluate(self, X: np.ndarray[Any, Any], out: dict[str, np.ndarray[Any, Any]]) -> None:
        routes = _coerce_routes(X, self.n_var)
        coords = self.coordinates
        paths = coords[routes]
        closed_paths = np.concatenate([paths, paths[:, :1, :]], axis=1)
        deltas = np.diff(closed_paths, axis=1)
        edges = np.linalg.norm(deltas, axis=2)
        F = objective_output(out, len(X), self.n_obj)
        F[:, 0] = edges.sum(axis=1)
        F[:, 1] = edges.max(axis=1)

    def describe(self) -> dict[str, Iterable[str] | int]:
        return {
            "n_var": self.n_var,
            "cities": self.labels,
        }


def _two_opt_length(x: Any, state: Any, i: int, j: int, data: Any) -> Any:
    """The length after replacing the edges that follow positions ``i`` and ``j`` of the closed tour ``x``."""
    distances = data[0]
    a, b = x[i], x[i + 1]
    c, d = x[j], x[0 if j + 1 == x.shape[0] else j + 1]
    return state[0] - distances[a, b] - distances[c, d] + distances[a, c] + distances[b, d]


class TourLengthProblem(Problem):
    """The travelling salesman problem: the shortest closed tour, the only objective.

    Distances are Euclidean and rounded to the nearest integer, as TSPLIB's ``EUC_2D`` (Reinelt, 1991), so the lengths
    compare with the published ones; ``rounded=False`` keeps them exact. A packaged ``dataset`` with rounded distances
    has its ``known_optimum``. The moves of the ``two_opt`` neighbourhood are evaluated from the four edges they change.

    Development after 1.6.0: new.
    """

    def __init__(
        self,
        n_cities: int | None = None,
        coordinates: Sequence[Sequence[float]] | None = None,
        dataset: str | None = None,
        *,
        rounded: bool = True,
    ) -> None:
        coords = _tour_coordinates(n_cities, coordinates, dataset)
        distances = np.hypot(coords[:, None, 0] - coords[None, :, 0], coords[:, None, 1] - coords[None, :, 1])
        self.distances = np.floor(distances + 0.5) if rounded else distances
        self.coordinates = coords
        self.n_var = coords.shape[0]
        self.n_obj = 1
        self.xl = 0
        self.xu = self.n_var - 1
        self.encoding = "permutation"
        optimum = tsplib_optimum(dataset) if dataset is not None and rounded else None
        if optimum is not None:
            self.known_optimum = KnownOptimum(optimum, "TSPLIB95, optimal solutions for symmetric TSPs")

    def evaluate(self, X: np.ndarray[Any, Any], out: dict[str, np.ndarray[Any, Any]]) -> None:
        routes = _coerce_routes(X, self.n_var)
        F = objective_output(out, len(X), 1)
        F[:, 0] = self.distances[routes, np.roll(routes, -1, axis=1)].sum(axis=1)

    def incremental(self, neighborhood: str) -> IncrementalObjective | None:
        """How to evaluate a ``two_opt`` move from the edges it changes."""
        return IncrementalObjective(_two_opt_length, (self.distances,)) if neighborhood == "two_opt" else None
