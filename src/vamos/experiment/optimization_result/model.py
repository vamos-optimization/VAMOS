from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, Literal, TypedDict, cast, overload

import numpy as np
from numpy.typing import NDArray

from vamos.foundation.exceptions import NoSolutionsError, ResultSelectionError
from vamos.foundation.quality_indicators.pareto import pareto_filter

from .ranking import BestMethod, RankingMethod, RankingSource, normalize_best_method, selection_candidates, warn_if_knee_alias
from .ranking import top_k as rank_top_k
from .ranking import top_k_report as build_top_k_report
from .search import Incumbent, SearchTrace

if TYPE_CHECKING:
    from vamos.experiment.artifacts.models import RunManifest


class BestResult(TypedDict):
    X: NDArray[np.generic] | None
    F: NDArray[np.float64]
    index: int
    front_index: int


class TopKResult(TypedDict):
    X: NDArray[np.generic] | None
    F: NDArray[np.float64]
    indices: NDArray[np.int_]
    scores: NDArray[np.float64]
    source: RankingSource
    method: RankingMethod


class FeasibilitySummary(TypedDict):
    n_solutions: int
    n_feasible: int
    min_violation: float


class OptimizationResult:
    """
    Container returned by optimize() with Pareto front data and selection helpers.

    Use `vamos.ux.api` for summaries, plotting, and export helpers.
    """

    F: NDArray[np.float64] | None
    X: NDArray[np.generic] | None
    data: dict[str, Any]
    meta: dict[str, Any]

    def __init__(
        self,
        payload: Mapping[str, Any],
        *,
        meta: Mapping[str, Any] | None = None,
        manifest: RunManifest | None = None,
    ):
        self.F = payload.get("F")
        self.X = payload.get("X")
        self.data = dict(payload)
        self.meta = dict(meta or {})
        self._manifest = manifest

    def __len__(self) -> int:
        return len(self.F) if self.F is not None else 0

    def __repr__(self) -> str:
        n_sol = len(self)
        n_obj = self.F.shape[1] if self.F is not None and len(self.F) > 0 else 0
        return f"OptimizationResult({n_sol} solutions, {n_obj} objectives)"

    @property
    def n_objectives(self) -> int:
        return self.F.shape[1] if self.F is not None and len(self.F) > 0 else 0

    @property
    def manifest(self) -> RunManifest | None:
        """Immutable source manifest when this result was loaded from a run."""
        return self._manifest

    @property
    def incumbent(self) -> Incumbent | None:
        """The best solution that a single-objective run evaluated, whether or not its final rows ``X`` and ``F`` keep it.

        Less constraint violation is better, then a lower objective. ``None`` with several objectives, whose best
        solutions are :meth:`front`, and in results without the record, such as those saved by VAMOS 1.6.0 and earlier.

        Development after 1.6.0: new.
        """
        return cast("Incumbent | None", self.data.get("incumbent"))

    @property
    def trace(self) -> SearchTrace | None:
        """How the :attr:`incumbent` improved during the run, when ``optimize`` had ``trace=True``; otherwise ``None``.

        Development after 1.6.0: new.
        """
        return cast("SearchTrace | None", self.data.get("trace"))

    @property
    def optimum_gap(self) -> float | None:
        """The objective of the :attr:`incumbent` minus the problem's ``known_optimum``.

        ``None`` when the problem gives no known optimum or no solution is feasible. It is negative when the run improves
        a best known value that is not proven optimal, or by rounding.

        Development after 1.6.0: new.
        """
        incumbent, optimum = self.incumbent, self.meta.get("known_optimum")
        if incumbent is None or not incumbent["feasible"] or not isinstance(optimum, Mapping):
            return None
        return incumbent["value"] - float(optimum["value"])

    @overload
    def front(self, *, return_indices: Literal[False] = False, feasible_only: bool = True) -> NDArray[np.float64] | None: ...

    @overload
    def front(self, *, return_indices: Literal[True], feasible_only: bool = True) -> tuple[NDArray[np.float64], NDArray[np.int_]]: ...

    def front(
        self,
        *,
        return_indices: bool = False,
        feasible_only: bool = True,
    ) -> NDArray[np.float64] | tuple[NDArray[np.float64], NDArray[np.int_]] | None:
        """Non-dominated rows of the top-level ``F``, feasible solutions first.

        When the result carries constraint values ``G`` for its rows, only the
        feasible rows are Pareto-filtered or, when none is feasible, the least
        violated ones: the rule the algorithms use for their non-dominated
        results. ``feasible_only=False`` filters every row by ``F`` alone, as
        VAMOS 1.1.0 and earlier did. The indices refer to the top-level
        ``X``/``F`` arrays.
        """
        if self.F is None:
            return pareto_filter(None, return_indices=True) if return_indices else None
        F = np.asarray(self.F, dtype=float)
        candidates = selection_candidates(F, self.data.get("G"), feasible_only=feasible_only)
        front_F, local_idx = pareto_filter(F[candidates], return_indices=True)
        front_idx = np.asarray(candidates[np.asarray(local_idx, dtype=int)], dtype=int)
        if return_indices:
            return front_F, front_idx
        return front_F

    def feasibility(self) -> FeasibilitySummary:
        """How many rows of the top-level result are feasible, and the smallest constraint violation among them.

        The violation of a row is the sum of the positive parts of its constraint values ``G``, so it is 0
        exactly when the row is feasible (``g(x) <= 0``). ``min_violation`` is therefore 0 when some row is
        feasible; a run without feasible solutions has ``n_feasible == 0`` and the violation of its least
        violated row. A result without ``G`` counts every row as feasible, and an empty one has a
        ``min_violation`` of ``inf``.
        """
        n = 0 if self.F is None else int(np.asarray(self.F).shape[0])
        G = self.data.get("G")
        if G is None:
            return {"n_solutions": n, "n_feasible": n, "min_violation": 0.0 if n else float("inf")}
        G_arr = np.asarray(G, dtype=float)
        if G_arr.ndim != 2 or G_arr.shape[0] != n:
            raise ResultSelectionError(f"The constraint values G have shape {G_arr.shape}, which does not match the {n} result rows.")
        violation = np.sum(np.maximum(G_arr, 0.0), axis=1)
        return {
            "n_solutions": n,
            "n_feasible": int(np.count_nonzero(violation == 0.0)),
            "min_violation": float(violation.min()) if n else float("inf"),
        }

    def best(self, method: BestMethod = "balanced_sum", *, feasible_only: bool = True) -> BestResult:
        """One solution of :meth:`front`, chosen by ``method``.

        ``balanced_sum`` (default) minimizes the sum of objectives normalized over
        the front; ``balanced`` minimizes their maximum; ``min_f1`` and ``min_f2``
        minimize one objective. ``knee`` is a deprecated alias of ``balanced_sum``,
        not a knee point; use :func:`vamos.ux.api.knee_point_scores` for a
        geometric knee. ``feasible_only`` is passed to :meth:`front`.
        """
        if self.F is None or len(self.F) == 0:
            raise NoSolutionsError("No solutions available.")

        resolved_method = normalize_best_method(method)
        warn_if_knee_alias(resolved_method)
        front_F, front_idx = self.front(return_indices=True, feasible_only=feasible_only)
        if len(front_F) == 0:
            raise NoSolutionsError("No solutions available.")

        if resolved_method in {"balanced_sum", "knee"}:
            F_norm = (front_F - front_F.min(axis=0)) / (np.ptp(front_F, axis=0) + 1e-12)
            front_pos = int(np.argmin(F_norm.sum(axis=1)))
        elif resolved_method == "min_f1":
            front_pos = int(np.argmin(front_F[:, 0]))
        elif resolved_method == "min_f2":
            if front_F.shape[1] < 2:
                raise ResultSelectionError(f"'min_f2' requires at least 2 objectives, but this result has {front_F.shape[1]}.")
            front_pos = int(np.argmin(front_F[:, 1]))
        elif resolved_method == "balanced":
            F_norm = (front_F - front_F.min(axis=0)) / (np.ptp(front_F, axis=0) + 1e-12)
            front_pos = int(np.argmin(F_norm.max(axis=1)))
        else:
            raise AssertionError(f"Unhandled best() method '{resolved_method}'.")

        idx = int(front_idx[front_pos])
        return {
            "X": self.X[idx] if self.X is not None else None,
            "F": self.F[idx],
            "index": idx,
            "front_index": front_pos,
        }

    def top_k(
        self,
        k: int = 100,
        *,
        source: RankingSource = "auto",
        method: RankingMethod = "balanced_sum",
        nondominated_only: bool = True,
        weights: NDArray[np.float64] | None = None,
        feasible_only: bool = True,
    ) -> TopKResult:
        """Up to ``k`` solutions of ``source``, ranked by ``method``.

        ``source="auto"`` (default) ranks the external archive when the result has
        one and the top-level result otherwise; ``"result"``, ``"archive"`` and
        ``"population"`` select one explicitly. When the source carries
        constraint values ``G`` for its rows, only its feasible rows are ranked
        or, when none is feasible, the least violated ones; ``feasible_only=False``
        ranks every row. ``method="knee"`` is a deprecated alias of
        ``"balanced_sum"``.
        """
        warn_if_knee_alias(method)
        return cast(
            TopKResult,
            rank_top_k(
                self,
                k=k,
                source=source,
                method=method,
                nondominated_only=nondominated_only,
                weights=weights,
                feasible_only=feasible_only,
            ),
        )

    def top_k_report(
        self,
        k: int = 100,
        *,
        source: RankingSource = "auto",
        method: RankingMethod = "balanced_sum",
        nondominated_only: bool = True,
        weights: NDArray[np.float64] | None = None,
        feasible_only: bool = True,
    ) -> list[dict[str, Any]]:
        """The :meth:`top_k` selection as one row per solution, with its objectives and variables."""
        warn_if_knee_alias(method)
        return build_top_k_report(
            result=self,
            k=k,
            source=source,
            method=method,
            nondominated_only=nondominated_only,
            weights=weights,
            feasible_only=feasible_only,
        )

    def explain_defaults(self) -> dict[str, object]:
        explained: dict[str, object] = {}
        resolved = self.meta.get("run_artifact_resolved_spec")
        sources = self.meta.get("default_sources")
        if resolved is not None:
            explained["resolved_spec"] = resolved
        if sources is not None:
            explained["default_sources"] = sources
        return explained


__all__ = ["BestResult", "FeasibilitySummary", "OptimizationResult", "TopKResult"]
