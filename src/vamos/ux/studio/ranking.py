"""Panel-free MCDM rankings of loaded fronts for the Studio Results page."""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from vamos.ux.studio.algorithm_catalog import contender_label
from vamos.ux.studio.data import FrontRecord
from vamos.ux.studio.dm import build_decision_view, feasible_indices, rank_by_score
from vamos.ux.studio.front_filters import filter_front, keep_solutions

MCDM_METHODS: dict[str, str] = {
    "weighted_sum": "Weighted sum (equal weights)",
    "tchebycheff": "Tchebycheff (equal weights)",
    "knee": "Knee point",
    "topsis": "TOPSIS (equal weights)",
}


@dataclass(frozen=True)
class Ranking:
    """The top solutions of each front of one problem, and the fronts that could not be ranked."""

    rows: list[dict[str, object]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def problems_in(fronts: Sequence[FrontRecord]) -> list[str]:
    return list(dict.fromkeys(front.problem_name for front in fronts))


def fronts_for(fronts: Sequence[FrontRecord], problem: str | None) -> list[FrontRecord]:
    return [front for front in fronts if problem is None or front.problem_name == problem]


def rank_fronts(
    fronts: Sequence[FrontRecord], *, method: str, top_k: int, problem: str | None = None, feasible_only: bool = True
) -> Ranking:
    """Rank the solutions of every front of ``problem`` by ``method``.

    Objectives are normalized per front before scoring, so ranks compare the
    solutions of one front, not solutions of different algorithms. Warnings
    raised while scoring a front, such as a front without a knee, are reported
    in ``Ranking.warnings``, and so are the solutions left out because an
    objective is NaN or infinite.
    """
    ranking = Ranking()
    for front in fronts_for(fronts, problem):
        finite = np.flatnonzero(np.isfinite(front.points_F).all(axis=1))
        if left_out := front.points_F.shape[0] - finite.size:
            ranking.warnings.append(
                f"{contender_label(front.algorithm_name, front.contender)}: left out {left_out} of {front.points_F.shape[0]} solutions, with NaN or infinite objectives."
            )
            if not finite.size:
                continue
            front = keep_solutions(front, finite)
        if feasible_only and front.constraints is not None:
            front = filter_front(front, feasible_only=True)
            if not front.points_F.shape[0]:
                ranking.warnings.append(f"{contender_label(front.algorithm_name, front.contender)} has no feasible solutions to rank.")
                continue
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", UserWarning)
            view = build_decision_view(front, methods=[method])
        label = contender_label(front.algorithm_name, front.contender)
        for item in caught:
            if issubclass(item.category, UserWarning):
                ranking.warnings.append(f"{label}: {item.message}")
            else:
                warnings.warn_explicit(item.message, item.category, item.filename, item.lineno)
        try:
            order = rank_by_score(view, method)
        except ValueError:
            ranking.warnings.append(
                f"{MCDM_METHODS.get(method, method)} cannot rank the {front.points_F.shape[0]} solutions of {contender_label(front.algorithm_name, front.contender)}."
            )
            continue
        scores = view.mcdm_scores[method]
        feasible = set(feasible_indices(view).tolist()) if front.constraints is not None else None
        for rank, index in enumerate(order[: max(int(top_k), 1)], start=1):
            row: dict[str, object] = {
                "Problem": front.problem_name,
                "Algorithm": contender_label(front.algorithm_name, front.contender),
                "Rank": rank,
                "Score": float(scores[index]),
            }
            if feasible is not None:
                row["Feasible"] = int(index) in feasible
            for objective, value in enumerate(front.points_F[index], start=1):
                row[f"f{objective}"] = float(value)
            ranking.rows.append(row)
    return ranking


def front_summary_rows(fronts: Sequence[FrontRecord]) -> list[dict[str, object]]:
    return [
        {
            "Problem": front.problem_name,
            "Algorithm": contender_label(front.algorithm_name, front.contender),
            "Seeds": len(front.extra.get("seeds", []) or []),
            "Solutions": int(front.points_F.shape[0]),
            "Objectives": int(front.points_F.shape[1]),
        }
        for front in fronts
    ]


__all__ = ["MCDM_METHODS", "Ranking", "front_summary_rows", "fronts_for", "problems_in", "rank_fronts"]
