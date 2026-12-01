from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from vamos.engine.algorithm.components.results import feasible_result_indices
from vamos.foundation.quality_indicators.pareto import pareto_filter
from vamos.run_artifacts import load_run
from vamos.study_artifacts import load_study


@dataclass
class RunRecord:
    suite_name: str | None
    experiment_id: str
    problem_name: str
    algorithm_name: str
    seed: int
    fun: NDArray[Any]
    var: NDArray[Any] | None
    archive_fun: NDArray[Any] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    constraints: NDArray[Any] | None = None
    root: Path | None = None
    #: Development after 1.5.3: the name of the study's contender that ran, shown as given; None for an algorithm.
    contender: str | None = None


@dataclass
class FrontRecord:
    problem_name: str
    algorithm_name: str
    points_F: NDArray[Any]
    points_X: NDArray[Any] | None
    constraints: NDArray[Any] | None = None
    extra: dict[str, Any] = field(default_factory=dict)
    #: Development after 1.5.3: the study's contender of these runs, shown as given; None for an algorithm.
    contender: str | None = None


def load_run_from_directory(run_dir: Path) -> RunRecord:
    """Load one canonical v1 run through the data-only public reader."""
    run_dir = run_dir.resolve()
    stored = load_run(run_dir)
    result = stored.result  # The same verified read that ``load_result`` performs.
    manifest = stored.manifest
    resolved = manifest.resolved_spec
    archive = result.data.get("archive")
    archive_data = archive if isinstance(archive, Mapping) else {}
    labels = manifest.get("labels")
    suite_name = str(labels.get("suite")) if isinstance(labels, Mapping) and labels.get("suite") else None
    return RunRecord(
        suite_name=suite_name,
        experiment_id=manifest.run_id,
        problem_name=_component_name(resolved.get("problem")),
        algorithm_name=_component_name(resolved.get("algorithm")),
        seed=int(resolved["seed"]),
        fun=np.asarray(result.F),
        var=result.X,
        archive_fun=_array_or_none(archive_data.get("F")),
        metadata=manifest.as_dict(),
        constraints=_array_or_none(result.data.get("G")),
        root=run_dir,
    )


def load_runs_from_study(study_dir: Path, *, cache: dict[str, RunRecord] | None = None) -> list[RunRecord]:
    """Load selected successful runs through one canonical StudySummary.

    A canonical run never changes once published, so ``cache`` (keyed by the
    run's manifest path) lets repeated calls read only the runs added since.
    """
    study = load_study(study_dir)
    summary = study.summarize()
    named = isinstance(study.spec.algorithms, Mapping)
    runs: list[RunRecord] = []
    for row in summary.rows:
        if row.selected_run_id is None or row.run_manifest_path is None:
            continue
        run_dir = study.root / Path(row.run_manifest_path).parent
        key = str(run_dir)
        run = cache.get(key) if cache is not None else None
        if run is None:
            run = load_run_from_directory(run_dir)
            if cache is not None:
                cache[key] = run
        run.metadata["study_summary"] = row.as_dict()
        # Development after 1.5.3: a study's problem entries are told apart by their labels, such as DTLZ2 with
        # three and with five objectives; the component name stays for runs without one.
        if row.problem_label:
            run.problem_name = row.problem_label
        # Likewise a named contender, such as NSGA-II with two crossovers, whose name Studio shows as given
        # (contender_label), so that names such as "tuned" and "TUNED" stay apart; the list form keeps its algorithms.
        if named and row.contender:
            run.algorithm_name = run.contender = row.contender
        runs.append(run)
    return runs


def _array_or_none(value: object) -> NDArray[Any] | None:
    return value if isinstance(value, np.ndarray) else None


def _component_name(value: object) -> str:
    if isinstance(value, Mapping):
        resolution = value.get("resolution")
        if isinstance(resolution, Mapping) and isinstance(resolution.get("name"), str):
            return str(resolution["name"])
        component_id = value.get("component_id")
        if isinstance(component_id, str) and ":" in component_id:
            return component_id.split(":", 1)[1].split("@", 1)[0]
    return "unknown"


def build_fronts(
    runs: Iterable[RunRecord],
    *,
    problem_filter: str | None = None,
    merge_seeds: bool = True,
) -> list[FrontRecord]:
    """
    Build per-(problem, algorithm) fronts by optionally merging seeds.
    """
    grouped: dict[tuple[str, str], list[RunRecord]] = {}
    for run in runs:
        if problem_filter and run.problem_name != problem_filter:
            continue
        key = (
            (run.problem_name, run.algorithm_name)
            if merge_seeds
            else (
                f"{run.problem_name}_seed{run.seed}",
                run.algorithm_name,
            )
        )
        grouped.setdefault(key, []).append(run)

    fronts: list[FrontRecord] = []
    for (problem, algorithm), records in grouped.items():
        with_points = [r for r in records if r.fun.size]
        F = np.vstack([r.fun for r in with_points])
        extra: dict[str, Any] = {
            "seeds": [r.seed for r in records],
            "config": records[0].metadata.get("resolved_spec") if records else None,
        }
        # X stays row-aligned with F only when every run stores it.
        X = None
        if all(r.var is not None and len(r.var) == len(r.fun) for r in with_points):
            X = np.vstack([r.var for r in with_points if r.var is not None])
        elif any(r.var is not None for r in with_points):
            extra["note"] = "Some runs store no decision variables, so the merged front has none."
        constraints = None
        if with_points and all(r.constraints is not None for r in with_points):
            constraints = np.vstack([r.constraints for r in with_points if r.constraints is not None])
        if len(with_points) > 1:
            # A merged front keeps the solutions no other seed dominates, among the feasible ones.
            keep = _merged_front_rows(F, constraints)
            F = F[keep]
            X = None if X is None else X[keep]
            constraints = None if constraints is None else constraints[keep]
        fronts.append(
            FrontRecord(
                problem_name=problem,
                algorithm_name=algorithm,
                points_F=F,
                points_X=X,
                constraints=constraints,
                extra=extra,
                contender=records[0].contender if records else None,
            )
        )
    return fronts


def _merged_front_rows(F: NDArray[Any], constraints: NDArray[Any] | None) -> NDArray[np.int_]:
    """Rows that are non-dominated among the feasible rows (the least violated ones when none is feasible)."""
    F = np.asarray(F, dtype=float)
    G = None if constraints is None else np.asarray(constraints, dtype=float).reshape(F.shape[0], -1)
    candidates = feasible_result_indices(F, G, constraint_mode="feasibility")
    if candidates.size == 0:
        return candidates
    _, positions = pareto_filter(F[candidates], return_indices=True)
    return np.asarray(np.sort(candidates[np.asarray(positions, dtype=int)]), dtype=int)


def normalize_objectives(F: NDArray[Any]) -> NDArray[np.float64]:
    F = np.asarray(F, dtype=float)
    mins = F.min(axis=0)
    maxs = F.max(axis=0)
    span = np.where(maxs - mins == 0, 1.0, maxs - mins)
    return np.asarray((F - mins) / span, dtype=float)
