"""Tests for the Panel-free batch hypervolume summaries and MCDM rankings of VAMOS Studio."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from vamos.ux.studio.batch import (
    BatchFailure,
    BatchRun,
    csv_text,
    latex_escape,
    normalized_hypervolumes,
    run_from_result,
    run_rows,
    summary_latex,
    summary_rows,
)
from vamos.ux.studio.data import FrontRecord
from vamos.ux.studio.dm import build_decision_view, rank_by_score
from vamos.ux.studio.ranking import front_summary_rows, problems_in, rank_fronts


def _run(algorithm: str, seed: int, points: list[list[float]], G: list[list[float]] | None = None) -> BatchRun:
    return BatchRun(
        problem="p",
        algorithm=algorithm,
        seed=seed,
        F=np.asarray(points, dtype=float),
        G=None if G is None else np.asarray(G, dtype=float),
    )


def test_hypervolume_uses_the_batch_normalization_and_reference_point() -> None:
    runs = [_run("A", 0, [[0.0, 1.0], [1.0, 0.0]]), _run("B", 0, [[0.5, 0.5]])]

    hv = normalized_hypervolumes(runs)

    # A: boxes [0,1.1]x[1,1.1] and [1,1.1]x[0,1.1] overlap in [1,1.1]^2.
    assert hv[0] == pytest.approx(1.1 * 0.1 + 0.1 * 1.1 - 0.1 * 0.1)
    assert hv[1] == pytest.approx(0.6 * 0.6)


def test_hypervolume_ignores_infeasible_solutions() -> None:
    runs = [
        _run("A", 0, [[0.0, 1.0], [1.0, 0.0]]),
        _run("B", 0, [[0.0, 0.0], [0.5, 0.5]], G=[[1.0], [-1.0]]),
    ]

    hv = normalized_hypervolumes(runs)

    assert runs[1].feasible_F.tolist() == [[0.5, 0.5]]
    assert hv[1] == pytest.approx(0.6 * 0.6)


def test_a_run_without_feasible_solutions_scores_zero() -> None:
    runs = [_run("A", 0, [[0.0, 1.0], [1.0, 0.0]]), _run("B", 0, [[0.5, 0.5]], G=[[2.0]])]

    assert normalized_hypervolumes(runs)[1] == 0.0


def test_summary_marks_the_best_mean_and_counts_failures() -> None:
    runs = [_run("A", 0, [[0.0]]), _run("A", 1, [[0.0]]), _run("B", 0, [[0.0]])]
    failures = [BatchFailure("p", "B", 1, "boom")]

    rows = summary_rows(runs, [0.5, 0.7, 0.4], failures)

    by_algorithm = {row["Algorithm"]: row for row in rows}
    assert by_algorithm["A"]["HV mean"] == pytest.approx(0.6)
    assert by_algorithm["A"]["HV std"] == pytest.approx(np.std([0.5, 0.7], ddof=1))
    assert by_algorithm["A"]["Best"] == "yes"
    assert by_algorithm["B"]["Best"] == ""
    assert by_algorithm["B"]["Failed"] == 1


def test_run_from_result_requires_objectives_and_keeps_constraints() -> None:
    run = run_from_result("p", "A", 3, {"F": [[1.0, 2.0]], "G": [[0.0]]})

    assert run.F.shape == (1, 2)
    assert run.G is not None and run.G.shape == (1, 1)
    with pytest.raises(RuntimeError, match="no objectives"):
        run_from_result("p", "A", 3, {})


def test_exports_are_plain_text_tables() -> None:
    runs = [_run("NSGA_II", 0, [[0.0, 1.0]])]
    rows = summary_rows(runs, [0.25])

    text = csv_text(run_rows(runs, [0.25]))
    latex = summary_latex(rows)

    assert text.splitlines()[0] == "Problem,Algorithm,Seed,HV,Points,Feasible points"
    assert r"NSGA\_II" in latex
    assert r"\textbf{0.2500}" in latex
    assert latex_escape("a&b%c") == r"a\&b\%c"
    assert csv_text([]) == ""


def _front(algorithm: str, points: list[list[float]], problem: str = "p") -> FrontRecord:
    return FrontRecord(problem, algorithm, np.asarray(points, dtype=float), None, extra={"seeds": [0, 1]})


def test_ranking_orders_each_front_of_the_selected_problem() -> None:
    fronts = [
        _front("A", [[0.9, 0.0], [0.1, 0.2], [0.0, 1.0]]),
        _front("B", [[0.5, 0.5]], problem="q"),
    ]

    ranking = rank_fronts(fronts, method="weighted_sum", top_k=2, problem="p")

    assert [row["Algorithm"] for row in ranking.rows] == ["A", "A"]
    assert ranking.rows[0]["f1"] == pytest.approx(0.1)
    assert [row["Rank"] for row in ranking.rows] == [1, 2]
    assert problems_in(fronts) == ["p", "q"]
    assert front_summary_rows(fronts)[0]["Seeds"] == 2


def test_a_method_that_cannot_rank_a_front_reports_it() -> None:
    fronts = [_front("A", [[0.1, 0.2, 0.3], [0.3, 0.2, 0.1]])]

    ranking = rank_fronts(fronts, method="knee", top_k=5)

    assert ranking.rows == []
    assert "cannot rank" in ranking.warnings[0]


@pytest.mark.filterwarnings("error::RuntimeWarning")
@pytest.mark.parametrize("method", ["weighted_sum", "tchebycheff", "knee", "topsis"])
def test_solutions_with_values_that_are_not_finite_are_left_out_of_the_ranking(method: str) -> None:
    lost = _front("B", [[np.nan, 0.0]])
    front = replace(_front("A", [[0.0, np.inf], [1.0, 2.0], [1.1, 1.1], [2.0, 1.0]]), constraints=np.zeros((4, 1)))

    ranking = rank_fronts([lost, front], method=method, top_k=5)

    assert [row["f1"] for row in ranking.rows][0] == 1.1
    assert sorted(row["f1"] for row in ranking.rows) == [1.0, 1.1, 2.0]
    assert np.isfinite([row["Score"] for row in ranking.rows]).all()
    assert ranking.warnings == [
        f"{name}: left out 1 of {size} solutions, with NaN or infinite objectives." for name, size in (("B", 1), ("A", 4))
    ]


def test_ranking_reports_a_front_without_knee() -> None:
    f1 = np.linspace(0.0, 1.0, 5)
    fronts = [_front("A", np.column_stack([f1, 1.0 - f1**2]).tolist())]

    ranking = rank_fronts(fronts, method="knee", top_k=1)

    assert len(ranking.rows) == 1
    assert any("no knee" in warning for warning in ranking.warnings)


def test_knee_ranking_keeps_the_fallback_extreme_of_a_front_without_knee() -> None:
    # Linear front with the interior point first: every knee score is 0.
    front = _front("A", [[0.5, 0.5], [0.0, 1.0], [1.0, 0.0]])

    with pytest.warns(UserWarning, match="no knee"):
        order = rank_by_score(build_decision_view(front, methods=["knee"]), "knee")
    ranking = rank_fronts([front], method="knee", top_k=1)

    assert order[0] == 1
    assert (ranking.rows[0]["f1"], ranking.rows[0]["f2"]) == (0.0, 1.0)
    assert any("no knee" in warning for warning in ranking.warnings)


@pytest.mark.parametrize("method", ["weighted_sum", "tchebycheff", "knee", "topsis"])
def test_ranking_excludes_infeasible_by_default(method: str) -> None:
    # The infeasible (0.05, 0.05) would win every method.
    points = np.array([[0.05, 0.05], [0.1, 0.9], [0.5, 0.4], [0.9, 0.1]])
    constraints = np.array([[1.0], [0.0], [0.0], [0.0]])
    front = FrontRecord("p", "A", points, None, constraints=constraints, extra={"seeds": [0]})

    ranking = rank_fronts([front], method=method, top_k=1)

    assert (ranking.rows[0]["f1"], ranking.rows[0]["f2"]) != (0.05, 0.05)
    assert ranking.rows[0]["Feasible"] is True


# One registered problem per encoding that Studio's Batch Comparison offers.
_BATCH_PROBLEM_BY_ENCODING = {"real": "zdt1", "binary": "zdt5", "permutation": "tsp6", "integer": "int_alloc", "mixed": "mixed_design"}


@pytest.mark.parametrize("encoding", sorted(_BATCH_PROBLEM_BY_ENCODING))
def test_every_algorithm_offered_for_an_encoding_runs_in_a_batch(encoding: str, tmp_path) -> None:
    # A batch whose plan is valid must also run: every algorithm Studio offers for the
    # encoding completes its task with the default configuration the plan resolved.
    from vamos.study_artifacts import create_study
    from vamos.ux.studio.algorithm_catalog import algorithms_for_encoding
    from vamos.ux.studio.batch_studies import batch_spec, check_plan

    algorithms = algorithms_for_encoding(encoding)
    spec = batch_spec(
        problems=[_BATCH_PROBLEM_BY_ENCODING[encoding]],
        algorithms=list(algorithms),
        seeds=[0],
        max_evaluations=24,
        pop_size=8,
        on_error="continue",
    )
    output = tmp_path / "batch"
    assert check_plan(spec, output).valid

    rows = create_study(spec, output=output).run().summarize().rows
    failed = {row.algorithm_id: (row.failure or {}).get("message") for row in rows if row.state != "succeeded"}

    assert failed == {}
    assert len(rows) == len(algorithms)


@pytest.mark.parametrize("encoding", sorted(_BATCH_PROBLEM_BY_ENCODING))
def test_an_algorithm_that_studio_does_not_offer_for_an_encoding_cannot_run_it(encoding: str) -> None:
    import vamos
    from vamos.ux.studio.algorithm_catalog import algorithms_for_encoding, studio_algorithms

    offered = algorithms_for_encoding(encoding)

    assert {"nsgaii", "ccmo", "ctaea", "cmoeams"} <= set(offered)
    for algorithm in set(studio_algorithms()) - set(offered):
        with pytest.raises(ValueError, match="encoding"):
            vamos.optimize(_BATCH_PROBLEM_BY_ENCODING[encoding], algorithm=algorithm, max_evaluations=24, pop_size=8, seed=0)
