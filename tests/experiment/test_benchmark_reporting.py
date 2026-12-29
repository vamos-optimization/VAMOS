import csv
import json
import logging
import math
import re
import warnings
from pathlib import Path

import numpy as np
import pytest

from vamos.engine.algorithm.catalog import ENABLED_ALGORITHMS, runs_on
from vamos.experiment.benchmark import runner
from vamos.experiment.benchmark.report import BenchmarkReport, BenchmarkReportConfig
from vamos.experiment.benchmark.runner import load_benchmark_result, run_benchmark_suite
from vamos.experiment.benchmark.suites import BenchmarkExperiment, BenchmarkSuite, get_benchmark_suite, list_benchmark_suites


def test_suite_registry_contains_defaults():
    names = list_benchmark_suites()
    assert "ZDT_small" in names
    assert "CEC2009_UF_CF_curved" in names
    assert "LSMOP_large" in names
    assert "Constrained_CDTLZ_MW_DCDTLZ" in names
    suite = get_benchmark_suite("ZDT_small")
    assert suite.experiments
    assert suite.default_algorithms


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_report_pipeline_on_fake_csv(tmp_path: Path):
    pd = pytest.importorskip("pandas")
    rng = np.random.default_rng(0)
    suite = get_benchmark_suite("ZDT_small")
    summary_dir = tmp_path / "summary"
    summary_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for problem in ["zdt1", "zdt2"]:
        for alg in ["a1", "a2"]:
            for seed in [0, 1]:
                rows.append(
                    {
                        "problem": problem,
                        "algorithm": alg,
                        "engine": "numpy",
                        "seed": seed,
                        "n_var": 30,
                        "n_obj": 2,
                        "hv": 0.8 + 0.01 * rng.random(),
                        "indicator_igd_plus": 0.2 + 0.01 * rng.random(),
                    }
                )
    df = pd.DataFrame(rows)

    class _SummaryResult:
        def __init__(self):
            self.suite = suite

        def summary_rows(self):
            return tuple(df.to_dict(orient="records"))

    result = _SummaryResult()
    report = BenchmarkReport(
        result=result,
        config=BenchmarkReportConfig(metrics=["hv", "igd_plus"], alpha=0.1),
        output_dir=summary_dir,
    )

    tidy = report.aggregate_metrics()
    assert not tidy.empty
    assert set(tidy["metric"].unique()) == {"hv", "igd_plus"}

    stats = report.compute_statistics()
    assert "hv" in stats

    tables = report.generate_latex_tables()
    hv_table = tables.get("hv")
    assert hv_table is not None and hv_table.exists()
    content = hv_table.read_text(encoding="utf-8")
    assert "\\textbf" in content

    # Plots are optional; ensure the function does not raise.
    report.generate_plots()


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_report_ranks_runs_without_feasible_solutions_last(tmp_path: Path):
    pd = pytest.importorskip("pandas")
    pytest.importorskip("scipy")
    rows = []
    for problem in ["mw2", "mw3"]:
        for algorithm, offset in [("a1", 0.1), ("a2", 0.2), ("never_feasible", None)]:
            for seed in range(5):
                rows.append(
                    {
                        "problem": problem,
                        "algorithm": algorithm,
                        "engine": "numpy",
                        "seed": seed,
                        "n_obj": 2,
                        "n_feasible": 20 if offset is not None else 0,
                        # derive_summary_rows gives a run without feasible solutions HV 0 and IGD+ +inf.
                        "hv": 1.0 - offset - 0.01 * seed if offset is not None else 0.0,
                        "indicator_igd_plus": offset + 0.01 * seed if offset is not None else math.inf,
                    }
                )

    class _SummaryResult:
        suite = get_benchmark_suite("Constrained_CDTLZ_MW_DCDTLZ")

        def summary_rows(self):
            return tuple(rows)

    report = BenchmarkReport(
        result=_SummaryResult(),
        config=BenchmarkReportConfig(metrics=["hv", "igd_plus"], alpha=0.05),
        output_dir=tmp_path / "summary",
    )

    stats = report.compute_statistics()
    for metric in ("hv", "igd_plus"):
        friedman = stats[metric]["friedman"]
        assert friedman is not None
        assert dict(zip(stats[metric]["pivot_mean"].columns, friedman.avg_ranks)) == {"a1": 1.0, "a2": 2.0, "never_feasible": 3.0}
    assert report.generate_latex_tables()
    report.generate_plots()
    lab = report.generate_lab_outputs()
    for indicator in ("HV", "IGD+"):
        table = pd.read_csv(lab["wilcoxon"] / f"Wilcoxon-{indicator}.csv", sep="\t", index_col=0)
        assert table.loc["a1", "never_feasible"] == "++"
        assert table.loc["a2", "never_feasible"] == "++"


def _igd_plus_report(output_dir: Path, values: dict[tuple[str, str], list[float]]) -> BenchmarkReport:
    rows = tuple(
        {"problem": problem, "algorithm": algorithm, "engine": "numpy", "seed": seed, "indicator_igd_plus": value}
        for (problem, algorithm), seed_values in values.items()
        for seed, value in enumerate(seed_values)
    )

    class _SummaryResult:
        suite = get_benchmark_suite("Constrained_CDTLZ_MW_DCDTLZ")

        def summary_rows(self):
            return rows

    return BenchmarkReport(
        result=_SummaryResult(),
        config=BenchmarkReportConfig(metrics=["igd_plus"], alpha=0.05),
        output_dir=output_dir,
    )


def _runtime_warnings(caught: list[warnings.WarningMessage]) -> list[str]:
    return [str(warning.message) for warning in caught if issubclass(warning.category, RuntimeWarning)]


def test_report_ties_infeasible_means_shared_by_two_algorithms(tmp_path: Path):
    pytest.importorskip("pandas")
    pytest.importorskip("scipy")

    # Mean IGD+ of a1 minus a2 on p2..p10: a1 is better on eight problems and worse on one.
    gaps = [-0.09, -0.015, -0.034, -0.137, 0.133, -0.127, -0.083, -0.199, -0.196]

    def values(penalty: float) -> dict[tuple[str, str], list[float]]:
        # On p0 and p1, a1 and a2 never find a feasible solution: both means are the penalty.
        means: dict[tuple[str, str], float] = {}
        for index, gap in enumerate([None, None, *gaps]):
            a2 = 0.5 + 0.01 * index
            means[(f"p{index}", "a1")] = penalty if gap is None else a2 + gap
            means[(f"p{index}", "a2")] = penalty if gap is None else a2
            # Constant, so the penalty minus a3 is the same gap on p0 and p1, as +inf is.
            means[(f"p{index}", "a3")] = 0.8
        return {key: [mean + 0.001 * seed for seed in range(5)] for key, mean in means.items()}

    def mean_tests(report: BenchmarkReport) -> list[tuple[object, ...]]:
        return [(item.algo_i, item.algo_j, item.statistic, item.p_value) for item in report.compute_statistics()["igd_plus"]["wilcoxon"]]

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        shared = mean_tests(_igd_plus_report(tmp_path / "inf", values(math.inf)))

    # Equal finite penalties, worse than every feasible value, are plain ties: with the
    # two tied problems a1 beats a2 (p = 0.035); dropping them would give p = 0.055.
    assert shared == mean_tests(_igd_plus_report(tmp_path / "tied", values(9.0)))
    assert all(math.isfinite(p_value) for *_, p_value in shared)
    assert not _runtime_warnings(caught)


def test_report_latex_marks_tie_seeds_where_no_algorithm_is_feasible(tmp_path: Path):
    pytest.importorskip("pandas")
    pytest.importorskip("scipy")
    # a1 minus a2 for the nine feasible runs: a1 is better in eight and worse in one.
    gaps = [-0.09, -0.015, -0.034, -0.137, 0.133, -0.127, -0.083, -0.199, -0.196]

    def values(penalty: float) -> dict[tuple[str, str], list[float]]:
        # Neither algorithm finds a feasible solution in two of its runs.
        a2 = [0.5 + 0.01 * seed for seed in range(len(gaps))]
        return {("p1", "a1"): [penalty, penalty, *(x + gap for x, gap in zip(a2, gaps))], ("p1", "a2"): [penalty, penalty, *a2]}

    def marks(report: BenchmarkReport) -> dict[str, list[str]]:
        table = report.generate_latex_tables()["igd_plus"].read_text(encoding="utf-8")
        return {line.split(" &")[0]: re.findall(r"\$\^\{(.)\}\$", line) for line in table.splitlines() if line.startswith("p1 &")}

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        shared = marks(_igd_plus_report(tmp_path / "inf", values(math.inf)))

    # The rank-sum test ranks the four runs without feasible solutions as ties at the
    # worst rank, as it would an equal finite penalty: a2 is significantly worse (p = 0.041).
    assert shared == marks(_igd_plus_report(tmp_path / "tied", values(9.0))) == {"p1": ["-"]}
    assert not _runtime_warnings(caught)


def _metric_report(output_dir: Path, metric: str, values: dict[tuple[str, str], list[float]], *, alpha: float = 0.05) -> BenchmarkReport:
    rows = tuple(
        {"problem": problem, "algorithm": algorithm, "engine": "numpy", "seed": seed, f"indicator_{metric}": value}
        for (problem, algorithm), seed_values in values.items()
        for seed, value in enumerate(seed_values)
    )

    class _SummaryResult:
        suite = get_benchmark_suite("ZDT_small")

        def summary_rows(self):
            return rows

    return BenchmarkReport(
        result=_SummaryResult(),
        config=BenchmarkReportConfig(metrics=[metric], alpha=alpha, emit_lab_outputs=False),
        output_dir=output_dir,
    )


def _latex_cells(path: Path) -> dict[str, list[str]]:
    cells: dict[str, list[str]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if re.match(r"^p\d+ &", line):
            parts = [part.strip() for part in line.rstrip().removesuffix("\\\\").split("&")]
            cells[parts[0]] = parts[1:]
    return cells


def test_per_problem_markers_use_rank_sum_test(tmp_path: Path):
    pytest.importorskip("pandas")
    pytest.importorskip("scipy")
    # Runs with the same seed are independent: every a1 run beats every a2 run, which
    # the rank-sum test finds (exact p = 2/252); a signed-rank test on 5 pairs cannot.
    values = {("p1", "a1"): [0.10, 0.11, 0.12, 0.13, 0.14], ("p1", "a2"): [0.24, 0.20, 0.23, 0.21, 0.22]}
    report = _metric_report(tmp_path, "igd_plus", values)

    best, other = _latex_cells(report.generate_latex_tables()["igd_plus"])["p1"]

    assert best.startswith("\\textbf{") and "$^" not in best
    assert other.endswith("$^{-}$")


@pytest.mark.parametrize("metric", ["avg_hausdorff", "hausdorff", "eps", "epsilon_add"])
def test_lower_is_better_for_every_distance_indicator(tmp_path: Path, metric: str):
    pytest.importorskip("pandas")
    pytest.importorskip("scipy")
    values = {("p1", "a1"): [0.10, 0.11, 0.12, 0.13, 0.14], ("p1", "a2"): [0.20, 0.21, 0.22, 0.23, 0.24]}
    report = _metric_report(tmp_path, metric, values)

    smaller, larger = _latex_cells(report.generate_latex_tables()[metric])["p1"]

    assert smaller.startswith("\\textbf{")
    assert "textbf" not in larger


def test_report_and_lab_share_one_indicator_orientation():
    from vamos.experiment.benchmark.lab_summary import _INDICATOR_ALIASES
    from vamos.experiment.benchmark.report_utils import higher_is_better

    for alias, lab_name in _INDICATOR_ALIASES.items():
        assert higher_is_better(alias) is higher_is_better(lab_name) is (lab_name == "HV"), alias
    for name in ("hv", "HV", "hypervolume", "hv_approx", "whv_rect", "weighted_hv"):
        assert higher_is_better(name), name
    for name in ("hausdorff", "epsilon_add", "IGD", "AVGHD", "Time", "spread"):
        assert not higher_is_better(name), name


def test_too_few_runs_to_reach_alpha_warn_and_note_the_table(tmp_path: Path, caplog: pytest.LogCaptureFixture):
    pytest.importorskip("pandas")
    pytest.importorskip("scipy")
    # With 3 runs per algorithm the smallest two-sided rank-sum p-value is 2/20 = 0.1.
    values = {("p1", "a1"): [0.10, 0.11, 0.12], ("p1", "a2"): [0.20, 0.21, 0.22]}
    report = _metric_report(tmp_path, "igd_plus", values)

    with caplog.at_level(logging.WARNING, logger="vamos.experiment.benchmark.report"):
        table = report.generate_latex_tables()["igd_plus"].read_text(encoding="utf-8")

    assert "$^" not in table
    assert "smallest attainable p-value is 0.1" in table
    assert any("p1" in record.getMessage() and "0.1" in record.getMessage() for record in caplog.records)


@pytest.mark.parametrize(
    ("n_a", "n_b", "expected"),
    [(3, 3, 0.1), (5, 5, 2 / 252), (1, 1, 1.0), (0, 5, 1.0), (2000, 3, 2 / 1_337_337_001), (2000, 2000, 0.0)],
)
def test_min_rank_sum_p_value_handles_large_run_counts(n_a: int, n_b: int, expected: float):
    from vamos.experiment.benchmark.report_utils import min_rank_sum_p_value

    assert min_rank_sum_p_value(n_a, n_b) == pytest.approx(expected, rel=1e-12, abs=0.0)


def test_min_rank_sum_p_value_does_not_overflow_at_515_runs():
    from vamos.experiment.benchmark.report_utils import min_rank_sum_p_value

    # C(1030, 515) does not fit in a float; the floor is about 7e-309, not an OverflowError.
    floor = min_rank_sum_p_value(515, 515)
    assert 0.0 < floor < 1e-300


def test_report_with_many_runs_per_algorithm_marks_differences(tmp_path: Path):
    pytest.importorskip("pandas")
    pytest.importorskip("scipy")
    values = {("p1", "a1"): [0.1 + 1e-4 * seed for seed in range(520)], ("p1", "a2"): [0.2 + 1e-4 * seed for seed in range(520)]}
    report = _metric_report(tmp_path, "igd_plus", values)

    best, other = _latex_cells(report.generate_latex_tables()["igd_plus"])["p1"]

    assert best.startswith("\\textbf{")
    assert other.endswith("$^{-}$")


@pytest.mark.parametrize("algorithms", [("a1", "a2", "a3"), ("a1", "a2")])
def test_statistics_json_records_holm_adjusted_pairwise_tests(tmp_path: Path, algorithms: tuple[str, ...]):
    pytest.importorskip("pandas")
    pytest.importorskip("scipy")
    from vamos.foundation.statistics import holm

    values = {
        (f"p{problem}", algorithm): [0.1 * (index + 1) + 0.013 * problem * (index % 2) + 0.001 * seed for seed in range(2)]
        for problem in range(8)
        for index, algorithm in enumerate(algorithms)
    }
    report = _metric_report(tmp_path, "igd_plus", values)
    report.compute_statistics()

    pairwise = json.loads((tmp_path / "statistics.json").read_text(encoding="utf-8"))["igd_plus"]["pairwise"]

    pairs = [(a, b) for i, a in enumerate(algorithms) for b in algorithms[i + 1 :]]
    assert [(entry["algorithm_a"], entry["algorithm_b"]) for entry in pairwise] == pairs
    raw = [entry["p_value"] for entry in pairwise]
    assert [entry["p_value_holm"] for entry in pairwise] == pytest.approx(holm(raw))
    assert all(entry["p_value_holm"] >= entry["p_value"] for entry in pairwise)
    assert [entry["significant"] for entry in pairwise] == [entry["p_value_holm"] <= 0.05 for entry in pairwise]


def test_two_algorithms_tied_on_every_problem_do_not_abort_the_report(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    pytest.importorskip("pandas")
    scipy_stats = pytest.importorskip("scipy.stats")

    def scipy_112_wilcoxon(d, *args, zero_method="wilcox", **kwargs):
        # SciPy 1.12 and earlier raise on an all-zero sample with zero_method "pratt".
        if zero_method == "pratt" and np.all(np.asarray(d, dtype=float) == 0):
            raise ValueError("zero_method 'wilcox' and 'pratt' do not work if x - y is zero for all elements.")
        return real_wilcoxon(d, *args, zero_method=zero_method, **kwargs)

    real_wilcoxon = scipy_stats.wilcoxon
    monkeypatch.setattr(scipy_stats, "wilcoxon", scipy_112_wilcoxon)
    # Both algorithms find no feasible solution anywhere, so every per-problem mean is +inf.
    values = {(f"p{problem}", algorithm): [math.inf] * 5 for problem in range(3) for algorithm in ("a1", "a2")}
    report = _metric_report(tmp_path, "igd_plus", values)

    report.compute_statistics()
    table = report.generate_latex_tables()["igd_plus"].read_text(encoding="utf-8")

    (pairwise,) = json.loads((tmp_path / "statistics.json").read_text(encoding="utf-8"))["igd_plus"]["pairwise"]
    assert (pairwise["p_value"], pairwise["p_value_holm"], pairwise["significant"]) == (1.0, 1.0, False)
    assert "$^" not in table


def test_latex_cell_with_an_infeasible_run_shows_inf_without_nan(tmp_path: Path):
    pytest.importorskip("pandas")
    pytest.importorskip("scipy")
    # One run without feasible solutions has IGD+ +inf, so the mean is +inf and the std undefined.
    values = {("p1", "a1"): [0.10, 0.11, math.inf, 0.13, 0.14], ("p1", "a2"): [0.20, 0.21, 0.22, 0.23, 0.24]}
    report = _metric_report(tmp_path, "igd_plus", values)

    with_inf, _ = _latex_cells(report.generate_latex_tables()["igd_plus"])["p1"]

    assert "inf" in with_inf
    assert "nan" not in with_inf


def test_latex_tables_escape_the_names_and_nothing_else(tmp_path: Path):
    pytest.importorskip("pandas")
    pytest.importorskip("scipy")
    # Three runs per algorithm cannot reach alpha, so the caption also names the problems.
    values = {
        (problem, algorithm): [level + 0.01 * seed for seed in range(3)]
        for problem in ("cec2009_uf1", "R&D 50%")
        for level, algorithm in ((0.1, "nsgaii_de"), (0.5, "moead"))
    }
    report = _metric_report(tmp_path, "igd_plus", values)
    report.config.table_caption_prefix = r"\emph{Study 1}: "

    path = report.generate_latex_tables()["igd_plus"]
    table = path.read_text(encoding="utf-8")

    assert r"\caption{\emph{Study 1}: igd\_plus results for ZDT\_small. igd\_plus: too few runs" in table
    assert r"on R\&D 50\%, cec2009\_uf1; the smallest" in table
    assert r"Problem & moead & nsgaii\_de \\" in table
    assert r"cec2009\_uf1 & 0.510 +/- 0.010 & \textbf{0.110 +/- 0.010} \\" in table
    assert r"R\&D 50\% & 0.510 +/- 0.010 & \textbf{0.110 +/- 0.010} \\" in table
    # A label is not typeset: there the names stay as they are.
    label = r"\label{ZDT_small_igd_plus}"
    assert label in table
    assert not re.search(r"(?<!\\)[_%#]", table.replace(label, ""))


def test_run_benchmark_suite_returns_traceable_canonical_studies(tmp_path: Path):
    suite = BenchmarkSuite(
        name="tiny",
        experiments=[BenchmarkExperiment("zdt1", {"n_var": 3, "n_obj": 2}, evaluation_budget=8, seeds=[3])],
        default_algorithms=["nsgaii"],
        default_metrics=[],
    )

    result = run_benchmark_suite(
        suite,
        algorithms=None,
        metrics=None,
        base_output_dir=tmp_path / "benchmark",
        global_config_overrides={"population_size": 4, "engine": "numpy"},
    )

    assert len(result.studies) == 1
    execution = result.studies[0]
    assert result.study_roots == (execution.study.root,)
    assert execution.study.status == "completed"
    assert execution.report.study_id == execution.summary.study_id == result.study_ids[0]
    rows = result.summary_rows()
    assert len(rows) == 1
    assert rows[0]["task_id"] == execution.summary.rows[0].task_id
    assert rows[0]["selected_run_id"] is not None
    assert rows[0]["run_manifest_sha256"] is not None
    assert isinstance(rows[0]["hv"], float)
    assert rows[0]["hv_reference"]
    assert result.summary_path is not None and result.summary_path.exists()

    before = {path.relative_to(result.base_output_dir): path.read_bytes() for path in result.base_output_dir.rglob("*") if path.is_file()}
    loaded = load_benchmark_result(
        suite,
        algorithms=result.algorithms,
        metrics=result.metrics,
        base_output_dir=result.base_output_dir,
    )
    after = {path.relative_to(result.base_output_dir): path.read_bytes() for path in result.base_output_dir.rglob("*") if path.is_file()}
    assert loaded.study_ids == result.study_ids
    assert before == after


def test_tied_samples_are_tested_like_lab_instead_of_hitting_the_exact_floor(tmp_path: Path):
    pytest.importorskip("pandas")
    stats = pytest.importorskip("scipy.stats")
    # With ties SciPy runs the asymptotic rank-sum test, whose p-value (about 0.047 here) can fall
    # below the exact test's floor of 0.1 for three runs each; lab/ calls the same test.
    values = {("p1", "a1"): [0.0, 0.0, 0.0], ("p1", "a2"): [0.5, 0.5, 0.5]}
    expected_p = stats.mannwhitneyu(values[("p1", "a2")], values[("p1", "a1")], alternative="two-sided").pvalue
    assert expected_p < 0.05
    report = _metric_report(tmp_path, "hv", values)

    path = report.generate_latex_tables()["hv"]
    worse, best = _latex_cells(path)["p1"]

    assert best.startswith("\\textbf{")
    assert worse.endswith("$^{-}$")
    assert "smallest attainable p-value" not in path.read_text(encoding="utf-8")


def _bench(argv: list[str]) -> int:
    from vamos.experiment.benchmark.cli import main as bench_main

    try:
        return bench_main(argv)
    except SystemExit as exc:
        return int(exc.code or 0)


def _metrics_rows(output: Path) -> list[dict[str, str]]:
    with (output / "summary" / "metrics.csv").open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _two_experiment_suite() -> BenchmarkSuite:
    return BenchmarkSuite(
        name="tiny_pair",
        experiments=[
            BenchmarkExperiment("zdt1", {"n_var": 3, "n_obj": 2}, evaluation_budget=8, seeds=[3]),
            BenchmarkExperiment("zdt2", {"n_var": 3, "n_obj": 2}, evaluation_budget=8, seeds=[3]),
        ],
        default_algorithms=["nsgaii"],
        default_metrics=["hv"],
    )


def test_bench_only_report_rewrites_metrics_csv(tmp_path: Path):
    pytest.importorskip("pandas")
    output = tmp_path / "report"
    base = ["ZDT_small", "--algorithms", "nsgaii", "--output", str(output), "--smoke"]
    assert _bench([*base, "--metrics", "igd_plus"]) == 0
    metrics_csv = output / "summary" / "metrics.csv"
    assert "indicator_igd_plus" in metrics_csv.read_text(encoding="utf-8").splitlines()[0]

    assert _bench([*base, "--only-report", "--metrics", "igd"]) == 0

    header = metrics_csv.read_text(encoding="utf-8").splitlines()[0].split(",")
    assert "indicator_igd" in header
    assert "indicator_igd_plus" not in header


def test_bench_only_report_without_studies_fails_clearly(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    code = _bench(["ZDT_small", "--output", str(tmp_path / "empty"), "--only-report"])

    assert code == 2
    assert "No benchmark studies of suite 'ZDT_small'" in capsys.readouterr().err


def test_bench_config_rejects_unknown_keys(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    config = tmp_path / "overrides.json"
    config.write_text(json.dumps({"population_size": 10, "foo": 1}), encoding="utf-8")
    output = tmp_path / "report"

    code = _bench(["ZDT_small", "--algorithms", "nsgaii", "--output", str(output), "--smoke", "--config", str(config)])

    assert code == 2
    assert "foo" in capsys.readouterr().err
    assert not output.exists()


@pytest.mark.parametrize(
    ("name", "text", "key"),
    [
        ("overrides.json", '{"max_evaluations": 12, "max_evaluations": 24}', "max_evaluations"),
        ("overrides.yaml", "max_evaluations: 12\nmax_evaluations: 24\n", "max_evaluations"),
        ("overrides.yaml", "<<: {max_evaluations: 12}\n<<: {population_size: 4}\n", "<<"),
    ],
)
def test_bench_config_rejects_a_repeated_key(tmp_path: Path, capsys: pytest.CaptureFixture[str], name: str, text: str, key: str):
    config = tmp_path / name
    config.write_text(text, encoding="utf-8")
    output = tmp_path / "report"

    code = _bench(["ZDT_small", "--algorithms", "nsgaii", "--output", str(output), "--smoke", "--config", str(config)])

    assert code == 2
    assert f"--config: Duplicate key '{key}'" in capsys.readouterr().err
    assert not output.exists()


def test_bench_config_reports_a_file_that_is_not_yaml(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    config = tmp_path / "overrides.yaml"
    config.write_text("seeds: [1\n", encoding="utf-8")

    code = _bench(["ZDT_small", "--output", str(tmp_path / "report"), "--smoke", "--config", str(config)])

    assert code == 2
    assert "is not valid YAML" in capsys.readouterr().err


def test_bench_config_applies_budget_and_seeds(tmp_path: Path):
    from vamos.study_artifacts import load_study

    config = tmp_path / "overrides.json"
    config.write_text(json.dumps({"population_size": 4, "max_evaluations": 12, "seeds": [7]}), encoding="utf-8")
    output = tmp_path / "report"

    code = _bench(["ZDT_small", "--algorithms", "nsgaii", "--output", str(output), "--smoke", "--config", str(config), "--metrics", "hv"])

    assert code == 0
    spec = load_study(output / "study-0000").spec
    assert spec.max_evaluations == 12
    assert tuple(spec.seeds) == (7,)
    assert spec.pop_size == 4


@pytest.fixture
def _no_figures(monkeypatch: pytest.MonkeyPatch) -> None:
    """The plots and the statistics folder take most of the time of a tiny benchmark, and other tests cover them."""
    for step in ("generate_plots", "generate_lab_outputs"):
        monkeypatch.setattr(BenchmarkReport, step, lambda self: [])


@pytest.mark.usefixtures("_no_figures")
@pytest.mark.parametrize("suite", list_benchmark_suites())
def test_bench_smoke_runs_every_suite_with_its_default_algorithms(suite: str, tmp_path: Path):
    # VAMOS 1.6.0 gave NSGA-II's offspring_size to every algorithm but MOEA/D and SMPSO, and stopped before any run.
    pytest.importorskip("pandas")
    assert _bench([suite, "--smoke", "--metrics", "hv", "--output", str(tmp_path / "out")]) == 0

    rows = _metrics_rows(tmp_path / "out")
    assert sorted(row["algorithm"] for row in rows) == sorted(get_benchmark_suite(suite).default_algorithms)
    assert {row["state"] for row in rows} == {"succeeded"}


def test_bench_smoke_plans_every_algorithm(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    # The runs of the whole list take 12 s; the plan already checks the configuration of each algorithm.
    class _PlannedError(Exception):
        pass

    def stop(planned: object) -> None:
        raise _PlannedError(planned)

    pytest.importorskip("pandas")
    monkeypatch.setattr(runner, "_run_planned_study", stop)
    algorithms = sorted(name for name in ENABLED_ALGORITHMS if runs_on(name, n_obj=2, encoding="real"))
    with pytest.raises(_PlannedError) as planned:
        _bench(["ZDT_small", "--smoke", "--metrics", "hv", "--algorithms", *algorithms, "--output", str(tmp_path / "out")])

    assert len(planned.value.args[0].task_ids) == len(algorithms) == 17


@pytest.mark.usefixtures("_no_figures")
def test_bench_offspring_population_size_is_for_nsgaii(tmp_path: Path, caplog: pytest.LogCaptureFixture):
    from vamos.study_artifacts import load_study

    pytest.importorskip("pandas")
    config = tmp_path / "overrides.json"
    config.write_text(json.dumps({"population_size": 8, "offspring_population_size": 4}), encoding="utf-8")
    base = ["ZDT_small", "--smoke", "--metrics", "hv", "--config", str(config)]
    with caplog.at_level("WARNING"):
        assert _bench([*base, "--algorithms", "nsgaii", "--output", str(tmp_path / "alone")]) == 0
    assert "offspring_population_size" not in caplog.text
    with caplog.at_level("WARNING"):
        assert _bench([*base, "--algorithms", "nsgaii", "spea2", "moead", "--output", str(tmp_path / "out")]) == 0

    assert "offspring_population_size applies to NSGA-II only; spea2, moead run without it." in caplog.text
    assert load_study(tmp_path / "out" / "study-0000").spec.algorithm_configs == {"nsgaii": {"offspring_size": 4}}


def test_bench_unknown_suite_exits_with_usage_error(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    code = _bench(["ZDT_smal", "--output", str(tmp_path / "x")])

    assert code == 2
    err = capsys.readouterr().err
    assert "Unknown benchmark suite 'ZDT_smal'" in err
    assert "Did you mean 'ZDT_small'?" in err


def test_bench_rejects_occupied_output_before_running(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]):
    import vamos.experiment.benchmark.cli as bench_cli

    monkeypatch.setattr(bench_cli, "get_benchmark_suite", lambda name: _two_experiment_suite())
    output = tmp_path / "report"
    occupied = output / "study-0001"
    occupied.mkdir(parents=True)
    (occupied / "notes.txt").write_text("keep", encoding="utf-8")

    code = _bench(["tiny_pair", "--output", str(output), "--config", str(_population_config(tmp_path))])

    assert code == 5
    assert "study-0001" in capsys.readouterr().err
    assert not (output / "study-0000").exists()
    assert sorted(path.name for path in output.iterdir()) == ["study-0001"]


def _population_config(tmp_path: Path) -> Path:
    config = tmp_path / "population.json"
    config.write_text(json.dumps({"population_size": 4, "engine": "numpy"}), encoding="utf-8")
    return config


def test_bench_report_keeps_matplotlib_backend(tmp_path: Path):
    pd = pytest.importorskip("pandas")
    matplotlib = pytest.importorskip("matplotlib")
    pytest.importorskip("scipy")
    rows = [
        {"problem": problem, "algorithm": algorithm, "engine": "numpy", "seed": seed, "n_obj": 2, "hv": 0.5 + 0.1 * index + 0.01 * seed}
        for problem in ("p1", "p2", "p3")
        for index, algorithm in enumerate(("a1", "a2", "a3"))
        for seed in range(3)
    ]

    class _SummaryResult:
        suite = BenchmarkSuite(name="fake", experiments=[], default_algorithms=[], default_metrics=["hv"])

        def summary_rows(self):
            return tuple(pd.DataFrame(rows).to_dict(orient="records"))

    original = matplotlib.get_backend()
    matplotlib.use("svg", force=True)
    try:
        report = BenchmarkReport(
            result=_SummaryResult(), config=BenchmarkReportConfig(metrics=["hv"], alpha=0.5), output_dir=tmp_path / "summary"
        )
        plots = report.generate_plots()
        lab = report.generate_lab_outputs()
        backend = matplotlib.get_backend()
    finally:
        matplotlib.use(original, force=True)

    assert backend == "svg"
    assert plots["hv"]
    assert any(Path(lab["boxplots"]).iterdir())


def test_wfg_suite_description_does_not_claim_pymoo():
    assert "pymoo" not in get_benchmark_suite("WFG_heavy").description


# The samples of the larger and of the smaller algorithm of a significant rank-sum test, whose medians do not tell which is which.
MISLEADING_MEDIANS = {
    # Six of ten runs, or all, share the value of a run without feasible solutions.
    "igd_plus-tied": ("igd_plus", [math.inf] * 10, [math.inf] * 6 + [0.1, 0.2, 0.3, 0.4]),
    "hv-tied": ("hv", [0.0] * 6 + [0.1, 0.2, 0.3, 0.4], [0.0] * 10),
    # The larger sample has the smaller median, 0.1 against 0.2.
    "igd_plus-opposite": ("igd_plus", [0.1] * 11 + [0.9] * 9, [0.0] * 9 + [0.2] * 11),
    "hv-opposite": ("hv", [0.1] * 11 + [0.9] * 9, [0.0] * 9 + [0.2] * 11),
}


@pytest.mark.parametrize("case", MISLEADING_MEDIANS)
def test_lab_tables_take_the_direction_from_the_rank_sum_test(case: str, tmp_path: Path):
    pd = pytest.importorskip("pandas")
    pytest.importorskip("scipy")
    metric, larger, smaller = MISLEADING_MEDIANS[case]
    assert np.median(larger) == np.median(smaller) if case.endswith("tied") else np.median(larger) < np.median(smaller)
    better, worse = (larger, smaller) if metric == "hv" else (smaller, larger)
    overlapping = [value + 0.05 for value in np.linspace(0.0, 1.0, 10)]

    def cell(row: list[float], column: list[float]) -> str:
        report = _metric_report(tmp_path, metric, {("p1", "a1"): row, ("p1", "a2"): column})
        report.config.emit_lab_outputs = True
        (path,) = report.generate_lab_outputs()["wilcoxon"].glob("Wilcoxon-*.csv")
        return str(pd.read_csv(path, sep="\t", index_col=0).loc["a1", "a2"])

    assert (cell(better, worse), cell(worse, better)) == ("+", "o")
    assert cell(list(np.linspace(0.0, 1.0, 10)), overlapping) == "-"


def test_lab_tables_mark_a_problem_without_results(tmp_path: Path):
    pd = pytest.importorskip("pandas")
    pytest.importorskip("scipy")
    low, high = [0.1 + 0.01 * seed for seed in range(5)], [0.9 + 0.01 * seed for seed in range(5)]
    # a1 is better on p1 and worse on p3; a2 has no result on p2, and a3 none that could be measured on p4.
    values = {
        **{("p1", "a1"): low, ("p1", "a2"): high, ("p1", "a3"): high},
        **{("p2", "a1"): low, ("p2", "a3"): low},
        **{("p3", "a1"): high, ("p3", "a2"): low, ("p3", "a3"): low},
        **{("p4", "a1"): low, ("p4", "a2"): low, ("p4", "a3"): [math.nan] * 5},
    }
    report = _metric_report(tmp_path, "igd_plus", values)
    report.config.emit_lab_outputs = True

    paths = report.generate_lab_outputs()

    table = pd.read_csv(paths["wilcoxon"] / "Wilcoxon-IGD+.csv", sep="\t", index_col=0)
    assert table.loc["a1"].tolist() == ["+?o-", "+-o?"]
    assert table.loc["a2", "a3"] == "-?-?"
    assert pd.read_csv(paths["summary"])["Problem"].unique().tolist() == ["p1", "p2", "p3", "p4"]
