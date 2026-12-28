from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

from vamos import StudyResult, optimize
from vamos.engine.algorithm.agemoea import AGEMOEA
from vamos.engine.algorithm.config import (
    AGEMOEAConfig,
    IBEAConfig,
    MOEADConfig,
    NSGAIIConfig,
    NSGAIIIConfig,
    RVEAConfig,
    SMPSOConfig,
    SMSEMOAConfig,
    SPEA2Config,
)
from vamos.engine.algorithm.ibea import IBEA
from vamos.engine.algorithm.moead import MOEAD
from vamos.engine.algorithm.nsgaii import NSGAII
from vamos.engine.algorithm.nsgaiii import NSGAIII
from vamos.engine.algorithm.rvea import RVEA
from vamos.engine.algorithm.smpso import SMPSO
from vamos.engine.algorithm.smsemoa import SMSEMOA
from vamos.engine.algorithm.spea2 import SPEA2
from vamos.foundation.exceptions import ConfigurationError
from vamos.foundation.kernel.numpy_backend import NumPyKernel
from vamos.foundation.problem.dtlz import DTLZ2Problem
from vamos.foundation.problem.zdt1 import ZDT1Problem

POP_SIZE = 6


def _nsgaii() -> tuple[Any, int]:
    cfg = (
        NSGAIIConfig.builder()
        .pop_size(POP_SIZE)
        .offspring_size(POP_SIZE)
        .crossover("sbx", prob=0.9, eta=20.0)
        .mutation("polynomial", prob="1/n", eta=20.0)
        .selection("tournament")
        .build()
    )
    return NSGAII(cfg.to_dict(), kernel=NumPyKernel()), POP_SIZE


def _moead() -> tuple[Any, int]:
    cfg = (
        MOEADConfig.builder()
        .pop_size(POP_SIZE)
        .neighbor_size(3)
        .delta(0.9)
        .replace_limit(2)
        .crossover("sbx", prob=1.0, eta=20.0)
        .mutation("polynomial", prob="1/n", eta=20.0)
        .aggregation("tchebycheff")
        .weight_vectors(divisions=5)
        .build()
    )
    return MOEAD(cfg.to_dict(), kernel=NumPyKernel()), POP_SIZE


def _smsemoa() -> tuple[Any, int]:
    cfg = (
        SMSEMOAConfig.builder()
        .pop_size(POP_SIZE)
        .crossover("sbx", prob=0.9, eta=20.0)
        .mutation("polynomial", prob="1/n", eta=20.0)
        .selection("random")
        .reference_point(offset=1.0, adaptive=True)
        .build()
    )
    return SMSEMOA(cfg.to_dict(), kernel=NumPyKernel()), POP_SIZE


def _spea2() -> tuple[Any, int]:
    cfg = (
        SPEA2Config.builder()
        .pop_size(POP_SIZE)
        .archive_size(POP_SIZE)
        .crossover("sbx", prob=0.9, eta=20.0)
        .mutation("polynomial", prob="1/n", eta=20.0)
        .build()
    )
    return SPEA2(cfg.to_dict(), kernel=NumPyKernel()), POP_SIZE


def _ibea() -> tuple[Any, int]:
    cfg = (
        IBEAConfig.builder()
        .pop_size(POP_SIZE)
        .crossover("sbx", prob=0.9, eta=20.0)
        .mutation("polynomial", prob="1/n", eta=20.0)
        .selection("tournament")
        .indicator("eps")
        .kappa(0.05)
        .build()
    )
    return IBEA(cfg.to_dict(), kernel=NumPyKernel()), POP_SIZE


def _smpso() -> tuple[Any, int]:
    cfg = SMPSOConfig.default(pop_size=POP_SIZE, n_var=6)
    return SMPSO(cfg.to_dict(), kernel=NumPyKernel()), POP_SIZE


def _nsgaiii() -> tuple[Any, int]:
    cfg = (
        NSGAIIIConfig.builder()
        .pop_size(POP_SIZE)
        .crossover("sbx", prob=1.0, eta=20.0)
        .mutation("polynomial", prob="1/n", eta=20.0)
        .selection("tournament")
        .reference_directions(divisions=5)
        .build()
    )
    return NSGAIII(cfg.to_dict(), kernel=NumPyKernel()), POP_SIZE


def _agemoea() -> tuple[Any, int]:
    cfg = AGEMOEAConfig.builder().pop_size(POP_SIZE).crossover("sbx", prob=0.9, eta=20.0).mutation("polynomial", prob=0.1, eta=20.0).build()
    return AGEMOEA(cfg.to_dict(), kernel=NumPyKernel()), POP_SIZE


def _rvea() -> tuple[Any, int]:
    cfg = (
        RVEAConfig.builder()
        .pop_size(POP_SIZE)
        .n_partitions(5)
        .alpha(2.0)
        .adapt_freq(0.1)
        .crossover("sbx", prob=1.0, eta=20.0)
        .mutation("polynomial", prob=0.1, eta=20.0)
        .build()
    )
    return RVEA(cfg.to_dict(), kernel=NumPyKernel()), POP_SIZE


ALGORITHM_FACTORIES: list[tuple[str, Callable[[], tuple[Any, int]]]] = [
    ("nsgaii", _nsgaii),
    ("moead", _moead),
    ("smsemoa", _smsemoa),
    ("spea2", _spea2),
    ("ibea", _ibea),
    ("smpso", _smpso),
    ("nsgaiii", _nsgaiii),
    ("agemoea", _agemoea),
    ("rvea", _rvea),
]


@pytest.mark.parametrize("budget_offset", [0, 1, POP_SIZE - 1])
@pytest.mark.parametrize(
    ("algorithm_name", "factory"),
    ALGORITHM_FACTORIES,
    ids=[name for name, _ in ALGORITHM_FACTORIES],
)
def test_algorithms_enforce_exact_max_evaluations(
    algorithm_name: str,
    factory: Callable[[], tuple[Any, int]],
    budget_offset: int,
) -> None:
    algorithm, pop_size = factory()
    problem = ZDT1Problem(n_var=6)
    budget = pop_size + budget_offset

    result = algorithm.run(problem, termination=("max_evaluations", budget), seed=11)

    assert result["evaluations"] == budget, algorithm_name
    assert "n_eval" not in result


@pytest.mark.parametrize(
    ("algorithm_name", "factory"),
    ALGORITHM_FACTORIES,
    ids=[name for name, _ in ALGORITHM_FACTORIES],
)
def test_algorithms_reject_budget_smaller_than_population(
    algorithm_name: str,
    factory: Callable[[], tuple[Any, int]],
) -> None:
    algorithm, pop_size = factory()
    problem = ZDT1Problem(n_var=6)

    with pytest.raises(ValueError, match="max_evaluations.*pop_size"):
        algorithm.run(problem, termination=("max_evaluations", pop_size - 1), seed=11)


def test_ask_caps_to_remaining_budget_and_rejects_exhausted_budget() -> None:
    algorithm, pop_size = _agemoea()
    problem = ZDT1Problem(n_var=6)
    algorithm.initialize(problem, ("max_evaluations", pop_size + 1), seed=0)

    X = algorithm.ask()
    assert X.shape[0] == 1
    out: dict[str, np.ndarray] = {"F": np.empty((X.shape[0], problem.n_obj), dtype=float)}
    problem.evaluate(X, out)
    algorithm.tell(out["F"])

    with pytest.raises(RuntimeError, match="no remaining evaluation budget"):
        algorithm.ask()


def test_optimize_rejects_budget_smaller_than_population() -> None:
    with pytest.raises(ConfigurationError, match="max_evaluations must be >= pop_size"):
        optimize(ZDT1Problem(n_var=4), algorithm="nsgaii", max_evaluations=3, pop_size=4)


def test_optimize_smpso_default_configuration_runs() -> None:
    result = optimize(
        ZDT1Problem(n_var=6),
        algorithm="smpso",
        max_evaluations=12,
        pop_size=6,
        seed=1,
        engine="numpy",
    )

    assert result.data["evaluations"] == 12
    assert "n_eval" not in result.data


def test_nsgaiii_and_rvea_defaults_choose_compatible_reference_counts() -> None:
    nsgaiii = optimize(
        DTLZ2Problem(n_var=7, n_obj=3),
        algorithm="nsgaiii",
        max_evaluations=92,
        seed=1,
        engine="numpy",
    )
    rvea = optimize(
        DTLZ2Problem(n_var=7, n_obj=3),
        algorithm="rvea",
        max_evaluations=92,
        seed=1,
        engine="numpy",
    )

    assert nsgaiii.data["evaluations"] == 92
    assert nsgaiii.meta["run_artifact_resolved_spec"]["population"]["initial_size"] == 91
    assert rvea.data["evaluations"] == 92
    assert rvea.meta["run_artifact_resolved_spec"]["population"]["initial_size"] == 91


def test_nsgaiii_accepts_n_at_least_h_and_rvea_rejects_incompatible_pop_size() -> None:
    problem = DTLZ2Problem(n_var=7, n_obj=3)

    # NSGA-III keeps its 91 directions (12 divisions) and admits N >= H, as Deb and Jain, jMetal and pymoo do.
    larger = optimize(problem, algorithm="nsgaiii", max_evaluations=100, pop_size=100, seed=1, engine="numpy")
    assert larger.data["evaluations"] == 100
    assert larger.data["reference_directions"].shape == (91, 3)
    assert larger.meta["run_artifact_resolved_spec"]["population"]["initial_size"] == 100

    # Below 91, the default divisions follow the population: the largest lattice that fits (78 directions).
    smaller = optimize(problem, algorithm="nsgaiii", max_evaluations=100, pop_size=90, seed=1, engine="numpy")
    assert smaller.data["reference_directions"].shape == (78, 3)
    assert smaller.meta["run_artifact_resolved_spec"]["population"]["initial_size"] == 90

    # VAMOS 1.6.0: RVEA runs the Riesz s-energy set for a population without a lattice, such as 100,
    # and rejects one above 5000 without a lattice.
    rvea = optimize(problem, algorithm="rvea", max_evaluations=100, pop_size=100, seed=1, engine="numpy")
    assert rvea.meta["run_artifact_resolved_spec"]["population"]["initial_size"] == 100
    with pytest.raises(ValueError, match="nor the Riesz s-energy set, which places at most 5000 vectors, has 5001"):
        optimize(
            problem,
            algorithm="rvea",
            max_evaluations=10002,
            pop_size=5001,
            seed=1,
            engine="numpy",
        )


def test_study_result_evaluations_metric_for_ref_direction_algorithms() -> None:
    result = optimize(
        DTLZ2Problem(n_var=7, n_obj=3),
        algorithm="nsgaiii",
        max_evaluations=92,
        seed=[1, 2],
        engine="numpy",
    )

    assert isinstance(result, StudyResult)
    assert np.all(result.metric_values("evaluations") == 92)
    assert result.mean("evaluations") == pytest.approx(92.0)
    assert result.std("evaluations") == pytest.approx(0.0)
    assert result.best_run("evaluations").meta["seed"] == 1


@pytest.mark.parametrize(
    ("algorithm_name", "factory"),
    ALGORITHM_FACTORIES,
    ids=[name for name, _ in ALGORITHM_FACTORIES],
)
def test_every_algorithm_accepts_the_same_termination_criteria(
    algorithm_name: str,
    factory: Callable[[], tuple[Any, int]],
) -> None:
    problem = ZDT1Problem(n_var=6)

    # VAMOS 1.1.0: n_gen only in AGE-MOEA and RVEA, hv only in the other seven.
    algorithm, pop_size = factory()
    by_generations = algorithm.run(problem, termination=("n_gen", 3), seed=11)
    assert by_generations["evaluations"] == 3 * pop_size, algorithm_name

    algorithm, pop_size = factory()
    unreachable = {"target_value": 1e9, "reference_point": [11.0, 11.0], "max_evaluations": 5 * pop_size}
    capped = algorithm.run(problem, termination=("hv", unreachable), seed=11)
    assert capped["evaluations"] == 5 * pop_size, algorithm_name
    assert capped["hv_reached"] is False, algorithm_name

    algorithm, pop_size = factory()
    reachable = {"target_value": 0.0, "reference_point": [11.0, 11.0], "max_evaluations": 50 * pop_size}
    early = algorithm.run(problem, termination=("hv", reachable), seed=11)
    assert early["hv_reached"] is True, algorithm_name
    assert early["evaluations"] < 50 * pop_size, algorithm_name


@pytest.mark.parametrize("termination", [("max_evaluations", 150.9), ("max_evaluations", True), ("n_gen", 2.5), ("n_gen", 0)])
@pytest.mark.parametrize(
    ("algorithm_name", "factory"),
    ALGORITHM_FACTORIES,
    ids=[name for name, _ in ALGORITHM_FACTORIES],
)
def test_non_integer_budget_is_rejected(
    algorithm_name: str,
    factory: Callable[[], tuple[Any, int]],
    termination: tuple[str, Any],
) -> None:
    algorithm, _pop_size = factory()

    # VAMOS 1.1.0 truncated 150.9 to 150 evaluations without a warning.
    with pytest.raises(ValueError, match=termination[0]):
        algorithm.run(ZDT1Problem(n_var=6), termination=termination, seed=11)


@pytest.mark.parametrize(
    "termination",
    [
        ("max_evaluations", 24.5),
        ("max_evaluations", True),
        ("max_evaluations", float("inf")),
        ("max_evaluations", 0.0),
        ("n_gen", 2.5),
        ("n_gen", True),
        ("n_gen", float("nan")),
        ("n_gen", 0.0),
        ("hv", {"target_value": 0.5, "reference_point": [11.0, 11.0], "max_evaluations": 24.5}),
        ("max_time", {"seconds": 60, "max_evaluations": 24.5}),
    ],
)
def test_optimize_rejects_a_budget_that_is_not_a_whole_number(termination: tuple[str, Any]) -> None:
    from vamos import optimize

    with pytest.raises(ValueError, match=r"max_evaluations|n_gen"):
        optimize("zdt1", algorithm="nsgaii", termination=termination, pop_size=8, n_var=6, seed=1)


def test_optimize_takes_the_whole_float_of_a_budget_as_its_integer() -> None:
    from vamos import optimize

    # The guide promises 1e4 for every criterion; the caller's mapping must not change.
    cap = {"seconds": 600, "max_evaluations": 24.0}
    limited = optimize("zdt1", algorithm="nsgaii", termination=("max_time", cap), pop_size=8, n_var=6, seed=1)
    explicit = optimize("zdt1", algorithm="nsgaii", termination=("max_evaluations", 24.0), max_evaluations=24, pop_size=8, n_var=6, seed=1)

    assert limited.data["evaluations"] == explicit.data["evaluations"] == 24
    assert cap == {"seconds": 600, "max_evaluations": 24.0} and isinstance(cap["max_evaluations"], float)


@pytest.mark.parametrize(("algorithm_name", "factory"), ALGORITHM_FACTORIES, ids=[name for name, _ in ALGORITHM_FACTORIES])
def test_the_hypervolume_stop_has_one_name_and_takes_no_allow_ref_expand(
    algorithm_name: str, factory: Callable[[], tuple[Any, int]]
) -> None:
    """VAMOS 2.0 removed the alias ``hv_converged`` of ``hv_reached`` and the ignored key ``allow_ref_expand``."""
    algorithm, pop_size = factory()
    reachable = {"target_value": 0.0, "reference_point": [11.0, 11.0], "max_evaluations": 50 * pop_size}

    result = algorithm.run(ZDT1Problem(n_var=6), termination=("hv", reachable), seed=11)

    assert result["hv_reached"] is True and "hv_converged" not in result, algorithm_name
    with pytest.raises(ValueError, match="takes no allow_ref_expand: VAMOS 2.0 removed it"):
        factory()[0].run(ZDT1Problem(n_var=6), termination=("hv", {**reachable, "allow_ref_expand": True}), seed=11)


class _Archive:
    def __init__(self, F: np.ndarray) -> None:
        self.F = F

    def contents(self) -> tuple[np.ndarray, np.ndarray]:
        return np.zeros((self.F.shape[0], 1)), self.F

    def constraint_values(self) -> None:
        return None


def _hv_state(**fields: Any) -> Any:
    from types import SimpleNamespace

    from vamos.engine.algorithm.components.termination import HVTracker

    tracker = HVTracker({"target_value": 2.0, "reference_point": [2.0, 2.0], "max_evaluations": 10}, None)
    # An infeasible row at (0, 0) and a feasible one at (1, 1): HV 4 with both, 1 with the feasible row.
    base = {
        "hv_tracker": tracker,
        "F": np.array([[0.0, 0.0], [1.0, 1.0]]),
        "G": np.array([[1.0], [-1.0]]),
        "constraint_mode": "feasibility",
        "result_mode": "non_dominated",
        "archive_manager": None,
        "archive_F": None,
    }
    base.update(fields)
    return SimpleNamespace(**base, hv_points=lambda: base["F"] if base["archive_F"] is None else base["archive_F"])


def test_hv_target_is_measured_on_the_rows_the_result_reports() -> None:
    from vamos.engine.algorithm.components.termination import hv_target_reached

    # The non-dominated result keeps the feasible row only: HV 1 < 2, so the target is not reached.
    assert hv_target_reached(_hv_state()) is False
    # A population result reports the infeasible row too, but only feasible rows have a hypervolume.
    assert hv_target_reached(_hv_state(result_mode="population")) is False
    # Without constraints, every row counts: HV 4 >= 2.
    assert hv_target_reached(_hv_state(result_mode="population", G=None)) is True
    # With result_mode="population" an external archive is not the result, so its HV does not count.
    archive_only = _Archive(np.array([[0.0, 0.0]]))
    population_result = _hv_state(result_mode="population", F=np.array([[1.5, 1.5]]), G=None, archive_manager=archive_only)
    assert hv_target_reached(population_result) is False
