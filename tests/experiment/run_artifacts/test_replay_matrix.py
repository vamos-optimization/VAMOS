from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

import vamos
from vamos.engine.algorithm.config import (
    AGEMOEAConfig,
    CCMOConfig,
    CMAESConfig,
    CMOEAMSConfig,
    CROConfig,
    CROSLConfig,
    CTAEAConfig,
    DEConfig,
    GAConfig,
    GDE3Config,
    IBEAConfig,
    ILSConfig,
    LSHADEConfig,
    MOEADConfig,
    NSGAIIConfig,
    NSGAIIIConfig,
    PAESConfig,
    PESA2Config,
    PPSConfig,
    PSOConfig,
    RVEAConfig,
    SAConfig,
    SHADEConfig,
    SMPSOConfig,
    SMSEMOAConfig,
    SPEA2Config,
    TabuConfig,
    ToPConfig,
    VNSConfig,
)
from vamos.engine.algorithm.config.crosl import PAPER_SUBSTRATES


def _nsgaiii() -> NSGAIIIConfig:
    return (
        NSGAIIIConfig.builder()
        .pop_size(6)
        .crossover("sbx", prob=1.0, eta=20.0)
        .mutation("pm", prob=1.0 / 6.0, eta=20.0)
        .selection("tournament", size=2)
        .reference_directions(divisions=2)
        .result_mode("population")
        .build()
    )


def _rvea() -> RVEAConfig:
    return (
        RVEAConfig.builder()
        .pop_size(6)
        .n_partitions(2)
        .alpha(2.0)
        .adapt_freq(0.1)
        .crossover("sbx", prob=1.0, eta=30.0)
        .mutation("pm", prob=1.0 / 6.0, eta=20.0)
        .result_mode("population")
        .build()
    )


def _ccmo_de() -> CCMOConfig:
    return CCMOConfig.builder().pop_size(4).crossover("de", cr=0.9, f=0.5).mutation("pm", prob=1.0 / 6.0, eta=20.0).build()


def _top_phase_two() -> ToPConfig:
    return (
        ToPConfig.builder()
        .pop_size(5)
        .crossover("de", cr=0.9, f=0.5)
        .mutation("pm", prob=1.0 / 6.0, eta=20.0)
        .phase_one_evaluation_fraction(0.0)
        .build()
    )


def _cmoeams_exp() -> CMOEAMSConfig:
    return (
        CMOEAMSConfig.builder()
        .pop_size(5)
        .crossover("de", cr=0.9, f=0.5)
        .de_variant("rand_1_exp")
        .mutation("pm", prob=1.0 / 6.0, eta=20.0)
        .feasible_ratio_threshold(0.3)
        .build()
    )


def _pps_pull() -> PPSConfig:
    # r_k starts at 1, so a switch threshold of 1 starts the pull stage in the first generation.
    return (
        PPSConfig.builder()
        .pop_size(5)
        .crossover("de", cr=0.9, f=0.5)
        .mutation("pm", prob=1.0 / 6.0, eta=20.0)
        .switch_threshold(1.0)
        .build()
    )


def _pesa2_small_internal() -> PESA2Config:
    return (
        PESA2Config.builder()
        .pop_size(4)
        .internal_population_size(3)
        .crossover("sbx", prob=0.7, eta=20.0)
        .mutation("pm", prob="1/n", eta=20.0)
        .build()
    )


_ALGORITHMS: tuple[tuple[str, str, Callable[[], Any], dict[str, int]], ...] = (
    ("nsgaii", "zdt1", lambda: NSGAIIConfig.default(pop_size=8, n_var=6), {"n_var": 6}),
    ("nsgaiii", "dtlz2", _nsgaiii, {"n_var": 6, "n_obj": 3}),
    ("moead", "zdt1", lambda: MOEADConfig.default(pop_size=6, n_var=6, n_obj=2), {"n_var": 6}),
    ("spea2", "zdt1", lambda: SPEA2Config.default(pop_size=8, n_var=6), {"n_var": 6}),
    ("ibea", "zdt1", lambda: IBEAConfig.default(pop_size=8, n_var=6), {"n_var": 6}),
    ("smsemoa", "zdt1", lambda: SMSEMOAConfig.default(pop_size=8, n_var=6), {"n_var": 6}),
    ("smpso", "zdt1", lambda: SMPSOConfig.default(pop_size=8, n_var=6), {"n_var": 6}),
    ("agemoea", "zdt1", lambda: AGEMOEAConfig.default(pop_size=8, n_var=6), {"n_var": 6}),
    ("rvea", "dtlz2", _rvea, {"n_var": 6, "n_obj": 3}),
    # CCMO: two initial populations of 4, then one generation, on a constrained problem and with the DE variation.
    ("ccmo", "c1dtlz1", lambda: CCMOConfig.default(pop_size=4, n_var=7), {"n_var": 7, "n_obj": 3}),
    ("ccmo", "zdt1", _ccmo_de, {"n_var": 6}),
    # C-TAEA: 6 requested weight vectors give 6 with three objectives; 5 with two leave a partial generation.
    ("ctaea", "c1dtlz1", lambda: CTAEAConfig.default(pop_size=6, n_var=7), {"n_var": 7, "n_obj": 3}),
    ("ctaea", "zdt1", lambda: CTAEAConfig.default(pop_size=5, n_var=6), {"n_var": 6}),
    # ToP: one generation of phase 1 on a constrained problem; phase 2 from the start, with a partial generation.
    ("top", "c1dtlz1", lambda: ToPConfig.default(pop_size=6, n_var=7), {"n_var": 7, "n_obj": 3}),
    ("top", "zdt1", _top_phase_two, {"n_var": 6}),
    # CMOEA-MS: the GA variation on a constrained problem; the exponential DE variation, with a partial generation.
    ("cmoeams", "c1dtlz1", lambda: CMOEAMSConfig.default(pop_size=6, n_var=7), {"n_var": 7, "n_obj": 3}),
    ("cmoeams", "zdt1", _cmoeams_exp, {"n_var": 6}),
    # PPS: the push stage on a constrained problem with a lattice of 6 weight vectors; the pull stage, with a partial generation.
    ("pps", "c1dtlz1", lambda: PPSConfig.default(pop_size=6, n_var=7), {"n_var": 7, "n_obj": 3}),
    ("pps", "zdt1", _pps_pull, {"n_var": 6}),
    # PAES: an archive of 6 on a constrained problem with three objectives, and an archive of 4 that fills.
    ("paes", "c1dtlz1", lambda: PAESConfig.default(pop_size=6, n_var=7), {"n_var": 7, "n_obj": 3}),
    ("paes", "zdt1", lambda: PAESConfig.default(pop_size=4, n_var=6), {"n_var": 6}),
    # GDE3: a constrained problem with three objectives, and a budget that ends inside a generation.
    ("gde3", "c1dtlz1", lambda: GDE3Config.default(pop_size=6), {"n_var": 7, "n_obj": 3}),
    ("gde3", "zdt1", lambda: GDE3Config.default(pop_size=5), {"n_var": 6}),
    # PESA-II: an archive of 6 on a constrained problem, whose second internal population the budget cuts to 2; an archive of 4 that fills.
    ("pesa2", "c1dtlz1", lambda: PESA2Config.default(pop_size=6, n_var=7), {"n_var": 7, "n_obj": 3}),
    ("pesa2", "zdt1", _pesa2_small_internal, {"n_var": 6}),
    # DE: its own repair of the bounds, and another strategy and repair with a partial generation.
    ("de", "rosenbrock", lambda: DEConfig.default(pop_size=6), {"n_var": 5}),
    ("de", "rastrigin", lambda: DEConfig(pop_size=5, strategy="best/1/bin", repair=("clip", {})), {"n_var": 5}),
    # SHADE and L-SHADE: their memory, their archive and the shrinking population, with a partial generation.
    ("shade", "rosenbrock", lambda: SHADEConfig.default(pop_size=6), {"n_var": 5}),
    ("shade", "rastrigin", lambda: SHADEConfig(pop_size=5, memory_size=2, archive_rate=0.0, repair=("clip", {})), {"n_var": 5}),
    ("lshade", "rosenbrock", lambda: LSHADEConfig.default(pop_size=9), {"n_var": 5}),
    ("lshade", "rastrigin", lambda: LSHADEConfig(pop_size=7, min_pop_size=7, memory_size=3, p=0.4), {"n_var": 5}),
    # CMA-ES: restarts on both, the default ones and others, with a partial generation.
    ("cmaes", "rosenbrock", lambda: CMAESConfig.default(n_var=5), {"n_var": 5}),
    ("cmaes", "step", lambda: CMAESConfig(pop_size=4, sigma=1.0, restart_growth=1.0), {"n_var": 5}),
    # PSO: the standard, and every other option.
    ("pso", "rosenbrock", lambda: PSOConfig.default(pop_size=7), {"n_var": 5}),
    ("pso", "rastrigin", lambda: PSOConfig(pop_size=6, topology="global", c1=2.8, c2=1.3, vmax_fraction=1.0), {"n_var": 5}),
    # GA: every encoding and every option.
    ("ga", "rosenbrock", lambda: GAConfig.default(pop_size=8, n_var=5), {"n_var": 5}),
    ("ga", "tsp_kroa100", lambda: GAConfig.default(pop_size=6, encoding="permutation"), {}),
    (
        "ga",
        "rastrigin",
        lambda: GAConfig(
            pop_size=8,
            crossover=("sbx", {"prob": 0.8, "eta": 5.0}),
            mutation=("pm", {"prob": "1/n", "eta": 10.0}),
            selection=("tournament", {"size": 3}),
            offspring_size=3,
            replacement="generational",
            elites=2,
            repair=("random", {}),
        ),
        {"n_var": 5},
    ),
    # CRO: a reef with real variables and one with a permutation, and every other option.
    ("cro", "rosenbrock", lambda: CROConfig.default(pop_size=10, n_var=5), {"n_var": 5}),
    ("cro", "tsp_kroa100", lambda: CROConfig.default(pop_size=8, encoding="permutation"), {}),
    (
        "cro",
        "rastrigin",
        lambda: CROConfig(
            pop_size=9,
            crossover=("blx_alpha", {"prob": 0.9, "alpha": 0.4}),
            mutation=("gaussian", {"prob": 1.0, "sigma": 0.01}),
            occupancy=0.5,
            spawning_fraction=0.6,
            attempts=2,
            budding_fraction=0.3,
            depredation_fraction=0.4,
            depredation_probability=0.7,
            depredation_schedule="constant",
            repair=("reflect", {}),
        ),
        {"n_var": 5},
    ),
    # CRO-SL: its substrates, with a local search in every step and with crossovers of VAMOS among them.
    ("crosl", "rosenbrock", lambda: CROSLConfig(12, PAPER_SUBSTRATES, ("pm", {"prob": 0.2}), local_search_interval=1), {"n_var": 5}),
    (
        "crosl",
        "rastrigin",
        lambda: CROSLConfig(
            pop_size=20,
            substrates=(("blx_alpha", {"prob": 0.9, "alpha": 0.4}), ("multi_point", {"points": 3}), ("gaussian", {"prob": "1/n"})),
            mutation=("gaussian", {"prob": 1.0, "sigma": 0.01}),
            local_search_interval=2,
            local_search_evaluations=7,
            local_search_step=0.3,
            restart_steps=1,
            restart_improvement=1e6,
            restart_diversity=0.9,
            repair=("reflect", {}),
        ),
        {"n_var": 5},
    ),
    # ILS: no population; the default configuration, and every other option.
    ("ils", "tsp_kroa100", ILSConfig.default, {}),
    ("ils", "tsp_krob100", lambda: ILSConfig("insertion", "best", ("swap", {"strength": 2}), "random_walk"), {}),
    ("tabu", "tsp_kroa100", TabuConfig.default, {}),
    ("tabu", "qap_tai12a", lambda: TabuConfig("swap", 5, 9, aspiration_age=40), {}),
    ("vns", "tsp_kroa100", VNSConfig.default, {}),
    ("vns", "tsp_krob100", lambda: VNSConfig("insertion", "first", "swap", k_min=2, k_max=6, k_step=2), {}),
    ("sa", "tsp_kroa100", SAConfig.default, {}),
    ("sa", "tsp_krob100", lambda: SAConfig("swap", initial_temperature=500.0, cooling=0.5, size_factor=0.01, min_acceptance=0.5), {}),
)


@pytest.mark.parametrize(("algorithm", "problem", "config_factory", "problem_dimensions"), _ALGORITHMS)
@pytest.mark.parametrize("engine", ["numpy", "auto"])
def test_all_registered_built_in_algorithms_replay_exactly(
    algorithm: str,
    problem: str,
    config_factory: Callable[[], Any],
    problem_dimensions: dict[str, int],
    tmp_path: Path,
    engine: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if engine == "auto":
        pytest.importorskip("numba")
    config = config_factory()
    pop_size = int(config.to_dict().get("pop_size", 1))
    result = vamos.optimize(
        problem,
        algorithm=algorithm,
        algorithm_config=config,
        termination=("max_evaluations", max(12, pop_size * 2)),
        engine=engine,
        seed=3,
        **problem_dimensions,
    )
    source = vamos.save_result(result, tmp_path / f"{algorithm}-source")

    if engine == "auto":
        assert source.manifest.requested_spec["defaults"]["engine"] == "auto"
        assert source.manifest.resolved_spec["backend"]["kernel"]["resolution"]["name"] == "numba"
        # Replay must use stored resolution even if today's auto policy differs.
        monkeypatch.setattr("vamos.experiment.runtime.catalog._has_numba", lambda: False)

    replay = vamos.reproduce(source.root, output=tmp_path / f"{algorithm}-replay")

    assert replay.exact
    assert replay.task_id == source.manifest.task_id
    assert {"F", "X"}.issubset({item.role for item in replay.comparisons if item.exact})


@pytest.mark.parametrize("problem", ["zdt1", "re21", "int_alloc", "bin_feat", "tsp6", "mixed_design"])
def test_representative_builtin_problem_encodings_replay(problem: str, tmp_path: Path) -> None:
    result = vamos.optimize(problem, algorithm="nsgaii", pop_size=6, max_evaluations=12, engine="numpy", seed=4)
    source = vamos.save_result(result, tmp_path / f"{problem}-source")

    replay = vamos.reproduce(source.root, output=tmp_path / f"{problem}-replay")

    assert replay.exact


@pytest.mark.parametrize("engine", ["numba", "moocore"])
def test_optional_backend_exact_replay_without_substitution(engine: str, tmp_path: Path) -> None:
    pytest.importorskip(engine)
    result = vamos.optimize("zdt1", algorithm="nsgaii", pop_size=8, max_evaluations=16, engine=engine, seed=5, n_var=6)
    source = vamos.save_result(result, tmp_path / f"{engine}-source")

    replay = vamos.reproduce(source.root, output=tmp_path / f"{engine}-replay")
    replay_run = vamos.load_run(replay.output_root)

    kernel = replay_run.manifest.resolved_spec["backend"]["kernel"]
    assert replay.exact
    assert kernel["resolution"]["name"] == engine
