from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import cast

from vamos.engine.algorithm.builders import (
    build_agemoea_algorithm,
    build_ccmo_algorithm,
    build_cmaes_algorithm,
    build_cmoeams_algorithm,
    build_ctaea_algorithm,
    build_de_algorithm,
    build_ga_algorithm,
    build_gde3_algorithm,
    build_ibea_algorithm,
    build_lshade_algorithm,
    build_moead_algorithm,
    build_nsgaii_algorithm,
    build_nsgaiii_algorithm,
    build_paes_algorithm,
    build_pesa2_algorithm,
    build_pps_algorithm,
    build_pso_algorithm,
    build_rvea_algorithm,
    build_shade_algorithm,
    build_smpso_algorithm,
    build_smsemoa_algorithm,
    build_spea2_algorithm,
    build_top_algorithm,
    build_trajectory_algorithm,
)
from vamos.engine.algorithm.catalog import POPULATION_FREE_ALGORITHMS
from vamos.engine.algorithm.components.weight_vectors import bind_config_vector_files
from vamos.engine.algorithm.config import GenericAlgorithmConfig
from vamos.engine.algorithm.config.types import AlgorithmConfigProtocol
from vamos.engine.algorithm.registry import resolve_algorithm
from vamos.engine.archive import ExternalArchiveConfig
from vamos.engine.config.variation import VariationConfig
from vamos.foundation.core.experiment_config import ExperimentConfig
from vamos.foundation.encoding import normalize_encoding
from vamos.foundation.exceptions import ConfigurationError
from vamos.foundation.kernel.registry import resolve_kernel
from vamos.foundation.problem.types import ProblemProtocol

# Built-in algorithms that record offspring genealogy through survival.
GENEALOGY_ALGORITHMS = ("nsgaii", "moead", "smsemoa", "nsgaiii", "spea2", "ibea", "smpso")
_ALGORITHMS_WITHOUT_GENEALOGY = (
    *("agemoea", "rvea", "ccmo", "ctaea", "top", "cmoeams", "pps", "paes", "gde3", "pesa2"),
    *("de", "shade", "lshade", "cmaes", "pso", "ga"),
    *POPULATION_FREE_ALGORITHMS,
)


def _plugin_default_config(
    problem: ProblemProtocol,
    config: ExperimentConfig,
) -> GenericAlgorithmConfig:
    return GenericAlgorithmConfig(
        {
            "pop_size": config.population_size,
            "offspring_size": config.offspring_size(),
            "n_var": problem.n_var,
            "n_obj": problem.n_obj,
            "encoding": normalize_encoding(getattr(problem, "encoding", "real")),
        }
    )


def build_algorithm(
    algorithm_name: str,
    engine_name: str,
    problem: ProblemProtocol,
    config: ExperimentConfig,
    *,
    algorithm_config: AlgorithmConfigProtocol | None = None,
    external_archive: ExternalArchiveConfig | None = None,
    selection_pressure: int = 2,
    variations: Mapping[str, VariationConfig | None] | None = None,
    track_genealogy: bool = False,
) -> tuple[object, AlgorithmConfigProtocol]:
    """
    Factory to build the algorithm instance.
    """
    kernel = resolve_kernel(engine_name)
    algorithm_key = algorithm_name.lower()
    if track_genealogy and algorithm_key in _ALGORITHMS_WITHOUT_GENEALOGY:
        raise ConfigurationError(
            f"track_genealogy is not supported by {algorithm_name}: it does not record genealogy.",
            suggestion=f"Use one of {', '.join(GENEALOGY_ALGORITHMS)}, or drop track_genealogy.",
        )
    variations = variations or {}
    pop_size = config.population_size
    offspring_size = config.offspring_size()

    if algorithm_config is not None:
        algo_ctor = resolve_algorithm(algorithm_key)
        # VAMOS 1.5.0: a vector file is bound to the file the run reads and the digest of its vectors.
        algorithm_config = cast(AlgorithmConfigProtocol, bind_config_vector_files(algorithm_config, problem.n_obj))
        return algo_ctor(dict(algorithm_config.to_dict()), kernel), algorithm_config

    builders: dict[str, Callable[[], tuple[object, AlgorithmConfigProtocol]]] = {
        "nsgaii": lambda: build_nsgaii_algorithm(
            kernel=kernel,
            problem=problem,
            pop_size=pop_size,
            offspring_size=offspring_size,
            selection_pressure=selection_pressure,
            external_archive=external_archive,
            nsgaii_variation=variations.get("nsgaii"),
            track_genealogy=track_genealogy,
        ),
        "moead": lambda: build_moead_algorithm(
            kernel=kernel,
            problem=problem,
            pop_size=pop_size,
            moead_variation=variations.get("moead"),
            track_genealogy=track_genealogy,
        ),
        "smsemoa": lambda: build_smsemoa_algorithm(
            kernel=kernel,
            problem=problem,
            pop_size=pop_size,
            smsemoa_variation=variations.get("smsemoa"),
            track_genealogy=track_genealogy,
        ),
        "nsgaiii": lambda: build_nsgaiii_algorithm(
            kernel=kernel,
            problem=problem,
            pop_size=pop_size,
            nsgaiii_variation=variations.get("nsgaiii"),
            track_genealogy=track_genealogy,
        ),
        "spea2": lambda: build_spea2_algorithm(
            kernel=kernel,
            problem=problem,
            pop_size=pop_size,
            selection_pressure=selection_pressure,
            external_archive=external_archive,
            spea2_variation=variations.get("spea2"),
            track_genealogy=track_genealogy,
        ),
        "ibea": lambda: build_ibea_algorithm(
            kernel=kernel,
            problem=problem,
            pop_size=pop_size,
            selection_pressure=selection_pressure,
            ibea_variation=variations.get("ibea"),
            track_genealogy=track_genealogy,
        ),
        "smpso": lambda: build_smpso_algorithm(
            kernel=kernel,
            problem=problem,
            pop_size=pop_size,
            external_archive=external_archive,
            smpso_variation=variations.get("smpso"),
            track_genealogy=track_genealogy,
        ),
        "agemoea": lambda: build_agemoea_algorithm(
            kernel=kernel,
            problem=problem,
            pop_size=pop_size,
            agemoea_variation=variations.get("agemoea"),
        ),
        "rvea": lambda: build_rvea_algorithm(
            kernel=kernel,
            problem=problem,
            pop_size=pop_size,
            rvea_variation=variations.get("rvea"),
        ),
        "ccmo": lambda: build_ccmo_algorithm(
            kernel=kernel,
            problem=problem,
            pop_size=pop_size,
            ccmo_variation=variations.get("ccmo"),
        ),
        "ctaea": lambda: build_ctaea_algorithm(
            kernel=kernel,
            problem=problem,
            pop_size=pop_size,
            ctaea_variation=variations.get("ctaea"),
        ),
        "top": lambda: build_top_algorithm(
            kernel=kernel,
            problem=problem,
            pop_size=pop_size,
            top_variation=variations.get("top"),
        ),
        "cmoeams": lambda: build_cmoeams_algorithm(
            kernel=kernel,
            problem=problem,
            pop_size=pop_size,
            cmoeams_variation=variations.get("cmoeams"),
        ),
        "pps": lambda: build_pps_algorithm(
            kernel=kernel,
            problem=problem,
            pop_size=pop_size,
            pps_variation=variations.get("pps"),
        ),
        "paes": lambda: build_paes_algorithm(
            kernel=kernel,
            problem=problem,
            pop_size=pop_size,
            paes_variation=variations.get("paes"),
        ),
        "gde3": lambda: build_gde3_algorithm(
            kernel=kernel,
            problem=problem,
            pop_size=pop_size,
            gde3_variation=variations.get("gde3"),
        ),
        "pesa2": lambda: build_pesa2_algorithm(
            kernel=kernel,
            problem=problem,
            pop_size=pop_size,
            pesa2_variation=variations.get("pesa2"),
        ),
        "de": lambda: build_de_algorithm(
            kernel=kernel,
            problem=problem,
            pop_size=pop_size,
            de_variation=variations.get("de"),
        ),
        "shade": lambda: build_shade_algorithm(
            kernel=kernel,
            problem=problem,
            pop_size=pop_size,
            shade_variation=variations.get("shade"),
        ),
        "lshade": lambda: build_lshade_algorithm(
            kernel=kernel,
            problem=problem,
            pop_size=pop_size,
            lshade_variation=variations.get("lshade"),
        ),
        "cmaes": lambda: build_cmaes_algorithm(
            kernel=kernel,
            problem=problem,
            pop_size=pop_size,
            cmaes_variation=variations.get("cmaes"),
        ),
        "pso": lambda: build_pso_algorithm(
            kernel=kernel,
            problem=problem,
            pop_size=pop_size,
            pso_variation=variations.get("pso"),
        ),
        "ga": lambda: build_ga_algorithm(
            kernel=kernel,
            problem=problem,
            pop_size=pop_size,
            selection_pressure=selection_pressure,
            ga_variation=variations.get("ga"),
        ),
    }

    if algorithm_key in POPULATION_FREE_ALGORITHMS:
        return build_trajectory_algorithm(algorithm_key, kernel=kernel, problem=problem, variation=variations.get(algorithm_key))
    builder = builders.get(algorithm_key)
    if builder is not None:
        return builder()

    plugin_config = _plugin_default_config(problem, config)
    algo_ctor = resolve_algorithm(algorithm_key)
    return algo_ctor(dict(plugin_config.to_dict()), kernel), plugin_config
