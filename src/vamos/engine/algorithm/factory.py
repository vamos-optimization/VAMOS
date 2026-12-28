from __future__ import annotations

from collections.abc import Mapping
from typing import cast

from vamos.engine.algorithm._block_config import configure_algorithm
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
    """The algorithm of a command-line run and the configuration it runs with.

    Without ``algorithm_config``, a built-in algorithm runs the configuration that ``optimize`` gives it, with
    what its block in ``variations`` and the other options set (:func:`configure_algorithm`).
    """
    kernel = resolve_kernel(engine_name)
    algorithm_key = algorithm_name.lower()
    if track_genealogy and algorithm_key in _ALGORITHMS_WITHOUT_GENEALOGY:
        raise ConfigurationError(
            f"track_genealogy is not supported by {algorithm_name}: it does not record genealogy.",
            suggestion=f"Use one of {', '.join(GENEALOGY_ALGORITHMS)}, or drop track_genealogy.",
        )
    if algorithm_config is None:
        algorithm_config = configure_algorithm(
            algorithm_key,
            problem,
            pop_size=config.population_size,
            offspring_size=config.offspring_population_size,
            block=(variations or {}).get(algorithm_key),
            external_archive=external_archive,
            selection_pressure=selection_pressure,
            track_genealogy=track_genealogy,
        )
    if algorithm_config is None:
        algorithm_config = _plugin_default_config(problem, config)
    # VAMOS 1.5.0: a vector file is bound to the file the run reads and the digest of its vectors.
    bound = cast(AlgorithmConfigProtocol, bind_config_vector_files(algorithm_config, problem.n_obj))
    return resolve_algorithm(algorithm_key)(dict(bound.to_dict()), kernel), bound
