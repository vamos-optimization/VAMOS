"""The configuration of a command-line run, from its sizes and the block of its algorithm."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from vamos.engine.algorithm._block_config import configure_algorithm
from vamos.engine.algorithm.config.defaults import GENEALOGY_ALGORITHMS, plugin_algorithm_config
from vamos.engine.algorithm.config.types import AlgorithmConfigProtocol
from vamos.engine.archive import ExternalArchiveConfig
from vamos.experiment._optimize_inputs import with_run_inputs
from vamos.experiment.experiment_config import ExperimentConfig
from vamos.foundation.encoding import normalize_encoding
from vamos.foundation.exceptions import ConfigurationError
from vamos.foundation.problem.types import ProblemProtocol


def run_configuration(
    algorithm: str,
    problem: ProblemProtocol,
    config: ExperimentConfig,
    *,
    block: Mapping[str, Any] | None = None,
    external_archive: ExternalArchiveConfig | None = None,
    selection_pressure: int = 2,
    track_genealogy: bool = False,
) -> AlgorithmConfigProtocol:
    """The configuration that ``algorithm`` runs with on ``problem``, as the run uses it and records it.

    A built-in algorithm runs the configuration that ``optimize`` gives it, with what its ``block`` and the other
    options set (:func:`~vamos.engine.algorithm._block_config.configure_algorithm`). Another algorithm gets the sizes.
    """
    name = algorithm.lower()
    if track_genealogy and name not in GENEALOGY_ALGORITHMS:
        raise ConfigurationError(
            f"track_genealogy is not supported by {algorithm}: it does not record genealogy.",
            suggestion=f"Use one of {', '.join(GENEALOGY_ALGORITHMS)}, or drop track_genealogy.",
        )
    configured = configure_algorithm(
        name,
        problem,
        pop_size=config.population_size,
        offspring_size=config.offspring_population_size,
        block=block,
        external_archive=external_archive,
        selection_pressure=selection_pressure,
        track_genealogy=track_genealogy,
    )
    if configured is None:
        configured = plugin_algorithm_config(
            pop_size=config.population_size,
            offspring_size=config.offspring_size(),
            n_var=problem.n_var,
            n_obj=problem.n_obj,
            encoding=normalize_encoding(getattr(problem, "encoding", "real")),
        )
    return with_run_inputs(configured, config.seed, problem.n_obj)


__all__ = ["run_configuration"]
