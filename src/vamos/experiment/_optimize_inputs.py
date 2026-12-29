"""Checks of ``optimize`` arguments that would otherwise be ignored or applied only in part."""

from __future__ import annotations

import dataclasses
import numbers
from collections.abc import Mapping
from typing import Any, cast

from vamos.engine.algorithm.catalog import ENABLED_ALGORITHMS, POPULATION_FREE_ALGORITHMS, algorithm_label, limit_violation
from vamos.engine.algorithm.components.weight_vectors import bind_config_vector_files
from vamos.engine.algorithm.config import GenericAlgorithmConfig
from vamos.engine.algorithm.config.defaults import config_algorithm
from vamos.engine.algorithm.config.types import AlgorithmConfigProtocol
from vamos.engine.algorithm.variants import canonical_algorithm_name
from vamos.engine.archive import ExternalArchiveConfig
from vamos.engine.archive.factory import resolve_archive_seed
from vamos.experiment.types import TerminationSpec
from vamos.foundation.exceptions import ConfigurationError
from vamos.foundation.problem.registry import get_problem_specs
from vamos.foundation.problem.types import ProblemProtocol

_DIMENSIONS = ("n_var", "n_obj")


def check_problem_arguments(
    problem: object,
    *,
    n_var: int | None,
    n_obj: int | None,
    problem_kwargs: Mapping[str, object] | None,
) -> Mapping[str, object] | None:
    """Reject dimension arguments that a problem instance would ignore and kwargs a name cannot take.

    Returns ``problem_kwargs`` with a registered problem's options as the run artifact records them, so that the
    problem is built with the recorded values.
    """
    if isinstance(problem, str):
        spec = get_problem_specs().get(problem)
        options = {key: value for key, value in (problem_kwargs or {}).items() if key not in _DIMENSIONS}
        if spec is not None and options:
            # The registry entry's factory declares the problem's other options; an unknown name fails later.
            dimensions = {key: value for key, value in (problem_kwargs or {}).items() if key in _DIMENSIONS}
            return {**dimensions, **spec.check_options(options)}
        return problem_kwargs
    if isinstance(problem, type):
        return problem_kwargs
    given = [name for name, value in (("n_var", n_var), ("n_obj", n_obj), ("problem_kwargs", problem_kwargs)) if value is not None]
    if given:
        raise ConfigurationError(
            f"{', '.join(given)} cannot change a problem instance, which already has its dimensions "
            f"(n_var={getattr(problem, 'n_var', '?')}, n_obj={getattr(problem, 'n_obj', '?')}).",
            suggestion="Build the instance with the dimensions you want, or pass a registered problem name or a problem class.",
        )
    return problem_kwargs


def check_budget(max_evaluations: int | None, termination: TerminationSpec | None) -> TerminationSpec | None:
    """``termination`` with whole counts as integers; reject a ``max_evaluations`` that it would override."""
    if termination is None:
        return None
    termination = _with_integer_counts(termination)
    if max_evaluations is None:
        return termination
    kind, value = termination
    if kind == "max_evaluations" and not isinstance(value, bool) and value == max_evaluations:
        return termination
    raise ConfigurationError(
        f"max_evaluations={max_evaluations} conflicts with termination={termination!r}; termination decides when the run stops.",
        suggestion="Pass only termination, or only max_evaluations.",
    )


def _with_integer_counts(termination: TerminationSpec) -> TerminationSpec:
    """``termination`` with a float that is a whole count, such as ``1e4``, as the integer that the run records.

    Other values stay as they are, for the check of their criterion to reject.
    """
    kind, value = termination
    if kind in {"max_evaluations", "n_gen"}:
        return kind, _whole_as_int(value)
    if isinstance(value, Mapping) and "max_evaluations" in value:
        return kind, {**value, "max_evaluations": _whole_as_int(value["max_evaluations"])}
    return termination


def _whole_as_int(value: Any) -> Any:
    if isinstance(value, numbers.Real) and not isinstance(value, numbers.Integral) and float(value).is_integer():
        return int(float(value))
    return value


def check_algorithm_config(algorithm: str, algorithm_config: object) -> None:
    """Reject a configuration of another built-in algorithm, and a generic one for a built-in."""
    canonical = canonical_algorithm_name(algorithm)
    if isinstance(algorithm_config, GenericAlgorithmConfig):
        if canonical in ENABLED_ALGORITHMS:
            raise ConfigurationError(
                f"GenericAlgorithmConfig is for plugin algorithms; {algorithm} is built in, and a generic mapping can set "
                "keys its typed configuration does not record, so the run could not be reproduced.",
                suggestion=f"Use the configuration class of {algorithm}, for example from vamos.algorithms.",
            )
        return
    owner = config_algorithm(algorithm_config)
    if owner is not None and owner != canonical:
        raise ConfigurationError(
            f"{type(algorithm_config).__name__} configures {owner}, not {algorithm}.",
            suggestion=f"Pass algorithm={owner!r}, or a configuration of {algorithm}.",
        )


def check_config_population(algorithm_config: AlgorithmConfigProtocol, pop_size: int | None) -> None:
    """Reject a ``pop_size`` argument that is not the population of the configuration."""
    if pop_size is None:
        return
    configured = algorithm_config.to_dict().get("pop_size")
    if configured is None:
        raise ConfigurationError(
            "pop_size cannot be provided unless algorithm_config defines 'pop_size'; set it on algorithm_config instead."
        )
    if isinstance(configured, bool) or not isinstance(configured, (int, str)):
        raise ConfigurationError("algorithm_config 'pop_size' must be an int.")
    try:
        population = int(configured)
    except ValueError as exc:
        raise ConfigurationError("algorithm_config 'pop_size' must be an int.") from exc
    if pop_size != population:
        raise ConfigurationError(
            f"Conflicting pop_size: pop_size={pop_size} but algorithm_config.pop_size={population}. "
            "Set pop_size on algorithm_config (single source of truth)."
        )


def with_archive_seed(algorithm_config: AlgorithmConfigProtocol, seed: int) -> AlgorithmConfigProtocol:
    """``algorithm_config`` with the effective ``rng_seed`` of its external archive for the run ``seed``.

    ``ref_dirs`` pruning and the ``kmeans`` final selection without an ``rng_seed`` draw from
    the stream derived from the run seed; resolving it here records the seed in the run's
    resolved configuration, which replay then reuses.
    """
    archive = getattr(algorithm_config, "external_archive", None)
    if (
        not isinstance(archive, ExternalArchiveConfig)
        or not dataclasses.is_dataclass(algorithm_config)
        or isinstance(algorithm_config, type)
    ):
        return algorithm_config
    resolved = resolve_archive_seed(archive, seed)
    if resolved is archive:
        return algorithm_config
    return dataclasses.replace(algorithm_config, external_archive=resolved)


def with_run_inputs(algorithm_config: AlgorithmConfigProtocol, seed: int, n_obj: int) -> AlgorithmConfigProtocol:
    """``algorithm_config`` as the run uses it and records it: its archive seed and its vector files resolved.

    VAMOS 1.5.0: a weight- or reference-vector file is bound to the file the run reads and the
    digest of its vectors (:func:`~vamos.engine.algorithm.components.weight_vectors.bind_config_vector_files`),
    so that replay refuses a file whose vectors have changed.
    """
    return cast(AlgorithmConfigProtocol, bind_config_vector_files(with_archive_seed(algorithm_config, seed), n_obj))


def coerce_int(name: str, value: object, *, min_value: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise ConfigurationError(f"{name} must be an integer.")
    parsed = int(value)
    if min_value is not None and parsed < min_value:
        if min_value == 1:
            raise ConfigurationError(f"{name} must be a positive integer.")
        raise ConfigurationError(f"{name} must be >= {min_value}.")
    return parsed


def check_algorithm_limits(algorithm: str, *, pop_size: int | None = None, n_obj: int | None = None, selection: object = None) -> None:
    violation = limit_violation(algorithm, pop_size=pop_size, n_obj=n_obj, selection=selection)
    if violation is not None:
        raise ConfigurationError(
            violation.message,
            details={"algorithm": algorithm, violation.field: violation.actual, violation.bound: violation.limit},
        )


def check_population(algorithm: str, pop_size: int | None) -> bool:
    """Whether ``algorithm`` has a population; reject a ``pop_size`` for one that has none."""
    if algorithm.lower() not in POPULATION_FREE_ALGORITHMS:
        return True
    if pop_size is not None:
        raise ConfigurationError(
            f"{algorithm_label(algorithm)} follows one solution and has no population; it does not take pop_size.",
            suggestion="Drop pop_size.",
        )
    return False


def problem_label_of(problem: object, instance: ProblemProtocol) -> str:
    if isinstance(problem, str):
        return problem
    for attr in ("name", "key", "label"):
        label = getattr(instance, attr, None)
        if isinstance(label, str) and label.strip():
            return label
    return instance.__class__.__name__


__all__ = [
    "check_algorithm_config",
    "check_algorithm_limits",
    "check_budget",
    "check_config_population",
    "check_population",
    "check_problem_arguments",
    "coerce_int",
    "problem_label_of",
    "with_archive_seed",
    "with_run_inputs",
]
