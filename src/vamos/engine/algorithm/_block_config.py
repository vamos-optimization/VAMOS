"""The configuration of a command-line run: the one of ``optimize`` with the fields that its algorithm block sets."""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from typing import Any, cast

from vamos.engine.algorithm.catalog import POPULATION_FREE_ALGORITHMS, algorithm_label, check_encoding
from vamos.engine.algorithm.components.weight_vectors import vector_source
from vamos.engine.algorithm.config.base import _normalize_tournament_selection_kwargs
from vamos.engine.algorithm.config.defaults import build_default_algorithm_config, default_result_mode
from vamos.engine.algorithm.config.moead import _check_neighbourhood
from vamos.engine.algorithm.config.rvea import reference_vector_partitions
from vamos.engine.algorithm.config.types import AlgorithmConfigProtocol
from vamos.engine.archive import ExternalArchiveConfig
from vamos.engine.config.variation import ensure_operator_tuple, resolve_default_variation_config
from vamos.engine.variation.helpers import ensure_supported_repair_name
from vamos.engine.variation.operator_checks import check_operator
from vamos.foundation.encoding import EncodingLike, normalize_encoding
from vamos.foundation.exceptions import ConfigurationError
from vamos.foundation.problem.types import ProblemProtocol

# Fields written as an operator: a name, a pair (name, parameters) or a mapping with ``method``.
_OPERATOR_FIELDS = ("crossover", "mutation", "selection", "repair", "aggregation", "perturbation")
# The fields that name the vectors of an algorithm whose default vectors do not exist for every population.
_VECTOR_FIELDS: dict[str, tuple[str, ...]] = {"rvea": ("n_partitions", "reference_vectors"), "nsgaiii": ("reference_directions",)}
_VECTOR_SOURCES = ("weight_vectors", "reference_vectors", "reference_directions")
# The algorithms that --external-archive-size gives an archive, and those whose own archive takes its capacity.
_EXTERNAL_ARCHIVE_ALGORITHMS = ("nsgaii", "spea2", "smpso")
_ARCHIVE_SIZE_ALGORITHMS = ("spea2", "smpso")
# The algorithms whose tournament --selection-pressure sizes; the size 2 is their default.
_TOURNAMENT_ALGORITHMS = ("nsgaii", "ibea", "ga")
_DEFAULT_PRESSURE = 2


def configure_algorithm(
    algorithm: str,
    problem: ProblemProtocol,
    *,
    pop_size: int,
    offspring_size: int | None = None,
    block: Mapping[str, Any] | None = None,
    external_archive: ExternalArchiveConfig | None = None,
    selection_pressure: int = _DEFAULT_PRESSURE,
    track_genealogy: bool = False,
) -> AlgorithmConfigProtocol | None:
    """The configuration of the built-in ``algorithm`` for ``problem``; ``None`` for another algorithm.

    It starts from the configuration that ``optimize`` runs with this population, and the ``block`` of the
    command line replaces the fields it sets. A crossover or mutation that names the default operator keeps the
    default parameters it leaves out. A field set to ``None`` and ``repair: "auto"`` keep the default.
    """
    encoding = normalize_encoding(getattr(problem, "encoding", "real"))
    check_encoding(algorithm, encoding)
    values = {key: value for key, value in (block or {}).items() if value is not None}
    names_vectors = any(field in values for field in _VECTOR_FIELDS.get(algorithm, ()))
    config = build_default_algorithm_config(
        algorithm,
        # The block's vectors say which population fits, not the default ones.
        pop_size=None if names_vectors or algorithm in POPULATION_FREE_ALGORITHMS else pop_size,
        n_var=problem.n_var,
        n_obj=problem.n_obj,
        encoding=encoding,
    )
    if config is None:
        return None

    fields = {field.name for field in dataclasses.fields(cast(Any, config))}
    changes: dict[str, Any] = {"result_mode": default_result_mode(algorithm)}
    if algorithm not in POPULATION_FREE_ALGORITHMS:
        changes["pop_size"] = pop_size
    if offspring_size is not None and algorithm == "nsgaii":
        changes["offspring_size"] = offspring_size
    if selection_pressure != _DEFAULT_PRESSURE and algorithm in _TOURNAMENT_ALGORITHMS:
        changes["selection"] = ("tournament", {"size": selection_pressure})
    if external_archive is not None and algorithm in _EXTERNAL_ARCHIVE_ALGORITHMS:
        changes["external_archive"] = external_archive
        if external_archive.capacity is not None and algorithm in _ARCHIVE_SIZE_ALGORITHMS:
            changes["archive_size"] = external_archive.capacity
    if track_genealogy:
        changes["track_genealogy"] = True
    changes.update(_operator_changes(algorithm, config, values, encoding))
    changes.update({key: value for key, value in values.items() if key not in _OPERATOR_FIELDS})
    for name in _VECTOR_SOURCES:
        if changes.get(name) is not None:
            changes[name] = vector_source(changes[name], field=name, allow_method=True)
    if algorithm == "rvea" and changes.get("reference_vectors") is not None:
        changes.setdefault("n_partitions", reference_vector_partitions(changes["reference_vectors"]))
    built = _with_fields(config, {key: value for key, value in changes.items() if key in fields}, values)
    if algorithm == "moead":
        _check_neighbourhood(getattr(built, "neighbor_size", None), pop_size)
    return built


def _operator_changes(
    algorithm: str, config: AlgorithmConfigProtocol, values: Mapping[str, Any], encoding: EncodingLike
) -> dict[str, tuple[str, dict[str, Any]]]:
    """The operators that a block sets, as ``(name, parameters)``."""
    operators = {
        key: ensure_operator_tuple(values[key], key=key)
        for key in _OPERATOR_FIELDS
        if key in values and not (key == "repair" and values[key] == "auto")
    }
    own_operators = getattr(type(config), "_own_operators", {})
    for kind in ("crossover", "mutation", "repair"):
        if kind in operators:
            check_operator(kind, *operators[kind], encoding=encoding, own=own_operators.get(kind))
    if "repair" in operators:
        ensure_supported_repair_name(encoding, operators["repair"][0])
    if "selection" in operators:
        name, params = operators["selection"]
        operators["selection"] = (name, _normalize_tournament_selection_kwargs(name, params))
    defaults = {key: getattr(config, key) for key in ("crossover", "mutation") if getattr(config, key, None) is not None}
    if "crossover" in operators and defaults.get("crossover", ("",))[0] == "de":
        operators["crossover"] = _lowercase_de_parameters(operators["crossover"], algorithm_label(algorithm))
    merged = resolve_default_variation_config(encoding, operators, defaults=defaults)
    return {key: cast("tuple[str, dict[str, Any]]", merged[key]) for key in operators}


def _lowercase_de_parameters(crossover: tuple[str, dict[str, Any]], label: str) -> tuple[str, dict[str, Any]]:
    """The crossover of a block with the parameters ``CR`` and ``F`` named ``cr`` and ``f``, as in the default they replace.

    Giving a parameter in both cases is ambiguous and rejected.
    """
    name, params = crossover
    renamed: dict[str, Any] = {}
    for key, value in params.items():
        lower = key.lower() if key in ("CR", "F") else key
        if lower in renamed:
            raise ValueError(f"{label}'s crossover takes {lower} or {lower.upper()}, not both.")
        renamed[lower] = value
    return name, renamed


def _with_fields(config: AlgorithmConfigProtocol, changes: Mapping[str, Any], block: Mapping[str, Any]) -> AlgorithmConfigProtocol:
    """``config`` with ``changes``, which the configuration class validates; an error names the block's fields."""
    try:
        return cast(AlgorithmConfigProtocol, cast(Any, type(config)).from_dict({**config.to_dict(), **changes}))
    except ConfigurationError:
        raise
    except (TypeError, ValueError) as exc:
        names = ", ".join(sorted(key for key in changes if key in block))
        raise ConfigurationError(f"Invalid algorithm field(s) {names}: {exc}" if names else str(exc)) from exc


__all__ = ["configure_algorithm"]
