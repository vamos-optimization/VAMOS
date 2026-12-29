"""Build explicit requested and resolved v1 run specifications."""

from __future__ import annotations

import logging
import math
import numbers
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from importlib import metadata as importlib_metadata
from typing import Any, cast

from vamos.engine.algorithm.catalog import POPULATION_FREE_ALGORITHMS, algorithm_label
from vamos.engine.algorithm.components.weight_vectors import describe_generated_vectors, describe_vector_file, describe_weight_vectors
from vamos.engine.variation.helpers import runs_program_operator
from vamos.experiment.stopping import is_wall_clock, normalize_any
from vamos.experiment.time_limit import parse_time_limit
from vamos.foundation.problem.builder import FunctionalProblem
from vamos.foundation.problem.registry import get_problem_specs, make_problem_selection

from .component_support import BUILT_IN_ALGORITHMS, BUILT_IN_BACKENDS, BUILT_IN_OPERATORS, OPERATOR_SYNONYMS, REPLACED_OPERATOR
from .jsonio import normalize_json
from .manifest import RESOLVED_SPEC_VERSION

# Configuration name of an operator -> the name that the specification records.
_OPERATOR_ALIASES = {**{name: name for name in BUILT_IN_OPERATORS}, **OPERATOR_SYNONYMS}


@dataclass(frozen=True, slots=True)
class RunSpecInputs:
    """Resolved execution facts retained at the Python API boundary."""

    problem_built_in: bool
    problem_label: str
    problem_kwargs: Mapping[str, object] | None
    n_var_requested: int | None
    n_obj_requested: int | None
    n_var: int
    n_obj: int
    encoding: str
    algorithm_requested: str
    algorithm: str
    algorithm_config: Mapping[str, object]
    algorithm_config_explicit: bool
    max_evaluations_requested: int | None
    termination: tuple[str, object]
    pop_size_requested: int | None
    resolved_pop_size: object
    engine_requested: str | None
    engine: str
    eval_strategy: object
    seed_requested: int | None
    seed: int
    default_sources: Mapping[str, str]
    #: Module and qualified name of the user code behind a problem that is not a registry problem.
    problem_code: tuple[str, str] | None = None
    #: The explicit algorithm configuration as the caller gave it, when ``algorithm_config`` resolves values
    #: that the request leaves to the run (an external archive's seed derived from the run seed).
    algorithm_config_requested: Mapping[str, object] | None = None
    #: Whether the caller asked for the trace of the best solution, which does not change the run.
    trace: bool = False


def is_registry_problem(requested: object, instance: object, label: str) -> bool:
    """Whether a run's problem is the registry problem its label names, which replay rebuilds by that name.

    A problem requested by registry name qualifies. An instance (or a class) qualifies only when its label is a
    registry key and its class is exactly the one the registry builds for that key; user code, such as a
    ``make_problem`` function or a subclass, never does, whatever its name.
    """
    if isinstance(requested, str):
        return True
    key = _slug(label)
    if key not in get_problem_specs() or isinstance(instance, FunctionalProblem):
        return False
    try:
        reference = make_problem_selection(
            key,
            n_var=getattr(instance, "n_var", None),
            n_obj=getattr(instance, "n_obj", None),
        ).instantiate()
    except (KeyError, TypeError, ValueError):
        return False
    return type(reference) is type(instance)


def custom_problem_code(instance: object) -> tuple[str, str]:
    """Module and qualified name of the user code behind a problem: a ``make_problem`` function, else the class."""
    code: object = instance._fn if isinstance(instance, FunctionalProblem) else type(instance)
    module = getattr(code, "__module__", None)
    qualified_name = getattr(code, "__qualname__", None) or getattr(code, "__name__", None)
    return (
        module if isinstance(module, str) else "unknown",
        qualified_name if isinstance(qualified_name, str) else type(code).__name__,
    )


def build_run_specs(inputs: RunSpecInputs) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return detached canonical JSON for intent and effective execution state."""
    requested = _requested_spec(inputs)
    resolved = _resolved_spec(inputs)
    normalized_requested = normalize_json(_configuration_value(requested), field="$.requested_spec")
    normalized_resolved = normalize_json(_configuration_value(resolved), field="$.resolved_spec")
    if not isinstance(normalized_requested, dict) or not isinstance(normalized_resolved, dict):
        raise AssertionError("run spec builders returned a non-object")
    return normalized_requested, normalized_resolved


def _requested_spec(inputs: RunSpecInputs) -> dict[str, Any]:
    problem_config: dict[str, Any] = {}
    if inputs.n_var_requested is not None:
        problem_config["n_var"] = inputs.n_var_requested
    if inputs.n_obj_requested is not None:
        problem_config["n_obj"] = inputs.n_obj_requested
    if inputs.problem_kwargs:
        problem_config.update(inputs.problem_kwargs)
    requested: dict[str, Any] = {
        "version": "1",
        "problems": {inputs.problem_label: problem_config},
        "defaults": {"seed": inputs.seed_requested},
    }
    defaults = requested["defaults"]
    if not isinstance(defaults, dict):
        raise AssertionError("requested defaults is not an object")
    if inputs.algorithm_requested != "auto":
        defaults["algorithm"] = inputs.algorithm_requested
    if inputs.engine_requested is not None:
        defaults["engine"] = inputs.engine_requested
    if inputs.max_evaluations_requested is not None:
        defaults["max_evaluations"] = inputs.max_evaluations_requested
    if inputs.pop_size_requested is not None:
        defaults["population_size"] = inputs.pop_size_requested
    if inputs.trace:
        defaults["trace"] = True
    if inputs.algorithm_config_explicit:
        config = inputs.algorithm_config if inputs.algorithm_config_requested is None else inputs.algorithm_config_requested
        requested["algorithms"] = {inputs.algorithm: dict(config)}
    return requested


def _resolved_spec(inputs: RunSpecInputs) -> dict[str, Any]:
    algorithm_config = dict(inputs.algorithm_config)
    operators = _operators(algorithm_config, encoding=inputs.encoding, n_var=inputs.n_var, algorithm=inputs.algorithm)
    for key in ("crossover", "mutation", "selection", "repair", "initializer"):
        algorithm_config.pop(key, None)
    defaults_applied = [
        {
            "field": f"/{field}",
            "source": source,
            "reason": "value resolved by the VAMOS Python API",
        }
        for field, source in sorted(inputs.default_sources.items())
        if source in {"auto", "default"}
    ]
    # An algorithm without a population starts from one solution.
    pop_size = 1 if inputs.algorithm in POPULATION_FREE_ALGORITHMS else _optional_int(inputs.resolved_pop_size)
    offspring_size = _optional_int(algorithm_config.get("offspring_size")) or pop_size
    archive_size = _optional_int(algorithm_config.get("archive_size"))
    problem_config = dict(inputs.problem_kwargs or {})
    problem_config.update(
        {
            "n_var": inputs.n_var,
            "n_obj": inputs.n_obj,
            "encoding": inputs.encoding,
            "constraint_convention": "g_lte_0",
        }
    )
    result: dict[str, Any] = {
        "spec_version": RESOLVED_SPEC_VERSION,
        "problem": _problem_component(inputs, problem_config),
        "algorithm": _algorithm_component(inputs, algorithm_config, pop_size),
        "operators": operators,
        "backend": {
            "kernel": _kernel_component(inputs.engine),
            "evaluation": _evaluation_component(inputs.eval_strategy),
        },
        "termination": _termination_component(inputs.termination),
        "seed": inputs.seed,
        "population": {
            "initial_size": pop_size,
            "offspring_size": offspring_size,
            "archive_size": archive_size,
        },
        "defaults_applied": defaults_applied,
        "determinism": {
            # A wall-clock limit stops a run after a number of evaluations that depends on the machine.
            "declared": _is_deterministic(inputs.engine, inputs.eval_strategy)
            and inputs.problem_built_in
            and not _contains_executable(inputs.algorithm_config)
            and not is_wall_clock(inputs.termination),
            "rng": "numpy.random.Generator/PCG64",
        },
    }
    return result


def _algorithm_component(inputs: RunSpecInputs, config: Mapping[str, object], pop_size: int | None) -> dict[str, Any]:
    descriptor = _component(
        "algorithm",
        f"vamos.algorithm:{_slug(inputs.algorithm)}@1",
        config,
        built_in=inputs.algorithm in BUILT_IN_ALGORITHMS,
    )
    if inputs.algorithm in {"moead", "pps"} and pop_size is not None:
        # Which weight vectors MOEA/D (and PPS, VAMOS 1.5.3) runs: a Das-Dennis lattice, a jMetal file, uniform
        # weights or (VAMOS 1.5.3) a Riesz s-energy set.
        weights = config.get("weight_vectors")
        options = weights if isinstance(weights, Mapping) else {}
        path, divisions, inner = options.get("path"), options.get("divisions"), options.get("inner_divisions")
        digest, method = options.get("sha256"), options.get("method")
        try:
            descriptor["resolution"]["weight_vectors"] = describe_weight_vectors(
                pop_size,
                inputs.n_obj,
                path=path if isinstance(path, str) else None,
                divisions=_optional_int(divisions),
                inner_divisions=_optional_int(inner),
                sha256=digest if isinstance(digest, str) else None,
                method=method if isinstance(method, str) else None,
                seed=_optional_int(options.get("seed")),
            )
        except ValueError:
            # A size without weights fails when the run starts, so a study plans the task and records its failure.
            logging.getLogger(__name__).debug("No %s weight vectors to record for pop_size=%s", inputs.algorithm, pop_size, exc_info=True)
    vector_field = _VECTOR_FIELDS.get(inputs.algorithm)
    if vector_field is not None and pop_size is not None:
        # VAMOS 1.5.0: the file that NSGA-III's or RVEA's vectors come from (C-TAEA's: VAMOS 1.5.3). The
        # configuration already states a lattice, so only a path is recorded, and a run without one keeps its 1.4.0 spec.
        # The record comes from the stored configuration alone, never from the file.
        vectors = config.get(vector_field)
        path = vectors.get("path") if isinstance(vectors, Mapping) else None
        method = vectors.get("method") if isinstance(vectors, Mapping) else None
        if isinstance(path, str) and path:
            one_per_individual = inputs.algorithm in {"ctaea", "rvea"}
            descriptor["resolution"][vector_field] = describe_vector_file(path, vectors=pop_size if one_per_individual else None)
        elif isinstance(method, str) and isinstance(vectors, Mapping):
            # VAMOS 1.5.3: the method, seed and digest of generated vectors, such as the Riesz s-energy set.
            try:
                seed = _optional_int(vectors.get("seed"))
                descriptor["resolution"][vector_field] = describe_generated_vectors(pop_size, inputs.n_obj, method=method, seed=seed)
            except ValueError:
                logging.getLogger(__name__).debug(
                    "No %s %s to record for pop_size=%s", inputs.algorithm, vector_field, pop_size, exc_info=True
                )
    return descriptor


# The option that names the reference vectors of NSGA-III and RVEA, and the weight vectors of C-TAEA.
_VECTOR_FIELDS = {"ctaea": "weight_vectors", "nsgaiii": "reference_directions", "rvea": "reference_vectors"}
# Algorithms without a parent selection operator, whose spec records none (GDE3, VAMOS 1.5.3,
# DE, SHADE and L-SHADE draw their vectors by themselves, CMA-ES samples a distribution, PSO moves a swarm and every coral of
# CRO and CRO-SL give a larva; the others follow one solution).
_WITHOUT_SELECTION = ("gde3", "de", "shade", "lshade", "cmaes", "pso", "cro", "crosl", *POPULATION_FREE_ALGORITHMS)
# Algorithms whose auto repair is a rule of their own, not an operator: halfway between the violated bound and the target
# vector or, in CMA-ES, the closest solution inside the bounds, with a penalty; PSO does not evaluate a particle outside them.
_WITH_OWN_REPAIR = ("de", "shade", "lshade", "cmaes", "pso")


def _operators(config: Mapping[str, object], *, encoding: str, n_var: int, algorithm: str) -> dict[str, Any]:
    operators: dict[str, Any] = {}
    for role in ("crossover", "mutation", "selection"):
        raw = config.get(role)
        if raw is None and role == "selection" and algorithm in _WITHOUT_SELECTION:
            continue
        if raw is None and role == "selection":
            raw = ("neighborhood", {"delta": config.get("delta", 0.9)}) if algorithm == "moead" else ("tournament", {"size": 2})
        if raw is not None:
            operators[role] = _operator_component(role, raw, n_var=n_var, encoding=encoding, algorithm=algorithm)
    for name, params in cast("Iterable[tuple[str, Mapping[str, Any]]]", config.get("substrates") or ()):
        # The substrates of CRO-SL are in its configuration; only one that a program replaced is not that of VAMOS.
        if runs_program_operator(algorithm, "crossover", name, encoding):
            operators["crossover"] = _operator_component("crossover", (name, params), n_var=n_var, encoding=encoding, algorithm=algorithm)
    initializer = config.get("initializer")
    if initializer is None:
        operators["initializer"] = _operator_component("initializer", ("random", {}), n_var=n_var)
    elif isinstance(initializer, Mapping):
        init_config = dict(initializer)
        name = str(init_config.pop("type", "random"))
        operators["initializer"] = _operator_component("initializer", (name, init_config), n_var=n_var)
    else:
        operators["initializer"] = _operator_component("initializer", initializer, n_var=n_var)
    repair = config.get("repair", "auto")
    if repair == "auto":
        if algorithm in _WITH_OWN_REPAIR:
            operators["repair"] = _inactive_operator("repair", f"auto repair of {algorithm_label(algorithm)} is part of its variation")
        elif encoding == "real":
            operators["repair"] = _operator_component("repair", ("clip", {}), n_var=n_var)
        else:
            operators["repair"] = _inactive_operator("repair", f"auto repair is inactive for {encoding} encoding")
    elif repair is None:
        operators["repair"] = _inactive_operator("repair", "repair was explicitly disabled")
    else:
        operators["repair"] = _operator_component("repair", repair, n_var=n_var)
    return operators


def _operator_component(role: str, raw: object, *, n_var: int, encoding: str = "real", algorithm: str = "") -> dict[str, Any]:
    name: str
    config: dict[str, Any]
    if isinstance(raw, str):
        name, config = raw, {}
    elif isinstance(raw, (tuple, list)) and len(raw) == 2 and isinstance(raw[0], str) and isinstance(raw[1], Mapping):
        name, config = raw[0], dict(raw[1])
    else:
        name, config = f"unavailable-{role}", {"recorded_value": raw}
    if config.get("prob") == "1/n":
        config["prob"] = 1.0 / max(1, n_var)
    if role == "selection" and name == "tournament" and "size" not in config:
        config["size"] = 2
    stable_name = _OPERATOR_ALIASES.get(name, _slug(name))
    in_vamos = name in _OPERATOR_ALIASES
    # Another program has the operators of VAMOS alone, and not one that replaces them in this one.
    replaced = in_vamos and runs_program_operator(algorithm, role, name, encoding)
    component = _component("operator", f"vamos.operator:{stable_name}@1", config, built_in=in_vamos and not replaced)
    if replaced:
        component["resolution"].update(reason=REPLACED_OPERATOR, name=name)
    return component


def _inactive_operator(role: str, reason: str) -> dict[str, Any]:
    descriptor = _component("operator", f"vamos.operator:none-{role}@1", {}, built_in=True)
    descriptor["resolution"] = {"contract_version": 1, "active": False, "reason": reason}
    return descriptor


def _kernel_component(engine: str) -> dict[str, Any]:
    try:
        version = importlib_metadata.version(engine)  # Each built-in backend is named after its distribution.
    except importlib_metadata.PackageNotFoundError:
        version = None
    descriptor = _component(
        "kernel_backend",
        f"vamos.kernel:{_slug(engine)}@1",
        {},
        built_in=engine in BUILT_IN_BACKENDS,
    )
    descriptor["resolution"] = {"name": engine, "version": version, "capabilities": []}
    return descriptor


def _evaluation_component(value: object) -> dict[str, Any]:
    config: dict[str, Any]
    if value is None:
        name, config, built_in = "serial", {"ordered": True, "workers": 1}, True
    elif isinstance(value, str):
        name, config, built_in = value.lower(), {}, value.lower() in {"serial", "multiprocessing", "dask"}
    else:
        name = value.__class__.__name__
        config = {"configuration": "unavailable"}
        built_in = value.__class__.__module__.startswith("vamos.")
    return _component("evaluation_backend", f"vamos.evaluation:{_slug(name)}@1", config, built_in=built_in)


def _termination_component(termination: tuple[str, object]) -> dict[str, Any]:
    name, raw_value = termination
    config: dict[str, Any]
    if name == "max_evaluations":
        config = {"max_evaluations": raw_value, "hard_max_evaluations": raw_value}
    elif name == "max_time":
        seconds, cap = parse_time_limit(raw_value)
        config = {"seconds": seconds, "max_evaluations": cap}
    elif name == "any":
        config = normalize_any(raw_value)
    elif isinstance(raw_value, Mapping):
        config = dict(raw_value)
    else:
        config = {"value": raw_value}
    return _component("termination", f"vamos.termination:{_slug(name)}@1", config, built_in=True)


def _problem_component(inputs: RunSpecInputs, config: Mapping[str, Any]) -> dict[str, Any]:
    if inputs.problem_built_in:
        return _component("problem", f"vamos.problem:{_slug(inputs.problem_label)}@1", config, built_in=True)
    # User code: identified by where it lives, never by its free name, which may match a registry key.
    module, qualified_name = inputs.problem_code or ("unknown", "unknown")
    return {
        "kind": "problem",
        "component_id": f"custom.problem:{_slug(f'{module}.{qualified_name}')}",
        "provider": {"type": "custom_python", "distribution": None},
        "config": dict(config),
        "resolution": {
            "contract_version": 1,
            "module": module,
            "qualified_name": qualified_name,
            "label": inputs.problem_label,
        },
    }


def _component(kind: str, component_id: str, config: Mapping[str, Any], *, built_in: bool) -> dict[str, Any]:
    return {
        "kind": kind,
        "component_id": component_id,
        "provider": {
            "type": "built_in" if built_in else "unavailable",
            "distribution": "vamos-optimization" if built_in else None,
        },
        "config": dict(config),
        "resolution": {"contract_version": 1},
    }


def _optional_int(value: object) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _is_deterministic(engine: str, evaluation: object) -> bool:
    return engine in BUILT_IN_BACKENDS and (evaluation is None or evaluation == "serial")


def _slug(value: str) -> str:
    return re.sub(r"[^a-z0-9._-]+", "-", value.strip().lower()).strip("-") or "unavailable"


def _configuration_value(value: object) -> Any:
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, numbers.Integral):
        return int(value)
    if isinstance(value, float):
        return value if math.isfinite(value) else {"unavailable_reason": "non_finite_configuration_number"}
    if isinstance(value, numbers.Real):
        parsed = float(value)
        return parsed if math.isfinite(parsed) else {"unavailable_reason": "non_finite_configuration_number"}
    if isinstance(value, Mapping):
        return {str(key): _configuration_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_configuration_value(item) for item in value]
    if callable(value):
        return {
            "unavailable_reason": "executable_configuration_not_serialized",
            "module": getattr(value, "__module__", None),
            "qualified_name": getattr(value, "__qualname__", None),
        }
    return {
        "unavailable_reason": "configuration_value_not_json_serializable",
        "type": f"{value.__class__.__module__}.{value.__class__.__qualname__}",
    }


def _contains_executable(value: object) -> bool:
    if callable(value):
        return True
    if isinstance(value, Mapping):
        return any(_contains_executable(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return any(_contains_executable(item) for item in value)
    return False


__all__ = ["RunSpecInputs", "build_run_specs", "custom_problem_code", "is_registry_problem"]
