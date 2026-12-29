"""Deterministic, execution-free StudySpec resolution."""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import product
from typing import Any, cast

from vamos.engine.algorithm.catalog import (
    ENABLED_ALGORITHMS,
    INTERNAL_POPULATION_STARTS,
    POPULATION_FREE_ALGORITHMS,
    WEIGHT_VECTOR_POPULATIONS,
    encoding_violation,
    initial_evaluations,
    limit_violation,
    other_algorithm_suggestion,
    quick_population,
)
from vamos.engine.algorithm.components.weight_vectors import bind_default_weights, bind_vector_file
from vamos.engine.algorithm.config.base import ReferenceDirectionPopulationError
from vamos.engine.algorithm.config.ctaea import ctaea_weight_source
from vamos.experiment.artifacts.component_support import unavailable_in_a_study
from vamos.experiment.artifacts.models import deep_freeze, deep_thaw
from vamos.experiment.artifacts.resolved_reconstruction import is_reconstructable_evaluation_backend
from vamos.experiment.artifacts.specs import RunSpecInputs, build_run_specs, is_registry_problem
from vamos.experiment.auto import _compute_max_evaluations, _compute_pop_size, _resolve_problem, _select_algorithm
from vamos.experiment.optimize import _build_algorithm_config
from vamos.experiment.runtime.catalog import resolve_engine_details
from vamos.foundation.encoding import normalize_encoding

from .contender_planning import grammar_configuration, refuse_name_of_another_algorithm, validate_contenders
from .contenders import Contender, contenders
from .documents import plan_document
from .errors import DuplicateStudyTaskError, InvalidStudySpecError, StudyError, UnresolvedStudyTaskError
from .identity import compute_plan_id, compute_task_digest, compute_task_id
from .indicators import resolve_indicator_policy
from .matrix import ProblemSetting, problem_settings, reject_duplicate_labels
from .models import PlanTask, ResolvedStudyPlan, StudySpec
from .reference_planning import validate_nsgaiii_reference_directions, validate_rvea_reference_directions, validate_weight_vector_method


@dataclass(frozen=True, slots=True)
class _Candidate:
    index: int
    setting: ProblemSetting
    contender: Contender
    seed: int

    @property
    def problem(self) -> str:
        return self.setting.problem

    @property
    def algorithm(self) -> str:
        """The requested algorithm: a built-in's name, or ``auto`` in the list form."""
        return self.contender.algorithm


def resolve_spec(spec: StudySpec) -> ResolvedStudyPlan:
    """Resolve every matrix candidate and freeze one immutable sorted plan."""
    _reject_negative_seeds(spec.seeds)
    validate_contenders(spec)
    _reject_unused_inputs(spec)
    settings = problem_settings(spec)
    # plan_index numbers the problem-algorithm-seed product; matrix.matrix_cell reads it back.
    candidates = (
        _Candidate(index, setting, contender, seed)
        for index, (setting, contender, seed) in enumerate(product(settings, contenders(spec), spec.seeds))
    )
    tasks = tuple(_resolve_candidate(spec, candidate) for candidate in candidates)
    _reject_duplicates(tasks)
    reject_duplicate_labels(settings)
    sorted_tasks = tuple(sorted(tasks, key=lambda task: task.task_id))
    plan_id = compute_plan_id(task.task_id for task in sorted_tasks)
    indicators = resolve_indicator_policy(spec, sorted_tasks)
    provisional = ResolvedStudyPlan(plan_id=plan_id, tasks=sorted_tasks, document_sha256="", indicators=indicators)
    return ResolvedStudyPlan(plan_id, sorted_tasks, str(plan_document(provisional)["integrity"]["document_sha256"]), indicators)


def _reject_unused_inputs(spec: StudySpec) -> None:
    # Validated when planning, so that studies published before this check still load.
    # An empty matrix (for example seeds=[]) stays a valid, ready zero-task plan (PL-002, SA-002).
    if isinstance(spec.algorithms, Mapping):
        return  # Named contenders carry their own configurations; validate_contenders refuses algorithm_configs.
    usable = set(spec.algorithms) | (set(ENABLED_ALGORITHMS) if "auto" in spec.algorithms else set())
    unused = sorted(str(key) for key in (spec.algorithm_configs or {}) if key not in usable)
    if unused:
        raise InvalidStudySpecError(
            operation="resolve study plan",
            reason="INVALID_STUDY_SPEC",
            field=f"algorithm_configs.{unused[0]}",
            expected=f"a configuration for one of the study algorithms {sorted(spec.algorithms)}",
            actual=unused,
            action="Key algorithm_configs by the algorithm names of the study (case matters); no study directory was published.",
        )


def _reject_negative_seeds(seeds: Sequence[int]) -> None:
    # Validated here rather than in StudySpec so that studies published before this
    # check still load; their negative-seed tasks could never run.
    for index, seed in enumerate(seeds):
        if seed < 0:
            raise InvalidStudySpecError(
                operation="resolve study plan",
                reason="INVALID_STUDY_SPEC",
                field=f"seeds[{index}]",
                expected="non-negative integer seed",
                actual=seed,
                action="Use seeds >= 0; no study directory was published.",
            )


def _resolve_candidate(spec: StudySpec, candidate: _Candidate) -> PlanTask:
    try:
        setting = candidate.setting
        problem = _resolve_problem(
            candidate.problem,
            n_var=setting.n_var,
            n_obj=setting.n_obj,
            problem_kwargs=deep_thaw(setting.problem_kwargs),
        )
        n_var = int(problem.n_var)
        n_obj = int(problem.n_obj)
        encoding = normalize_encoding(getattr(problem, "encoding", "real"))
        refuse_name_of_another_algorithm(candidate.contender, n_obj=n_obj, encoding=encoding)
        algorithm = _select_algorithm(n_obj, encoding) if candidate.algorithm == "auto" else candidate.algorithm
        _reject_outside_limits(algorithm, candidate, n_obj=n_obj)
        _reject_unsupported_encoding(algorithm, candidate, encoding=encoding, mixed_spec=getattr(problem, "mixed_spec", None))
        population_size = spec.pop_size or _compute_pop_size(n_var, n_obj)
        population_source = "explicit" if spec.pop_size is not None else "auto"
        budget = spec.max_evaluations or _compute_max_evaluations(n_var, n_obj)
        engine, engine_source = resolve_engine_details(spec.engine, algorithm=algorithm)
        try:
            config, overrides = _resolved_algorithm_config(spec, candidate, algorithm, population_size, n_var, n_obj, encoding)
        except ReferenceDirectionPopulationError as exc:
            raise UnresolvedStudyTaskError(
                operation="resolve study plan",
                reason="REFERENCE_DIRECTION_POPULATION_MISMATCH",
                field=f"$.matrix[{candidate.index}].pop_size",
                expected=f"a population that a complete reference-direction lattice or the Riesz s-energy set fits for n_obj={n_obj}",
                actual=population_size,
                action=exc.message,
            ) from exc
        resolved_population_size = _validate_execution_shape(
            algorithm=algorithm,
            config=config,
            budget=budget,
            n_obj=n_obj,
            candidate=candidate,
        )
        requested, resolved = build_run_specs(
            RunSpecInputs(
                problem_built_in=is_registry_problem(candidate.problem, problem, candidate.problem),
                problem_label=candidate.problem,
                problem_kwargs=deep_thaw(setting.problem_kwargs),
                n_var_requested=setting.n_var,
                n_obj_requested=setting.n_obj,
                n_var=n_var,
                n_obj=n_obj,
                encoding=encoding,
                algorithm_requested=candidate.algorithm,
                algorithm=algorithm,
                algorithm_config=config,
                algorithm_config_explicit=bool(overrides),
                max_evaluations_requested=spec.max_evaluations,
                termination=("max_evaluations", budget),
                pop_size_requested=spec.pop_size,
                resolved_pop_size=resolved_population_size,
                engine_requested=spec.engine,
                engine=engine,
                eval_strategy=spec.eval_strategy,
                seed_requested=candidate.seed,
                seed=candidate.seed,
                default_sources={
                    "algorithm": "auto" if candidate.algorithm == "auto" else "explicit",
                    **({} if algorithm.lower() in POPULATION_FREE_ALGORITHMS else {"pop_size": population_source}),
                    "max_evaluations": "explicit" if spec.max_evaluations is not None else "auto",
                    "engine": engine_source,
                    "algorithm_config": "explicit" if overrides else "auto",
                },
            )
        )
        _validate_resolved_components(resolved, candidate=candidate)
    except StudyError:
        raise
    except Exception as exc:
        raise UnresolvedStudyTaskError(
            operation="resolve study plan",
            reason="UNRESOLVED_TASK",
            field=f"$.matrix[{candidate.index}]",
            expected="supported problem, algorithm, backend, and complete JSON configuration",
            actual={
                "problem": candidate.problem,
                "algorithm": candidate.algorithm,
                "seed": candidate.seed,
                "error": type(exc).__name__,
            },
            action="Correct this matrix candidate; no study directory was published.",
        ) from exc
    task_id = compute_task_id(resolved)
    digest = compute_task_digest(resolved)
    return PlanTask(
        plan_index=candidate.index,
        requested_run=deep_freeze(requested),
        resolved_run_spec=deep_freeze(resolved),
        task_id=task_id,
        task_spec_sha256=digest,
    )


def _resolved_algorithm_config(
    spec: StudySpec,
    candidate: _Candidate,
    algorithm: str,
    population_size: int,
    n_var: int,
    n_obj: int,
    encoding: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """The task's resolved configuration and the explicit values it applies over the default one."""
    contender = candidate.contender
    overrides = _algorithm_overrides(spec, contender, algorithm) if contender.space is None else {}
    # Without a study population, MOEA/D, NSGA-III and RVEA size it from their vectors, L-SHADE from the variables, and PPS
    # takes the largest with weights.
    config_pop_size = population_size if spec.pop_size is not None else quick_population(algorithm, population_size, n_obj)
    if contender.space is not None:
        # A parameter space's configuration completed with the task's population, as when tuning (VAMOS 1.6.0).
        # Without a study population, the space's configuration takes the quick default VAMOS computes for the problem.
        target = config_pop_size if config_pop_size is not None else population_size
        overrides = grammar_configuration(contender, pop_size=target, n_obj=n_obj, encoding=encoding, index=candidate.index)
    # A per-algorithm population, given or resolved by a parameter space's configuration (RVEA's lattice under the
    # study's population), replaces the shared one before the default derives its lattice from it.
    override_pop_size = overrides.get("pop_size")
    if isinstance(override_pop_size, int) and not isinstance(override_pop_size, bool):
        config_pop_size = override_pop_size
    # VAMOS 1.5.0: RVEA's reference_vectors set its vectors, so its default does not derive a
    # lattice from the population, which then need not be a lattice; the planning checks below compare them.
    own_vectors = algorithm.lower() == "rvea" and overrides.get("reference_vectors") is not None
    built = _build_algorithm_config(
        algorithm,
        pop_size=None if own_vectors else config_pop_size,
        n_var=n_var,
        n_obj=n_obj,
        encoding=encoding,
    )
    config = dict(built.to_dict())
    if own_vectors and config_pop_size is not None:
        config["pop_size"] = config_pop_size
    if algorithm.lower() == "rvea" and overrides.get("n_partitions") is not None and "reference_vectors" not in overrides:
        # VAMOS 1.6.0: an explicit n_partitions chooses the lattice. The Riesz s-energy set that the
        # default takes for a population without a lattice gives way to it, so the checks below compare that
        # lattice with the population, and one that does not fit fails as in VAMOS 1.5.3.
        config.pop("reference_vectors", None)
    # A field that to_dict() leaves out at its default is still a field.
    known = set(config) | _config_fields(built)
    unknown = sorted(set(overrides) - known)
    if unknown:
        raise UnresolvedStudyTaskError(
            operation="resolve study plan",
            reason="UNRESOLVED_TASK",
            field=f"$.algorithms.{contender.name}.config" if isinstance(spec.algorithms, Mapping) else f"$.algorithm_configs.{algorithm}",
            expected=f"known configuration fields: {sorted(config)}",
            actual={"unknown": unknown},
            action="Remove unknown algorithm configuration fields; no study directory was published.",
        )
    config.update(overrides)
    pop_size = config.get("pop_size")
    # C-TAEA (VAMOS 1.5.3) reads its weight file with any number of objectives, MOEA/D and PPS with three or
    # more. A configuration without weight_vectors (C-TAEA's default leaves the field out) keeps its task id.
    reads_weight_file = (algorithm.lower() in {"moead", "pps"} and n_obj > 2) or algorithm.lower() == "ctaea"
    if reads_weight_file and isinstance(pop_size, int) and config.get("weight_vectors") is not None:
        # VAMOS 1.5.0: a weight file that exists is bound to its digest, which the run checks (PPS: VAMOS 1.5.3).
        config["weight_vectors"] = bind_vector_file(config.get("weight_vectors"), n_obj, pop_size)
    weights = config.get("weight_vectors")
    if algorithm.lower() in {"moead", "pps"} and isinstance(pop_size, int):
        # VAMOS 1.6.0: the task names the Riesz s-energy set that a population without a lattice runs.
        # pop_size is the task's own, after a contender's configuration, so each contender gets the set of its population.
        if (bound := bind_default_weights(weights, n_obj, pop_size)) is not weights:
            config["weight_vectors"] = bound
    return config, overrides


def _config_fields(config: object) -> set[str]:
    """The fields of a configuration dataclass, or none for another configuration."""
    try:
        return {field.name for field in dataclasses.fields(cast(Any, config))}
    except TypeError:
        return set()


def _algorithm_overrides(spec: StudySpec, contender: Contender, resolved: str) -> dict[str, Any]:
    requested = contender.algorithm
    configs = spec.algorithm_configs or {}
    # A named contender gives its own configuration; a name of the list form takes algorithm_configs'.
    raw: object = (contender.config or {}) if isinstance(spec.algorithms, Mapping) else configs.get(requested, configs.get(resolved, {}))
    if not isinstance(raw, Mapping):
        raise UnresolvedStudyTaskError(
            operation="resolve study plan",
            reason="UNRESOLVED_TASK",
            field=f"$.algorithm_configs.{requested}",
            expected="JSON object",
            actual=type(raw).__name__,
            action="Use an object keyed by supported algorithm configuration fields.",
        )
    thawed = deep_thaw(raw)
    if not isinstance(thawed, dict):
        raise AssertionError("algorithm override is not an object")
    if resolved.lower() == "ctaea" and "weight_vectors" in thawed:
        # VAMOS 1.5.3: C-TAEA's weight_vectors as CTAEAConfig holds them, since execution rebuilds the task's
        # configuration with it. A path becomes a mapping, which _resolved_algorithm_config binds to its file and digest, and
        # a source that names no vectors (None, {}) is the field left out, so the task is the one without it.
        source = ctaea_weight_source(thawed["weight_vectors"])
        if source is None:
            del thawed["weight_vectors"]
        else:
            thawed["weight_vectors"] = source
    if resolved.lower() == "ctaea" and thawed.get("normalize") is False:
        # CTAEAConfig.to_dict() has the field only when it is true, so False is the task without it.
        del thawed["normalize"]
    return thawed


def _validate_execution_shape(
    *,
    algorithm: str,
    config: Mapping[str, Any],
    budget: int,
    n_obj: int,
    candidate: _Candidate,
) -> int:
    # An algorithm without a population starts from one solution, whatever the population of the others.
    population = 1 if algorithm.lower() in POPULATION_FREE_ALGORITHMS else config.get("pop_size")
    if isinstance(population, bool) or not isinstance(population, int) or population < 1:
        raise UnresolvedStudyTaskError(
            operation="resolve study plan",
            reason="INVALID_POPULATION_SIZE",
            field=f"$.matrix[{candidate.index}].pop_size",
            expected="positive resolved initial population size",
            actual=population,
            action="Correct the population configuration; no study directory was published.",
        )
    _reject_outside_limits(algorithm, candidate, pop_size=population, selection=config.get("selection"))
    initial = initial_evaluations(
        algorithm,
        population,
        n_obj=n_obj,
        weight_vectors=config.get("weight_vectors"),
        internal_population_size=config.get("internal_population_size"),
        occupancy=config.get("occupancy"),
    )
    if budget < initial:
        if algorithm.lower() in WEIGHT_VECTOR_POPULATIONS:
            expected = (
                f"integer >= the {initial} evaluations of the initial population of {algorithm}, one per weight vector "
                f"generated from pop_size={population} for {n_obj} objectives"
            )
        elif algorithm.lower() in INTERNAL_POPULATION_STARTS:
            expected = f"integer >= the {initial} evaluations of the initial internal population of {algorithm}"
        elif initial == population:
            expected = f"integer >= resolved initial population size ({population})"
        elif initial < population:
            expected = f"integer >= the {initial} evaluations of the initial population of {algorithm}"
        else:
            expected = f"integer >= the {initial} evaluations of the initial populations of {algorithm} ({population} individuals each)"
        raise UnresolvedStudyTaskError(
            operation="resolve study plan",
            reason="INVALID_EVALUATION_BUDGET",
            field=f"$.matrix[{candidate.index}].max_evaluations",
            expected=expected,
            actual=budget,
            action="Increase max_evaluations or reduce the population; no study directory was published.",
        )
    if algorithm.lower() == "nsgaiii":
        validate_nsgaiii_reference_directions(config, population=population, n_obj=n_obj, index=candidate.index)
    if algorithm.lower() == "rvea":
        validate_rvea_reference_directions(config, population=population, n_obj=n_obj, index=candidate.index)
    if algorithm.lower() in {"moead", "pps"}:
        validate_weight_vector_method(config, population=population, n_obj=n_obj, index=candidate.index)
    return population


def _reject_outside_limits(
    algorithm: str, candidate: _Candidate, *, pop_size: int | None = None, n_obj: int | None = None, selection: object = None
) -> None:
    violation = limit_violation(algorithm, pop_size=pop_size, n_obj=n_obj, selection=selection)
    if violation is None:
        return
    objective = violation.field == "n_obj"
    raise UnresolvedStudyTaskError(
        operation="resolve study plan",
        reason="UNSUPPORTED_OBJECTIVE_COUNT" if objective else "INVALID_POPULATION_SIZE",
        field=f"$.matrix[{candidate.index}].{'algorithm' if objective else 'pop_size'}",
        expected=f"{violation.field} {'>=' if violation.bound == 'minimum' else '<='} {violation.limit} for {algorithm}",
        actual=violation.actual,
        action=f"{violation.message} Choose another algorithm or problem; no study directory was published."
        if objective
        else f"{violation.message} Increase the population; no study directory was published.",
    )


def _reject_unsupported_encoding(algorithm: str, candidate: _Candidate, *, encoding: str, mixed_spec: object) -> None:
    violation = encoding_violation(algorithm, encoding, mixed_spec)
    if violation is not None:
        raise UnresolvedStudyTaskError(
            operation="resolve study plan",
            reason="UNSUPPORTED_ENCODING",
            field=f"$.matrix[{candidate.index}].algorithm",
            expected=f"an algorithm that runs {candidate.problem}, whose encoding is {encoding}",
            actual=algorithm,
            action=f"{violation} {other_algorithm_suggestion(algorithm)} No study directory was published.",
        )


def _validate_resolved_components(resolved: Mapping[str, Any], *, candidate: _Candidate) -> None:
    component_fields: list[tuple[str, object]] = [
        ("problem", resolved.get("problem")),
        ("algorithm", resolved.get("algorithm")),
        ("termination", resolved.get("termination")),
    ]
    operators = resolved.get("operators")
    if isinstance(operators, Mapping):
        component_fields.extend((f"operators.{name}", value) for name, value in operators.items())
    backends = resolved.get("backend")
    if isinstance(backends, Mapping):
        component_fields.extend((f"backend.{name}", value) for name, value in backends.items())
    for field, raw in component_fields:
        if not isinstance(raw, Mapping):
            raise AssertionError(f"canonical run resolver omitted {field}")
        provider = raw.get("provider")
        if not isinstance(provider, Mapping) or provider.get("type") != "built_in":
            raise UnresolvedStudyTaskError(
                operation="resolve study plan",
                reason="UNAVAILABLE_COMPONENT",
                field=f"$.matrix[{candidate.index}].{field}",
                expected="supported built-in component",
                **unavailable_in_a_study(field.removeprefix("operators."), raw),
            )
    if isinstance(backends, Mapping):
        _validate_resolved_backends(backends, candidate=candidate)


def _validate_resolved_backends(backends: Mapping[str, object], *, candidate: _Candidate) -> None:
    kernel = backends.get("kernel")
    if isinstance(kernel, Mapping):
        resolution = kernel.get("resolution")
        if not isinstance(resolution, Mapping) or resolution.get("version") is None:
            raise UnresolvedStudyTaskError(
                operation="resolve study plan",
                reason="BACKEND_UNAVAILABLE",
                field=f"$.matrix[{candidate.index}].backend.kernel",
                expected="installed supported kernel backend",
                actual=kernel.get("component_id"),
                action="Install the requested backend dependency or choose an available built-in backend.",
            )
    evaluation = backends.get("evaluation")
    if isinstance(evaluation, Mapping) and not is_reconstructable_evaluation_backend(evaluation):
        raise UnresolvedStudyTaskError(
            operation="resolve study plan",
            reason="UNSUPPORTED_EVALUATION_BACKEND",
            field=f"$.matrix[{candidate.index}].backend.evaluation",
            expected="serial evaluation, the only backend Study.run() executes",
            actual=evaluation.get("component_id"),
            action="Use eval_strategy='serial' in the StudySpec; run multiprocessing or Dask evaluation with vamos.optimize().",
        )


def _reject_duplicates(tasks: tuple[PlanTask, ...]) -> None:
    seen: set[str] = set()
    for task in tasks:
        if task.task_id in seen:
            raise DuplicateStudyTaskError(
                operation="resolve study plan",
                reason="DUPLICATE_CANONICAL_TASK",
                entity_id=task.task_id,
                expected="one matrix candidate per scientific task",
                actual="duplicate resolved run specification",
                action="Remove duplicate matrix values; no study directory was published.",
            )
        seen.add(task.task_id)


__all__ = ["resolve_spec"]
