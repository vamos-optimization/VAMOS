"""Data-only built-in component reconstructability assessment."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from vamos.foundation.problem.registry import get_problem_specs

from .models import RunManifest
from .reports import ComponentStatus, VerificationReason

BUILT_IN_ALGORITHMS = (
    "agemoea",
    "ccmo",
    "cmoeams",
    "ctaea",
    "de",
    "gde3",
    "ibea",
    "ils",
    "sa",
    "vns",
    "tabu",
    "cmaes",
    "pso",
    "ga",
    "cro",
    "crosl",
    "lshade",
    "moead",
    "nsgaii",
    "nsgaiii",
    "paes",
    "pesa2",
    "pps",
    "rvea",
    "shade",
    "smpso",
    "smsemoa",
    "spea2",
    "top",
)
BUILT_IN_BACKENDS = ("numpy", "numba", "moocore")
# Recorded names of the operators. Development after 1.6.0: every operator of VAMOS except the ones that need something of the
# caller, the `custom` initializer (a function) and the `gradient` repair (functions). VAMOS 1.6.0 and earlier: the default operators only.
BUILT_IN_OPERATORS = (
    *("aex", "arithmetic", "bitflip", "blx_alpha", "blx_alpha_beta", "boltzmann", "boundary", "cauchy", "clip", "creep"),
    *("cycle", "differential_evolution", "displacement", "edge", "fuzzy", "gaussian", "halton", "hux", "insert", "inversion"),
    *("laplace", "levy_flight", "lhs", "linked_polynomial", "midpoint", "mixed", "neighborhood", "non_uniform", "obl"),
    *("one_point", "order", "pcx", "pmx", "polynomial", "position", "power_law", "random", "ranking", "reflect", "reset"),
    *("round", "sbx", "scatter", "scramble", "segment_inversion", "simplex", "sobol", "sus", "swap", "tournament", "two_opt"),
    *("two_point", "undx", "uniform", "uniform_reset", "whole_arithmetic", "wrap"),
)
# The other configuration names of those operators.
OPERATOR_SYNONYMS = {
    "1point": "one_point",
    "2point": "two_point",
    "alternating_edges": "aex",
    "bit_flip": "bitflip",
    "blend": "arithmetic",
    "clamp": "clip",
    "cx": "cycle",
    "de": "differential_evolution",
    "edge_recombination": "edge",
    "erx": "edge",
    "midpoint_base": "midpoint",
    "opposition": "obl",
    "ox": "order",
    "oxd": "order",
    "pm": "polynomial",
    "pos": "position",
    "position_based": "position",
    "random_reset": "reset",
    "resample": "random",
    "scatter_search": "scatter",
    "single_point": "one_point",
    "spx": "one_point",
    "wrapping": "wrap",
}
# With the names that earlier versions recorded, the repair that replay cannot build and the names of SMPSO for no repair.
_OPERATORS_OF_VAMOS = (*BUILT_IN_OPERATORS, *OPERATOR_SYNONYMS, "gradient", "none", "off", "disabled")
# ``resolution.reason`` of an operator that a program registered with a name of VAMOS, which is in ``resolution.name``.
REPLACED_OPERATOR = "replaced_by_program"
BUILT_IN_TERMINATIONS = ("max_evaluations", "n_gen", "hv", "any")
WALL_CLOCK_TERMINATION = (
    "The run has a wall-clock time limit, which stops it after a number of evaluations that depends on the machine and its "
    "load, so it cannot be replayed exactly."
)

# What can end a run before its termination criterion does: a live callback, or ``stopping.hv_convergence``.
EARLY_STOP_REASONS = ("callback", "hv_convergence")
EARLY_STOP = (
    "A callback or the stopping.hv_convergence block ended the run before its termination criterion. "
    "The resolved configuration does not hold that stop, so a replay would use the whole budget."
)


def early_stop_reason(reason: object, outcome: Mapping[str, Any], resolved: Mapping[str, Any]) -> str | None:
    """``reason`` when it ended the run before its termination criterion did, else ``None``.

    ``outcome`` has the ``evaluations`` of the run and, with an ``("hv", ...)`` termination, ``hv_reached``.
    """
    if reason not in EARLY_STOP_REASONS:
        return None
    # A stop where the criterion ends the run too changes nothing: a replay stops at the same point.
    budget, evaluations = _evaluation_budget(resolved), outcome.get("evaluations")
    spent = budget is not None and isinstance(evaluations, int) and evaluations >= budget
    return None if spent or outcome.get("hv_reached") is True else str(reason)


def _evaluation_budget(resolved: Mapping[str, Any]) -> float | None:
    """The evaluations that the termination allows; ``n_gen`` counts generations of the population size.

    Of the criteria of an ``any`` termination, the smallest budget is the one that ends the run.
    """
    termination, population = resolved.get("termination"), resolved.get("population")
    config = termination.get("config") if isinstance(termination, Mapping) else None
    if not isinstance(config, Mapping):
        return None
    nested = [config[name].get("max_evaluations") for name in ("hv", "max_time") if isinstance(config.get(name), Mapping)]
    budgets: list[float] = [budget for budget in (config.get("max_evaluations"), *nested) if isinstance(budget, int)]
    generations = config.get("value", config.get("n_gen"))
    size = population.get("initial_size") if isinstance(population, Mapping) else None
    if isinstance(generations, (int, float)) and isinstance(size, int):
        budgets.append(generations * size)
    return min(budgets, default=None)


def recorded_early_stop(manifest: RunManifest) -> str | None:
    """The early stop of a saved run; VAMOS 1.6.0 and earlier recorded ``hv_convergence`` in the metrics alone."""
    outcome = manifest.get("outcome")
    if not isinstance(outcome, Mapping):
        return None
    reason, metrics = outcome.get("termination_reason"), outcome.get("metrics")
    if reason not in EARLY_STOP_REASONS and isinstance(metrics, Mapping):
        reason = metrics.get("termination")
    return early_stop_reason(reason, {"evaluations": outcome.get("evaluations")}, manifest.resolved_spec)


def is_time_limited(resolved: Mapping[str, Any]) -> bool:
    """Whether a resolved spec's termination is, or an ``any`` one includes, the ``max_time`` wall-clock limit."""
    termination = resolved.get("termination")
    if not isinstance(termination, Mapping):
        return False
    name = _stable_component_name(termination.get("component_id"), "vamos.termination")
    config = termination.get("config")
    return name == "max_time" or (name == "any" and isinstance(config, Mapping) and "max_time" in config)


def component_reconstructability(manifest: RunManifest) -> tuple[ComponentStatus, tuple[VerificationReason, ...]]:
    """Assess identifiers/providers without resolving or instantiating components."""
    return resolved_component_reconstructability(manifest.resolved_spec)


def resolved_component_reconstructability(
    resolved: Mapping[str, Any],
) -> tuple[ComponentStatus, tuple[VerificationReason, ...]]:
    """Assess a persisted resolved spec without requiring a RunManifest."""
    checks = (
        _check_descriptor(resolved.get("problem"), "problem", "vamos.problem", frozenset(get_problem_specs())),
        _check_descriptor(resolved.get("algorithm"), "algorithm", "vamos.algorithm", BUILT_IN_ALGORITHMS),
        _check_backend(resolved.get("backend")),
        _check_termination(resolved),
        _check_operators(resolved.get("operators")),
    )
    reasons = tuple(reason for group in checks for reason in group)
    unavailable_field = _unavailable_field(resolved)
    if unavailable_field is not None:
        reasons = (
            *reasons,
            _reason(
                "unavailable_configuration", unavailable_field, "Executable or unavailable configuration data cannot be reconstructed."
            ),
        )
    if not reasons:
        return "reconstructable", ()
    status: ComponentStatus = "manual" if any(reason.code == "custom_provider" for reason in reasons) else "unavailable"
    return status, reasons


def _check_descriptor(
    value: object, field: str, namespace: str, supported: tuple[str, ...] | frozenset[str]
) -> tuple[VerificationReason, ...]:
    if not isinstance(value, Mapping):
        return (_reason("missing_component", f"$.resolved_spec.{field}", "The component descriptor is missing."),)
    provider_reason = _provider_reason(value, field)
    if provider_reason is not None:
        return (provider_reason,)
    name = _stable_component_name(value.get("component_id"), namespace)
    if name is None or name not in supported:
        return (
            _reason(
                "unsupported_component",
                f"$.resolved_spec.{field}.component_id",
                f"The built-in component ID is not supported: {value.get('component_id')!r}.",
            ),
        )
    return ()


def _check_termination(resolved: Mapping[str, Any]) -> tuple[VerificationReason, ...]:
    if is_time_limited(resolved):
        return (
            VerificationReason(
                code="wall_clock_termination",
                field="$.resolved_spec.termination",
                message=WALL_CLOCK_TERMINATION,
                action="Run ('max_evaluations', n) with outcome.evaluations for a comparable run with the same budget.",
            ),
        )
    return _check_descriptor(resolved.get("termination"), "termination", "vamos.termination", BUILT_IN_TERMINATIONS)


def _check_backend(value: object) -> tuple[VerificationReason, ...]:
    if not isinstance(value, Mapping):
        return (_reason("missing_component", "$.resolved_spec.backend", "The backend descriptor is missing."),)
    kernel = _check_descriptor(value.get("kernel"), "backend.kernel", "vamos.kernel", BUILT_IN_BACKENDS)
    evaluation = _check_descriptor(value.get("evaluation"), "backend.evaluation", "vamos.evaluation", frozenset({"serial"}))
    return (*kernel, *evaluation)


def _check_operators(value: object) -> tuple[VerificationReason, ...]:
    if not isinstance(value, Mapping):
        return (_reason("missing_component", "$.resolved_spec.operators", "The operator map is missing."),)
    reasons: list[VerificationReason] = []
    for role, descriptor in value.items():
        field = f"operators.{role}"
        if not isinstance(descriptor, Mapping):
            reasons.append(_reason("missing_component", f"$.resolved_spec.{field}", "The operator descriptor is malformed."))
            continue
        resolution = descriptor.get("resolution")
        if isinstance(resolution, Mapping) and resolution.get("active") is False:
            continue
        found = _check_descriptor(descriptor, field, "vamos.operator", BUILT_IN_OPERATORS)
        registered = operator_of_a_program(role, descriptor)
        if found and registered is not None:
            found = (_not_replayed(role, *registered, found[0]),)
        reasons.extend(found)
    return tuple(reasons)


def operator_of_a_program(role: str, descriptor: Mapping[str, Any]) -> tuple[str, bool] | None:
    """The name of a recorded operator that a program registered, and whether it replaced one of VAMOS; ``None`` for another."""
    provider = descriptor.get("provider")
    if role not in ("crossover", "mutation", "repair") or (isinstance(provider, Mapping) and provider.get("type") == "built_in"):
        return None
    resolution = descriptor.get("resolution")
    if isinstance(resolution, Mapping) and resolution.get("reason") == REPLACED_OPERATOR:
        return str(resolution.get("name")), True
    name = _stable_component_name(descriptor.get("component_id"), "vamos.operator")
    return None if name is None or name in _OPERATORS_OF_VAMOS else (name, False)


def replaced_operator_action(role: str, name: str) -> str:
    """What to do in a program that replaced an operator of VAMOS, where VAMOS needs its own."""
    return (
        f"This program replaced the {role} '{name}' of VAMOS. Register that operator with another name, or do this in a program "
        "that does not replace it."
    )


def unavailable_in_a_study(role: str, descriptor: Mapping[str, Any]) -> dict[str, Any]:
    """The ``actual`` and the ``action`` of the error for a component that a study cannot run."""
    registered = operator_of_a_program(role, descriptor)
    if registered is None:
        action = "Choose a supported built-in component; planning never discovers or imports plugins."
        return {"actual": descriptor.get("component_id"), "action": action}
    name, replaced = registered
    instead = "Choose one of them, or call optimize() for each problem and seed."
    return {
        "actual": f"the {role} '{name}' that this program registered",
        "action": f"A study runs only the operators of VAMOS. {replaced_operator_action(role, name) if replaced else instead}",
    }


def _not_replayed(role: str, name: str, replaced: bool, reason: VerificationReason) -> VerificationReason:
    """The reason for an operator that a program registered: only that program can repeat the run."""
    if replaced:
        message = f"The program that saved the run had replaced the {role} '{name}' of VAMOS."
        action = f"{message} Replace it"
    else:
        message = f"The {role} '{name}' is not an operator of VAMOS: the program that saved the run registered it."
        action = f"Register the {role} '{name}'"
    return VerificationReason(
        code=reason.code,
        field=reason.field,
        message=message,
        action=f"{action} in a program and call optimize() with the problem, the configuration and the seed of the run. Exact "
        "replay builds only the operators of VAMOS.",
    )


def _provider_reason(value: Mapping[str, Any], field: str) -> VerificationReason | None:
    provider = value.get("provider")
    provider_type = provider.get("type") if isinstance(provider, Mapping) else None
    distribution = provider.get("distribution") if isinstance(provider, Mapping) else None
    if provider_type == "built_in" and distribution == "vamos-optimization":
        return None
    code = "custom_provider" if provider_type == "custom_python" else "unsupported_provider"
    return _reason(
        code,
        f"$.resolved_spec.{field}.provider",
        f"Provider {provider_type!r} is outside the built-in replay trust boundary.",
    )


def _stable_component_name(value: object, namespace: str) -> str | None:
    prefix = f"{namespace}:"
    if not isinstance(value, str) or not value.startswith(prefix) or not value.endswith("@1"):
        return None
    name = value[len(prefix) : -2]
    if not name or any(character not in "abcdefghijklmnopqrstuvwxyz0123456789._-" for character in name):
        return None
    return name


def _reason(code: str, field: str, message: str) -> VerificationReason:
    return VerificationReason(
        code=code,
        field=field,
        message=message,
        action="Regenerate the run using complete registered VAMOS built-in components.",
    )


def _unavailable_field(value: object, field: str = "$.resolved_spec") -> str | None:
    if isinstance(value, Mapping):
        if "unavailable_reason" in value:
            return field
        for key, item in value.items():
            found = _unavailable_field(item, f"{field}.{key}")
            if found is not None:
                return found
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            found = _unavailable_field(item, f"{field}[{index}]")
            if found is not None:
                return found
    return None


__all__ = [
    "BUILT_IN_ALGORITHMS",
    "BUILT_IN_BACKENDS",
    "BUILT_IN_OPERATORS",
    "BUILT_IN_TERMINATIONS",
    "OPERATOR_SYNONYMS",
    "REPLACED_OPERATOR",
    "WALL_CLOCK_TERMINATION",
    "component_reconstructability",
    "is_time_limited",
    "operator_of_a_program",
    "replaced_operator_action",
    "resolved_component_reconstructability",
    "unavailable_in_a_study",
]
