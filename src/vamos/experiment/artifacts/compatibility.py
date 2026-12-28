"""Pure current-environment comparison for canonical run verification."""

from __future__ import annotations

import threading
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from typing import Any

from vamos.foundation.problem.registry import get_problem_specs

from .models import RunManifest, StoredRun, deep_freeze
from .provenance import capture_runtime_evidence
from .reports import CompatibilityFinding, CompatibilityLevel, CompatibilityReport

# How a message names what differs. VAMOS itself is named once, by the first of its fields that differs:
# another version also has another revision, other sources and other data.
_VAMOS_FIELDS = {
    "$.provenance.implementation.vamos_version": "VAMOS",
    "$.provenance.source.kind": "VAMOS installation",
    "$.provenance.source.git_sha": "VAMOS Git revision",
    "$.provenance.implementation.distribution.sha256": "SHA-256 of VAMOS's code",
    "$.provenance.source.package_data_sha256": "SHA-256 of VAMOS's data",
    "$.provenance.source.dirty": "uncommitted changes in VAMOS",
}
_FIELDS = {
    "$.environment.python.implementation": "Python implementation",
    "$.environment.python.version": "Python",
    "$.environment.platform.operating_system": "operating system",
    "$.environment.platform.architecture": "machine architecture",
    "$.environment.backend.name": "engine",
    "$.environment.blas": "BLAS",
}

# Current evidence per backend, kept for each thread inside ``reuse_current_environment``.
_REUSED_EVIDENCE: dict[int, dict[str, tuple[dict[str, Any], dict[str, Any]]]] = {}


@contextmanager
def reuse_current_environment() -> Iterator[None]:
    """Capture the current environment once per backend for every comparison this thread makes in the block.

    A capture reads every installed distribution and hashes the VAMOS sources and data, so it costs a few
    hundred milliseconds. Study operations verify many runs in a row; only resume and retry use the
    comparison, before running any task. Outside the block, each comparison captures the environment again,
    so a change to the installation shows in the next verification.
    """
    thread = threading.get_ident()
    if thread in _REUSED_EVIDENCE:
        yield
        return
    _REUSED_EVIDENCE[thread] = {}
    try:
        yield
    finally:
        del _REUSED_EVIDENCE[thread]


def compare_current_environment(manifest: RunManifest, stored_environment: Mapping[str, Any]) -> CompatibilityReport:
    """Compare scientifically material evidence without shell, network, or mutation."""
    backend = _backend_name(manifest.resolved_spec)
    current_evidence, current_environment = _current_evidence(backend)
    pairs = _material_pairs(manifest, stored_environment, current_evidence, current_environment)
    findings = tuple(_finding(field, stored, current, explanation) for field, stored, current, explanation in pairs)
    return CompatibilityReport(level=_overall_level(findings), findings=findings)


def recorded_environment_differences(run: StoredRun, other: StoredRun) -> dict[str, tuple[str, str]]:
    """What is not the same in the environments that two saved runs recorded: by name, its value in each.

    It compares what ``compare_current_environment`` compares, but the backend only when both runs use the same one, and
    a package that evaluates a problem only when both problems need it. The model of the processor is not part of it.
    """
    skipped = ["$.resolved_spec"]
    if _backend_name(run.manifest.resolved_spec) != _backend_name(other.manifest.resolved_spec):
        skipped.append("$.environment.backend")
    unshared = {f"$.environment.packages.{name}" for name in set(evaluator_packages(run)) - set(evaluator_packages(other))}
    pairs = _material_pairs(run.manifest, run.environment, _mapping(other.manifest.get("provenance")), other.environment)
    findings = tuple(
        _finding(*pair) for pair in pairs if pair[1] != pair[2] and pair[0] not in unshared and not pair[0].startswith(tuple(skipped))
    )
    return environment_differences(CompatibilityReport(level=_overall_level(findings), findings=findings))


def evaluator_packages(run: StoredRun) -> tuple[str, ...]:
    """The packages outside VAMOS that evaluate the registered problem of a saved run, such as ``modact``."""
    return _problem_evaluator(run.manifest.resolved_spec)[1]


def environment_differences(report: CompatibilityReport) -> dict[str, tuple[str, str]]:
    """What is not the same as when the run was made: by name, its value then and its value now."""
    blocking = {item.field: item for item in report.findings if item.blocks_exact}
    differences: dict[str, tuple[str, str]] = {}
    for field, name in _VAMOS_FIELDS.items():
        if field in blocking:
            differences[name] = (_shown(blocking[field].stored), _shown(blocking[field].current))
            break
    for field, item in blocking.items():
        if field == "$.environment.threads":
            before, now = _mapping(item.stored), _mapping(item.current)
            changed = [name for name in sorted({*before, *now}) if before.get(name) != now.get(name)]
            differences.update({name: (_shown(before.get(name), "unset"), _shown(now.get(name), "unset")) for name in changed})
        elif field == "$.environment.backend.package":
            before, now = _mapping(item.stored), _mapping(item.current)
            name = str(now.get("name") or before.get("name") or "engine package")
            differences[name] = (_shown(before.get("version")), _shown(now.get("version")))
        elif field not in _VAMOS_FIELDS:
            name = _FIELDS.get(field, field.rsplit(".", 1)[-1])
            differences[name] = (_shown(item.stored), _shown(item.current))
    return differences


def describe_environment_differences(report: CompatibilityReport) -> str:
    """``environment_differences`` as text for a message, for example ``OMP_NUM_THREADS (1 in the run, 4 now)``."""
    return ", ".join(f"{name} ({then} in the run, {now} now)" for name, (then, now) in environment_differences(report).items())


def _shown(value: object, missing: str = "not recorded") -> str:
    if value is None:
        return missing
    if isinstance(value, Mapping):
        return " ".join(f"{key}={item}" for key, item in value.items())
    return str(value)


def _current_evidence(backend: str) -> tuple[dict[str, Any], dict[str, Any]]:
    reused = _REUSED_EVIDENCE.get(threading.get_ident())
    if reused is None:
        return capture_runtime_evidence(backend=backend)
    if backend not in reused:
        reused[backend] = capture_runtime_evidence(backend=backend)
    return reused[backend]


def _material_pairs(
    manifest: RunManifest,
    stored_environment: Mapping[str, Any],
    current_evidence: Mapping[str, Any],
    current_environment: Mapping[str, Any],
) -> tuple[tuple[str, Any, Any, str], ...]:
    provenance = manifest.get("provenance")
    stored_provenance = provenance if isinstance(provenance, Mapping) else {}
    stored_impl = _mapping(stored_provenance.get("implementation"))
    stored_distribution = _mapping(stored_impl.get("distribution"))
    stored_source = _mapping(stored_provenance.get("source"))
    current_impl = _mapping(current_evidence.get("implementation"))
    current_distribution = _mapping(current_impl.get("distribution"))
    current_source = _mapping(current_evidence.get("source"))
    stored_python = _mapping(stored_environment.get("python"))
    current_python = _mapping(current_environment.get("python"))
    stored_platform = _mapping(stored_environment.get("platform"))
    current_platform = _mapping(current_environment.get("platform"))
    stored_packages = _mapping(stored_environment.get("packages"))
    current_packages = _mapping(current_environment.get("packages"))
    stored_backend = _mapping(stored_environment.get("backend"))
    current_backend = _mapping(current_environment.get("backend"))
    return (
        (
            "$.environment.document_type",
            stored_environment.get("document_type"),
            current_environment.get("document_type"),
            "environment document identity",
        ),
        (
            "$.environment.schema_version",
            stored_environment.get("schema_version"),
            current_environment.get("schema_version"),
            "environment schema",
        ),
        ("$.provenance.implementation.vamos_version", stored_impl.get("vamos_version"), current_impl.get("vamos_version"), "VAMOS version"),
        (
            "$.provenance.implementation.distribution.sha256",
            stored_distribution.get("sha256"),
            current_distribution.get("sha256"),
            "VAMOS implementation fingerprint",
        ),
        ("$.provenance.source.kind", stored_source.get("kind"), current_source.get("kind"), "installed source kind"),
        (
            "$.provenance.source.git_sha",
            _checkout_value(stored_source, "git_sha"),
            _checkout_value(current_source, "git_sha"),
            "checkout Git revision",
        ),
        (
            "$.provenance.source.dirty",
            _checkout_value(stored_source, "dirty"),
            _current_dirty_state(stored_source, current_source, stored_distribution, current_distribution),
            "checkout scientific source state confirmed by the implementation fingerprint",
        ),
        (
            "$.provenance.source.package_data_sha256",
            _package_data_value(stored_source, stored_source),
            _package_data_value(stored_source, current_source),
            "checkout packaged-data fingerprint",
        ),
        (
            "$.environment.python.implementation",
            stored_python.get("implementation"),
            current_python.get("implementation"),
            "Python implementation",
        ),
        (
            "$.environment.python.version",
            _major_minor(stored_python.get("version")),
            _major_minor(current_python.get("version")),
            "Python major/minor version",
        ),
        (
            "$.environment.platform.operating_system",
            stored_platform.get("operating_system"),
            current_platform.get("operating_system"),
            "operating system",
        ),
        (
            "$.environment.platform.architecture",
            stored_platform.get("architecture"),
            current_platform.get("architecture"),
            "machine architecture",
        ),
        ("$.environment.packages.numpy", stored_packages.get("numpy"), current_packages.get("numpy"), "NumPy version"),
        ("$.environment.packages.scipy", stored_packages.get("scipy"), current_packages.get("scipy"), "SciPy version"),
        ("$.environment.backend.name", stored_backend.get("name"), current_backend.get("name"), "selected backend"),
        (
            "$.environment.backend.package",
            stored_backend.get("package"),
            current_backend.get("package"),
            "backend package identity/version",
        ),
        ("$.environment.blas", stored_environment.get("blas"), current_environment.get("blas"), "BLAS vendor and integer width"),
        ("$.environment.threads", stored_environment.get("threads"), current_environment.get("threads"), "material thread controls"),
        (
            "$.resolved_spec.backend.kernel.resolution.capabilities",
            _backend_capabilities(manifest.resolved_spec),
            (),
            "persisted backend capabilities supported by this contract",
        ),
        *_evaluator_package_pairs(manifest.resolved_spec, stored_packages, current_packages),
    )


def _evaluator_package_pairs(
    resolved: Mapping[str, Any],
    stored_packages: Mapping[str, Any],
    current_packages: Mapping[str, Any],
) -> tuple[tuple[str, Any, Any, str], ...]:
    """The recorded versions of the packages outside VAMOS that evaluate the run's registered problem."""
    key, packages = _problem_evaluator(resolved)
    return tuple(
        (
            f"$.environment.packages.{package}",
            stored_packages.get(package),
            current_packages.get(package),
            f"{package} version, which evaluates {key}",
        )
        for package in packages
    )


def _problem_evaluator(resolved: Mapping[str, Any]) -> tuple[str | None, tuple[str, ...]]:
    """The key of the run's registered problem, and the packages outside VAMOS that evaluate it."""
    key = _component_name(_mapping(resolved.get("problem")).get("component_id"))
    spec = get_problem_specs().get(key) if key is not None else None
    return key, () if spec is None else spec.evaluator_packages


def _finding(field: str, stored: Any, current: Any, explanation: str) -> CompatibilityFinding:
    if stored is None or current is None:
        classification: CompatibilityLevel = "unavailable"
        message = f"Required {explanation} evidence is missing."
        action = "Regenerate the source run in an environment that records complete exact-replay evidence."
    elif stored == current:
        classification = "exact"
        message = f"Stored and current {explanation} match."
        action = "No action required."
    else:
        classification = "compatible"
        message = f"Stored and current {explanation} differ."
        action = "Use the same runtime and dependency build that produced the source run."
    return CompatibilityFinding(
        field=field,
        stored=deep_freeze(stored),
        current=deep_freeze(current),
        classification=classification,
        explanation=message,
        blocks_exact=classification != "exact",
        action=action,
    )


def _overall_level(findings: tuple[CompatibilityFinding, ...]) -> CompatibilityLevel:
    levels = {item.classification for item in findings if item.blocks_exact}
    if "unavailable" in levels:
        return "unavailable"
    if levels:
        return "compatible"
    return "exact"


def _backend_name(resolved: Mapping[str, Any]) -> str:
    backend = _mapping(resolved.get("backend"))
    kernel = _mapping(backend.get("kernel"))
    resolution = _mapping(kernel.get("resolution"))
    name = resolution.get("name")
    if isinstance(name, str):
        return name
    component_id = kernel.get("component_id")
    return _component_name(component_id) or "unavailable"


def _backend_capabilities(resolved: Mapping[str, Any]) -> Any:
    backend = _mapping(resolved.get("backend"))
    kernel = _mapping(backend.get("kernel"))
    return _mapping(kernel.get("resolution")).get("capabilities")


def _component_name(value: object) -> str | None:
    if not isinstance(value, str) or ":" not in value or "@" not in value:
        return None
    return value.split(":", 1)[1].split("@", 1)[0]


def _git_checkout(source: Mapping[str, Any]) -> bool:
    """A checkout whose sources Git versions; an editable install without Git has no revision or dirty state."""
    return source.get("kind") == "checkout" and source.get("reason") != "git_checkout_unavailable"


def _checkout_value(source: Mapping[str, Any], key: str) -> object:
    return source.get(key) if _git_checkout(source) else "not_applicable"


def _package_data_value(stored_source: Mapping[str, Any], source: Mapping[str, Any]) -> object:
    # Runs saved before this fingerprint existed, and wheels (whose distribution hash covers their data), skip it.
    if "package_data_sha256" not in stored_source:
        return "not_applicable"
    return source.get("package_data_sha256", "not_applicable") if source.get("kind") == "checkout" else "not_applicable"


def _current_dirty_state(
    stored_source: Mapping[str, Any],
    current_source: Mapping[str, Any],
    stored_distribution: Mapping[str, Any],
    current_distribution: Mapping[str, Any],
) -> object:
    if not (_git_checkout(stored_source) and _git_checkout(current_source)):
        return "not_applicable"
    fingerprint_matches = stored_distribution.get("sha256") is not None and stored_distribution.get("sha256") == current_distribution.get(
        "sha256"
    )
    revision_matches = stored_source.get("git_sha") is not None and stored_source.get("git_sha") == current_source.get("git_sha")
    if fingerprint_matches and revision_matches:
        return stored_source.get("dirty")
    return "scientific_content_changed"


def _major_minor(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    parts = value.split(".")
    return ".".join(parts[:2]) if len(parts) >= 2 else None


def _mapping(value: object) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


__all__ = [
    "compare_current_environment",
    "describe_environment_differences",
    "environment_differences",
    "evaluator_packages",
    "recorded_environment_differences",
    "reuse_current_environment",
]
