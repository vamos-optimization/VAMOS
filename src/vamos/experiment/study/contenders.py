"""Named contenders: several configurations of one algorithm in one study (development after 1.5.3).

``StudySpec.algorithms`` is a list of algorithm names, or a mapping from a contender's name to its
definition: ``{"algorithm": "nsgaii", "config": {...}}`` with the configuration fields that
``algorithm_configs`` takes, or ``{"algorithm": "nsgaii", "space": "nsgaii", "values": {...}}``, a
configuration of a built-in parameter space that planning turns into the algorithm's configuration
with the tuning grammar. A contender without ``config`` or ``space`` runs the algorithm's default
configuration.

Contenders are ordered by name, the order a stored spec keeps, since canonical JSON sorts object
keys. ``auto``, in any case, is not a contender name: it names the list form's automatic selection. A contender's name is presentation: two contenders resolve to distinct tasks only when their
configurations differ, and each task's resolved spec records the configuration it runs, so replay
needs neither the name nor the grammar.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

from vamos.experiment.artifacts.models import deep_freeze, deep_thaw

from .errors import InvalidStudySpecError
from .spec_values import frozen_json_mapping, invalid_spec, nonempty_string

if TYPE_CHECKING:
    from .models import StudySpec

Contenders = Mapping[str, Mapping[str, Any]]
CONTENDER_FIELDS = ("algorithm", "config", "space", "values")


@dataclass(frozen=True, slots=True)
class Contender:
    """One entry of ``StudySpec.algorithms``: its name, algorithm and how its configuration is given."""

    name: str
    algorithm: str
    config: Mapping[str, Any] | None = None
    space: str | None = None
    values: Mapping[str, Any] | None = None


def algorithm_entries(values: object) -> tuple[str, ...] | Contenders:
    """Validate ``StudySpec.algorithms``: a sequence of algorithm names, or contenders by name."""
    if isinstance(values, Mapping):
        return _contenders(values)
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        invalid_spec("algorithms", "sequence of algorithm names or mapping of contender names to contenders", type(values).__name__)
    return tuple(nonempty_string(f"algorithms[{index}]", value) for index, value in enumerate(values))


def _contenders(values: Mapping[Any, Any]) -> Contenders:
    entries: dict[str, Mapping[str, Any]] = {}
    for raw_name, raw in values.items():
        name = nonempty_string(f"algorithms.{raw_name}", raw_name)
        if name.lower() == "auto":
            # "auto" is the list form's automatic selection, which the summary readers show under the algorithm
            # it resolved; a contender of that name would share a label with another contender of that algorithm.
            raise InvalidStudySpecError(
                operation="validate study spec",
                reason="CONTENDER_NAME_COLLISION",
                field=f"algorithms.{raw_name}",
                expected="a contender name other than 'auto', which names automatic algorithm selection",
                actual=name,
                action="Rename the contender; no directory was published.",
            )
        if name in entries:
            raise InvalidStudySpecError(
                operation="validate study spec",
                reason="CONTENDER_NAME_COLLISION",
                field=f"algorithms.{raw_name}",
                expected="contender names that differ after removing surrounding spaces",
                actual=name,
                action="Rename one of the contenders; no directory was published.",
            )
        entries[name] = _contender(f"algorithms.{name}", raw)
    return cast(Contenders, deep_freeze(dict(sorted(entries.items()))))


def _contender(field: str, value: object) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        invalid_spec(field, "contender object with algorithm and optional config, or space and values", type(value).__name__)
    unknown = sorted(str(key) for key in value if key not in CONTENDER_FIELDS)
    if unknown:
        invalid_spec(f"{field}.{unknown[0]}", f"fields of a contender: {list(CONTENDER_FIELDS)}", unknown, reason="UNKNOWN_FIELD")
    if "algorithm" not in value:
        invalid_spec(f"{field}.algorithm", "the name of the contender's algorithm", None, reason="MISSING_FIELD")
    algorithm = nonempty_string(f"{field}.algorithm", value["algorithm"])
    if algorithm == "auto":
        invalid_spec(f"{field}.algorithm", "a named algorithm; 'auto' belongs to the list form of algorithms", algorithm)
    entry: dict[str, Any] = {"algorithm": algorithm}
    config, space, values = value.get("config"), value.get("space"), value.get("values")
    if config is not None and (space is not None or values is not None):
        invalid_spec(field, "either config, or space and values", sorted(str(key) for key in value))
    if (space is None) != (values is None):
        invalid_spec(f"{field}.{'values' if values is None else 'space'}", "space and values together", None, reason="MISSING_FIELD")
    # One written form: an empty configuration is the algorithm's default, as is a contender without one.
    frozen_config = frozen_json_mapping(f"{field}.config", config, max_bytes=1024 * 1024)
    if frozen_config:
        entry["config"] = deep_thaw(frozen_config)
    if space is not None:
        entry["space"] = nonempty_string(f"{field}.space", space)
        entry["values"] = deep_thaw(frozen_json_mapping(f"{field}.values", values, max_bytes=256 * 1024))
    return entry


def contenders(spec: StudySpec) -> tuple[Contender, ...]:
    """The entries of ``spec.algorithms`` in plan order; a name in the list form is a contender named after it."""
    if not isinstance(spec.algorithms, Mapping):
        return tuple(Contender(name, name) for name in spec.algorithms)
    return tuple(
        Contender(
            name=name,
            algorithm=str(entry["algorithm"]),
            config=entry.get("config"),
            space=entry.get("space"),
            values=entry.get("values"),
        )
        for name, entry in spec.algorithms.items()
    )


__all__ = ["CONTENDER_FIELDS", "Contender", "Contenders", "algorithm_entries", "contenders"]
