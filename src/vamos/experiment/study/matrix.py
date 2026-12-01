"""The problem entries of a study matrix and the settings each one plans with.

An entry of ``StudySpec.problems`` is a problem name, or (development after 1.5.3) an object with the problem's
own settings: ``{"problem": "dtlz2", "label": "dtlz2-3", "n_obj": 3}``. An entry's ``n_var`` and
``n_obj`` replace the study-wide values for that problem, and its ``problem_kwargs`` are applied over
the study-wide ``problem_kwargs`` key by key. A name is the entry with no settings of its own.

The label names an entry in summaries; it is the problem name unless the entry gives one, and labels
are unique within a study. Labels are presentation: a task's identity depends only on the settings
it resolves, so a study written with names alone plans exactly as before.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

from vamos.experiment.artifacts.models import deep_freeze, deep_thaw

from .errors import InvalidStudySpecError
from .spec_values import frozen_json_mapping, invalid_spec, nonempty_string, positive_optional

if TYPE_CHECKING:
    from .models import StudySpec

ProblemEntry = str | Mapping[str, Any]
PROBLEM_ENTRY_FIELDS = ("problem", "label", "n_var", "n_obj", "problem_kwargs")


@dataclass(frozen=True, slots=True)
class ProblemSetting:
    """What one entry of ``StudySpec.problems`` plans with, after the study-wide values apply."""

    index: int
    problem: str
    label: str
    n_var: int | None
    n_obj: int | None
    problem_kwargs: Mapping[str, Any]


def problem_entries(values: object) -> tuple[ProblemEntry, ...]:
    """Validate ``StudySpec.problems``: names, and entry objects with their own settings."""
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        invalid_spec("problems", "sequence of problem names or problem entry objects", type(values).__name__)
    result: list[ProblemEntry] = []
    for index, value in enumerate(values):
        if isinstance(value, Mapping):
            result.append(_problem_entry(f"problems[{index}]", value))
        else:
            result.append(nonempty_string(f"problems[{index}]", value))
    return tuple(result)


def _problem_entry(name: str, value: Mapping[Any, Any]) -> Mapping[str, Any]:
    unknown = sorted(str(key) for key in value if key not in PROBLEM_ENTRY_FIELDS)
    if unknown:
        invalid_spec(f"{name}.{unknown[0]}", f"fields of a problem entry: {list(PROBLEM_ENTRY_FIELDS)}", unknown, reason="UNKNOWN_FIELD")
    if "problem" not in value:
        invalid_spec(f"{name}.problem", "the name of the problem", None, reason="MISSING_FIELD")
    entry: dict[str, Any] = {"problem": nonempty_string(f"{name}.problem", value["problem"])}
    # One written form: a setting left out and a setting given as None are the same entry.
    if value.get("label") is not None:
        entry["label"] = nonempty_string(f"{name}.label", value["label"])
    for key in ("n_var", "n_obj"):
        number = positive_optional(f"{name}.{key}", value.get(key))
        if number is not None:
            entry[key] = number
    kwargs = frozen_json_mapping(f"{name}.problem_kwargs", value.get("problem_kwargs"), max_bytes=256 * 1024)
    if kwargs:
        entry["problem_kwargs"] = deep_thaw(kwargs)
    return cast(Mapping[str, Any], deep_freeze(entry))


def problem_settings(spec: StudySpec) -> tuple[ProblemSetting, ...]:
    """The settings of each problem entry, in the order of ``spec.problems``."""
    shared = cast(dict[str, Any], deep_thaw(spec.problem_kwargs) or {})
    settings: list[ProblemSetting] = []
    for index, entry in enumerate(spec.problems):
        if isinstance(entry, str):
            settings.append(ProblemSetting(index, entry, entry, spec.n_var, spec.n_obj, deep_freeze(shared)))
            continue
        own = cast(dict[str, Any], deep_thaw(entry.get("problem_kwargs", {})))
        settings.append(
            ProblemSetting(
                index=index,
                problem=str(entry["problem"]),
                label=str(entry.get("label", entry["problem"])),
                n_var=cast(int | None, entry.get("n_var", spec.n_var)),
                n_obj=cast(int | None, entry.get("n_obj", spec.n_obj)),
                problem_kwargs=deep_freeze({**shared, **own}),
            )
        )
    return tuple(settings)


def reject_duplicate_labels(settings: Sequence[ProblemSetting]) -> None:
    """Refuse two problem entries with one label: their summary rows could not be told apart."""
    seen: dict[str, int] = {}
    for setting in settings:
        first = seen.setdefault(setting.label, setting.index)
        if first != setting.index:
            raise InvalidStudySpecError(
                operation="resolve study plan",
                reason="DUPLICATE_PROBLEM_LABEL",
                field=f"problems[{setting.index}].label",
                expected=f"a label other than {setting.label!r}, the label of problems[{first}]",
                actual=setting.label,
                action=(
                    "Give each entry of the same problem a distinct label, such as "
                    '{"problem": "dtlz2", "n_obj": 5, "label": "dtlz2-5obj"}; no study directory was published.'
                ),
            )


def matrix_cell(spec: StudySpec, plan_index: int, task_count: int) -> tuple[int, int] | None:
    """The problem and algorithm entries of the task at ``plan_index``, or ``None`` for a plan of another matrix.

    Planning numbers the tasks in the order of the problem-algorithm-seed product, which a stored plan keeps.
    """
    problems, algorithms, seeds = len(spec.problems), len(spec.algorithms), len(spec.seeds)
    if problems * algorithms * seeds != task_count or not 0 <= plan_index < task_count:
        return None
    return plan_index // (algorithms * seeds), (plan_index // seeds) % algorithms


__all__ = [
    "PROBLEM_ENTRY_FIELDS",
    "ProblemEntry",
    "ProblemSetting",
    "matrix_cell",
    "problem_entries",
    "problem_settings",
    "reject_duplicate_labels",
]
