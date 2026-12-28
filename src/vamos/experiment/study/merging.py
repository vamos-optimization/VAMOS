"""Join the parts of a split study into the study that would have run whole.

The parts are read as data: no problem is built and no run repeated. The merged study has the spec and the plan that
``split_study`` recorded, and a journal of its own that replays the attempts of every part with their identities, times
and outcomes; their runs are copied as they are. It is verified completely before it is published.
"""

from __future__ import annotations

import logging
import shutil
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, fields, replace
from pathlib import Path
from typing import Any, NoReturn, cast

from vamos.experiment.artifacts.compatibility import evaluator_packages, recorded_environment_differences
from vamos.experiment.artifacts.models import LoadLimits, StoredRun, deep_freeze, deep_thaw
from vamos.experiment.artifacts.paths import windows_extended_path
from vamos.experiment.artifacts.persistence import load_run

from .commits import append_event, checkpoint_attempt, checkpoint_manifest, checkpoint_task
from .creation import absent_destination, publish_directory, write_study
from .errors import (
    PlanMismatchError,
    ResumeEnvironmentIncompatibilityError,
    UnsupportedStudyExecutionStateError,
)
from .failure_policy import completion
from .identity import new_uuid4
from .limits import StudyLoadLimits
from .loading import load_study
from .models import AttemptReference, PlanTask, ResolvedStudyPlan, Study, StudyEvent, StudySpec, TaskRecord
from .paths import refuse_unwritable_length
from .splitting import SPLIT_KEY, SplitRecord, part_name, sealed_plan, split_record, task_names

_FINISHED = {"succeeded", "failed"}
# An error names this many tasks and counts the others; it names every part that they belong to.
_NAMED = 10
# How to finish a part, by its state: resume it, unless it never began or nothing can continue it.
_TO_FINISH = {"created": "run", "cancelled": "split the study again at another output and run its"}


@dataclass(frozen=True, slots=True)
class _Part:
    study: Study
    record: SplitRecord
    #: The task of the part at each plan index of the whole study.
    tasks: Mapping[int, TaskRecord]


def merge_study(
    parts: Sequence[str | Path | Study],
    *,
    output: str | Path,
    limits: StudyLoadLimits | None = None,
    run_limits: LoadLimits | None = None,
) -> Study:
    """Publish at ``output`` the whole study of finished ``parts`` that ``split_study`` made, and return it.

    Every part has to be there once, with each of its tasks succeeded or failed. The merged study has the plan of
    ``create_study(spec)`` and the attempts and runs of the parts, which stay as they are. The order of ``parts`` does
    not matter.

    **Experimental.** **Development after 1.6.0:** new.

    Parameters
    ----------
    parts : Sequence[str | Path | Study]
        The directories of the parts, or the directory that ``split_study`` made, which stands for the parts in it.
    output : str | Path
        The directory of the merged study, which must not exist.
    limits, run_limits : StudyLoadLimits, LoadLimits | None, optional
        The bounds of each part and of the merged study, as in ``load_study``.

    Raises
    ------
    PlanMismatchError
        When a part belongs to another study.
    UnsupportedStudyExecutionStateError
        When a study is not a part, or a task is repeated, missing or unfinished. The error names the tasks.
    ResumeEnvironmentIncompatibilityError
        When the runs of two parts are of different environments. The error names what differs.
    """
    destination = absent_destination(Path(output))
    refuse_unwritable_length(destination, operation="merge", study_id=None)
    loaded = [_load_part(path, limits, run_limits) for path in _part_paths(parts)]
    if not loaded:
        _refuse(
            "NO_STUDY_PARTS", "the parts that vamos study split made", [], "Name the directory of each part, or the one that holds them."
        )
    spec, plan = _whole_study(loaded)
    _require_one_environment(loaded)

    def fill(staging: Path) -> None:
        root = windows_extended_path(staging)
        study = write_study(root, spec=spec, plan=plan, limits=limits, run_limits=run_limits)
        _replay_attempts(study, sorted(loaded, key=lambda part: part.record.part))
        load_study(root, limits=limits, run_limits=run_limits)

    return publish_directory(
        destination, fill, lambda: load_study(destination, limits=limits, run_limits=run_limits), operation="merge study parts"
    )


def _part_paths(parts: Sequence[str | Path | Study]) -> list[Path]:
    """The directories of the parts; one that is not a study and holds parts stands for them."""
    if isinstance(parts, (str, Path, Study)):
        parts = [parts]
    paths: list[Path] = []
    for item in parts:
        root = item.root if isinstance(item, Study) else Path(item)
        held = [] if (root / "study-manifest.json").exists() else [path for path in root.glob(part_name(0)[:-1] + "*") if path.is_dir()]
        paths.extend(sorted(held) if held else [root])
    return paths


def _load_part(path: Path, limits: StudyLoadLimits | None, run_limits: LoadLimits | None) -> _Part:
    study = load_study(path, limits=limits, run_limits=run_limits)
    record = split_record(study)
    if record is None:
        _refuse("NOT_A_STUDY_PART", "a part that vamos study split made", path.name, "Leave out the studies that are not parts.")
    lengths = (len(record.matrix["problems"]), len(record.matrix["algorithms"]), len(record.matrix["seeds"]))
    return _Part(study, record, {record.block.whole_index(task.plan_index, lengths): task for task in study.tasks})


def _whole_study(parts: Sequence[_Part]) -> tuple[StudySpec, ResolvedStudyPlan]:
    """The spec and the plan of the study that the parts make up, or the error that says why they make none."""
    first = parts[0]
    spec = _original_spec(first)
    differences = [(part.study.root.name, _difference(part, first, spec)) for part in parts]
    others = [f"{name}: {difference}" for name, difference in differences if difference is not None]
    if others:
        raise PlanMismatchError(
            operation="merge study parts",
            reason="PART_OF_ANOTHER_STUDY",
            expected=f"{first.record.parts} parts of the plan {first.record.plan_id}, as {first.study.root.name}",
            actual=others,
            action="Merge only the parts of one vamos study split; no study was published.",
        )
    names = task_names(spec)
    owners: dict[int, list[_Part]] = {index: [] for index in range(len(names))}
    for part in parts:
        for index in part.tasks:
            owners[index].append(part)
    repeated = [f"{names[index]} ({', '.join(part.study.root.name for part in own)})" for index, own in owners.items() if len(own) > 1]
    if repeated:
        again = sorted(number for number, times in Counter(part.record.part for part in parts).items() if times > 1)
        _refuse("REPEATED_TASKS", "each task in one part", repeated, f"Name {_part_list(again)} once.")
    missing = [names[index] for index, own in owners.items() if not own]
    if missing:
        absent = sorted(set(range(1, first.record.parts + 1)) - {part.record.part for part in parts})
        _refuse("MISSING_TASKS", "every task of the study in a part", missing, f"Add {_part_list(absent)}.")
    unfinished = [
        f"{names[index]} ({own[0].study.root.name}: {own[0].tasks[index].state})"
        for index, own in owners.items()
        if own[0].tasks[index].state not in _FINISHED
    ]
    if unfinished:
        steps: dict[str, set[int]] = {}
        for part in parts:
            if any(task.state not in _FINISHED for task in part.tasks.values()):
                steps.setdefault(_TO_FINISH.get(part.study.status, "resume"), set()).add(part.record.part)
        action = "; ".join(f"{step} {_part_list(sorted(numbers))}" for step, numbers in sorted(steps.items()))
        _refuse("UNFINISHED_TASKS", "every task succeeded or failed", unfinished, f"First, {action}.")
    return spec, _whole_plan(parts)


def _require_one_environment(parts: Sequence[_Part]) -> None:
    """Every run of a study is of one environment, which resuming or retrying a study also requires.

    Each run is compared with the first one, with the first one of its backend and with the first one that needs each
    package that evaluates its problem, because two runs share only what both use.

    The jobs of an array often land on different processors. That is not another environment, but it changes the times.
    """
    first_with: dict[str, tuple[_Part, StoredRun]] = {}
    processors: dict[str, set[int]] = {}
    for part in parts:
        for attempt in part.study.attempts:
            if attempt.run_reference is None:
                continue
            run = load_run(part.study.root / "runs" / str(attempt.run_reference["run_id"]), verify="manifest", limits=part.study.run_limits)
            processors.setdefault(str(run.environment["platform"].get("cpu_model", "unknown")), set()).add(part.record.part)
            shared = ("", f"backend {run.environment['backend']['name']}", *evaluator_packages(run))
            for other, reference in [first_with.setdefault(name, (part, run)) for name in shared]:
                differences = recorded_environment_differences(reference, run)
                if differences:
                    raise ResumeEnvironmentIncompatibilityError(
                        operation="merge study parts",
                        reason="PARTS_OF_ANOTHER_ENVIRONMENT",
                        task_id=attempt.task_id,
                        expected={name: value for name, (value, _) in differences.items()},
                        actual={name: value for name, (_, value) in differences.items()},
                        action=f"All the runs of a study use one environment, and those of {part.study.root.name} are of another than "
                        f"those of {other.study.root.name}. Split the study again and run that part in the environment of the others; "
                        "no study was published.",
                    )
    if len(processors) > 1:
        ran = "; ".join(f"{model} ({_part_list(sorted(numbers))})" for model, numbers in sorted(processors.items()))
        logging.getLogger(__name__).warning("The parts ran on different processors, so do not compare the times of their runs: %s.", ran)


def _original_spec(part: _Part) -> StudySpec:
    matrix = cast(dict[str, Any], deep_thaw(part.record.matrix))
    metadata = cast(dict[str, Any], deep_thaw(part.study.spec.metadata))
    del metadata[SPLIT_KEY]
    return replace(
        part.study.spec,
        problems=matrix["problems"],
        algorithms=matrix["algorithms"],
        seeds=matrix["seeds"],
        metadata=metadata,
    )


def _difference(part: _Part, first: _Part, spec: StudySpec) -> str | None:
    """What makes ``part`` one of another study than ``first``, whose whole spec is ``spec``."""
    mine, its = part.record, first.record
    if (mine.plan_id, mine.plan_sha256) != (its.plan_id, its.plan_sha256):
        return f"plan {mine.plan_id}"
    if mine.parts != its.parts:
        return f"one of {mine.parts} parts"
    other = _original_spec(part)
    differ = [item.name for item in fields(StudySpec) if item.compare and getattr(other, item.name) != getattr(spec, item.name)]
    return f"another {', '.join(differ)}" if differ else None


def _whole_plan(parts: Sequence[_Part]) -> ResolvedStudyPlan:
    """The plan that was split, put together from the parts' tasks and checked against its recorded identity."""
    record = parts[0].record
    tasks: list[PlanTask] = []
    policies: dict[str, Any] = {}
    indicators = parts[0].study.plan.indicators
    for part in parts:
        planned = {task.task_id: task for task in part.study.plan.tasks}
        tasks.extend(replace(planned[task.task_id], plan_index=index) for index, task in part.tasks.items())
        if part.study.plan.indicators is not None:
            policies.update(part.study.plan.indicators["problems"])
    if indicators is not None:
        indicators = deep_freeze({**indicators, "problems": policies})
    plan = sealed_plan(tasks, indicators)
    if (plan.plan_id, plan.document_sha256) != (record.plan_id, record.plan_sha256):
        raise PlanMismatchError(
            operation="merge study parts",
            reason="PLAN_MISMATCH",
            expected={"plan_id": record.plan_id, "plan_sha256": record.plan_sha256},
            actual={"plan_id": plan.plan_id, "plan_sha256": plan.document_sha256},
            action="Restore the parts from the output of vamos study split; no study was published.",
        )
    return plan


def _replay_attempts(study: Study, parts: Iterable[_Part]) -> None:
    """Write the journal and the checkpoints of the parts' attempts in a new study that nobody else sees.

    Each event of a task or an attempt keeps its time, reason and payload. Those of a part's executions and leases stay
    behind: the merged study has one execution, the merge.
    """
    root, execution_id = study.root, new_uuid4()
    own = {task.task_id: task for task in study.tasks}
    event = _append(root, study.events[-1], "execution_started", study.study_id, "created", "running", execution_id)
    for part in parts:
        for item in part.study.events:
            if item.entity_kind != "study" and item.event_type != "lease_reclaimed":
                event = append_event(
                    root,
                    event,
                    event_type=item.event_type,
                    entity_kind=item.entity_kind,
                    entity_id=item.entity_id,
                    transition_from=item.transition_from,
                    transition_to=item.transition_to,
                    execution_id=execution_id,
                    timestamp=item.timestamp,
                    reason=item.reason,
                    payload=item.payload,
                )
        references: dict[str, list[AttemptReference]] = {}
        for attempt in sorted(part.study.attempts, key=lambda item: item.attempt_number):
            if attempt.run_reference is not None:
                run = Path("runs") / str(attempt.run_reference["run_id"])
                shutil.copytree(part.study.root / run, root / run)
            _, reference = checkpoint_attempt(root, replace(attempt, study_id=study.study_id, execution_id=execution_id))
            references.setdefault(attempt.task_id, []).append(reference)
        for task in part.study.tasks:
            merged = replace(
                task,
                study_id=study.study_id,
                plan_index=own[task.task_id].plan_index,
                attempts=tuple(references[task.task_id]),
            )
            own[task.task_id] = checkpoint_task(root, merged)
    tasks = tuple(own[task.task_id] for task in study.tasks)
    state, event_type, reason, payload = completion(tasks)
    event = _append(root, event, event_type, study.study_id, "running", state, execution_id, reason=reason, payload=payload)
    checkpoint_manifest(root, study.manifest, state=state, execution_id=execution_id, tasks=tasks, event=event)


def _append(
    root: Path,
    previous: StudyEvent,
    event_type: str,
    study_id: str,
    before: str,
    after: str,
    execution_id: str,
    *,
    reason: Mapping[str, Any] | None = None,
    payload: Mapping[str, Any] | None = None,
) -> StudyEvent:
    return append_event(
        root,
        previous,
        event_type=event_type,
        entity_kind="study",
        entity_id=study_id,
        transition_from=before,
        transition_to=after,
        execution_id=execution_id,
        reason=reason,
        payload=payload,
    )


def _part_list(numbers: Sequence[int]) -> str:
    return ", ".join(part_name(number) for number in numbers)


def _refuse(reason: str, expected: str, actual: object, action: str) -> NoReturn:
    if isinstance(actual, list) and len(actual) > _NAMED:
        actual = [*actual[:_NAMED], f"and {len(actual) - _NAMED} more"]
    raise UnsupportedStudyExecutionStateError(
        operation="merge study parts",
        reason=reason,
        expected=expected,
        actual=actual,
        action=f"{action} No study was published.",
    )


__all__ = ["merge_study"]
