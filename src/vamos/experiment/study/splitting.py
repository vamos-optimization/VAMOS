"""Split one study plan into parts that run apart, such as the jobs of a cluster array.

Each part is an ordinary study: a block of the problem-algorithm-seed matrix with the tasks that the whole study would
run, so every operation on a study works on it. The ``metadata`` of its spec records, under ``SPLIT_KEY``, the plan it
belongs to, its place in it and the complete matrix, which is all that ``merging.merge_study`` needs.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, cast

from vamos.experiment.artifacts.models import LoadLimits, deep_freeze, deep_thaw
from vamos.experiment.artifacts.paths import windows_extended_path

from .contenders import contenders
from .creation import absent_destination, publish_directory, write_study
from .documents import plan_document
from .errors import InvalidStudySpecError, MalformedStudyError
from .identity import compute_plan_id
from .limits import StudyLoadLimits
from .loading import load_study
from .matrix import problem_settings
from .models import PlanTask, ResolvedStudyPlan, Study, StudySpec
from .planning import resolve_spec

SPLIT_KEY = "vamos.study_split"
_RECORD_FIELDS = {"plan_id", "plan_sha256", "part", "parts", "matrix", "block"}


@dataclass(frozen=True, slots=True)
class Block:
    """Half-open ranges of the problem entries, the algorithm entries and the seeds of a study."""

    problems: tuple[int, int]
    algorithms: tuple[int, int]
    seeds: tuple[int, int]

    @property
    def shape(self) -> tuple[int, int, int]:
        return tuple(stop - start for start, stop in (self.problems, self.algorithms, self.seeds))  # type: ignore[return-value]

    def whole_index(self, index: int, matrix: tuple[int, int, int]) -> int:
        """The plan index, in the whole matrix, of the block's task ``index``."""
        _, algorithms, seeds = self.shape
        problem, algorithm, seed = index // (algorithms * seeds), (index // seeds) % algorithms, index % seeds
        _, all_algorithms, all_seeds = matrix
        cell = (self.problems[0] + problem) * all_algorithms + self.algorithms[0] + algorithm
        return cell * all_seeds + self.seeds[0] + seed


@dataclass(frozen=True, slots=True)
class SplitRecord:
    """What a part knows about the study it belongs to."""

    plan_id: str
    plan_sha256: str
    part: int
    parts: int
    matrix: Mapping[str, Any]
    block: Block

    def as_dict(self) -> dict[str, Any]:
        return {
            "plan_id": self.plan_id,
            "plan_sha256": self.plan_sha256,
            "part": self.part,
            "parts": self.parts,
            "matrix": deep_thaw(self.matrix),
            "block": {name: list(getattr(self.block, name)) for name in ("problems", "algorithms", "seeds")},
        }


def split_study(
    spec: StudySpec,
    *,
    parts: int,
    output: str | Path,
    limits: StudyLoadLimits | None = None,
    run_limits: LoadLimits | None = None,
) -> tuple[Study, ...]:
    """Publish the plan of ``spec`` as ``parts`` studies, ``output/part-1`` to ``output/part-N``, without running any task.

    Each part is a study of its own: run it with ``Study.run()``, in any order and on any machine that can read it, and
    resume it with ``Study.resume()``. ``merge_study`` then makes the study that ``create_study(spec)`` would have run.
    The seeds are divided first, so that each part has every problem and algorithm; with more parts than seeds, the
    problems of each seed are divided too, and then the algorithms.

    **Experimental.** **Development after 1.6.0:** new.

    Parameters
    ----------
    spec : StudySpec
        The whole study.
    parts : int
        The number of parts, at most the number of tasks.
    output : str | Path
        The directory to create, which must not exist.
    limits, run_limits : StudyLoadLimits, LoadLimits | None, optional
        The bounds of each part, as in ``create_study``.
    """
    if isinstance(parts, bool) or not isinstance(parts, int) or parts < 1:
        raise _invalid_parts("a positive integer", parts)
    if SPLIT_KEY in cast(Mapping[str, Any], spec.metadata):
        raise InvalidStudySpecError(
            operation="split study",
            reason="ALREADY_A_STUDY_PART",
            field=f"metadata.{SPLIT_KEY}",
            expected="the spec of a whole study",
            actual="the spec of a part",
            action="Split the original spec into more parts; no directory was published.",
        )
    destination = absent_destination(Path(output))
    plan = resolve_spec(spec)
    if parts > plan.task_count:
        raise _invalid_parts(f"at most the {plan.task_count} tasks of the study", parts)
    shape = matrix_shape(spec)
    studies = [_part(spec, plan, block, part, parts) for part, block in enumerate(divide(shape, parts), 1)]

    def fill(staging: Path) -> None:
        for part, (part_spec, part_plan) in enumerate(studies, 1):
            directory = windows_extended_path(staging / part_name(part))
            directory.mkdir()
            write_study(directory, spec=part_spec, plan=part_plan, limits=limits, run_limits=run_limits)

    def load() -> tuple[Study, ...]:
        names = [part_name(part) for part in range(1, parts + 1)]
        return tuple(load_study(destination / name, limits=limits, run_limits=run_limits) for name in names)

    return publish_directory(destination, fill, load, operation="split study")


def part_name(part: int) -> str:
    """The directory of a part, without leading zeros so that a job array can name it by its index."""
    return f"part-{part}"


def matrix_shape(spec: StudySpec) -> tuple[int, int, int]:
    return len(spec.problems), len(spec.algorithms), len(spec.seeds)


def divide(shape: tuple[int, int, int], parts: int) -> tuple[Block, ...]:
    """Tile a matrix with ``parts`` blocks: slices of the seeds, then of the problems, then of the algorithms."""
    problems, algorithms, seeds = shape
    blocks: list[Block] = []
    for seed_range, seed_parts in _slices(seeds, parts):
        for problem_range, problem_parts in _slices(problems, seed_parts):
            for algorithm_range, _ in _slices(algorithms, problem_parts):
                blocks.append(Block(problem_range, algorithm_range, seed_range))
    return tuple(blocks)


def _slices(length: int, parts: int) -> list[tuple[tuple[int, int], int]]:
    """Ranges of an axis and the parts each one is still to be divided into: as many as parts, or one per position."""
    if parts <= length:
        return [((length * i // parts, length * (i + 1) // parts), 1) for i in range(parts)]
    return [((i, i + 1), parts * (i + 1) // length - parts * i // length) for i in range(length)]


def part_labels(spec: StudySpec, block: Block) -> tuple[str, ...]:
    """The problem labels of a block, which key the indicator policy."""
    return tuple(setting.label for setting in problem_settings(spec)[slice(*block.problems)])


def task_names(spec: StudySpec) -> tuple[str, ...]:
    """Each task of the study by plan index: its problem label, algorithm entry and seed."""
    labels = [setting.label for setting in problem_settings(spec)]
    return tuple(f"{label}, {entry.name}, seed {seed}" for label in labels for entry in contenders(spec) for seed in spec.seeds)


def _part(spec: StudySpec, plan: ResolvedStudyPlan, block: Block, part: int, parts: int) -> tuple[StudySpec, ResolvedStudyPlan]:
    """The spec and the plan of one block, with the tasks as the whole plan resolved them."""
    shape = matrix_shape(spec)
    matrix = spec.as_intent_dict()["matrix"]
    record = SplitRecord(plan.plan_id, plan.document_sha256, part, parts, matrix, block)
    algorithms: Any = spec.algorithms
    if isinstance(algorithms, Mapping):
        algorithms = dict(list(algorithms.items())[slice(*block.algorithms)])
    else:
        algorithms = algorithms[slice(*block.algorithms)]
    part_spec = replace(
        spec,
        problems=spec.problems[slice(*block.problems)],
        algorithms=algorithms,
        seeds=spec.seeds[slice(*block.seeds)],
        metadata={**cast(dict[str, Any], deep_thaw(spec.metadata)), SPLIT_KEY: record.as_dict()},
    )
    by_index = {task.plan_index: task for task in plan.tasks}
    problems, entries, seeds = block.shape
    own = [replace(by_index[block.whole_index(index, shape)], plan_index=index) for index in range(problems * entries * seeds)]
    indicators = plan.indicators
    if indicators is not None:
        policies = cast(Mapping[str, Any], indicators["problems"])
        indicators = deep_freeze({**indicators, "problems": {label: policies[label] for label in part_labels(spec, block)}})
    return part_spec, sealed_plan(own, indicators)


def sealed_plan(tasks: list[PlanTask], indicators: Mapping[str, Any] | None) -> ResolvedStudyPlan:
    """A plan of already resolved tasks, in the stored order and with its identity."""
    ordered = tuple(sorted(tasks, key=lambda task: task.task_id))
    provisional = ResolvedStudyPlan(compute_plan_id(task.task_id for task in ordered), ordered, "", indicators)
    return replace(provisional, document_sha256=str(plan_document(provisional)["integrity"]["document_sha256"]))


def split_record(study: Study) -> SplitRecord | None:
    """The record of a part, or ``None`` for a study that is not one."""
    value = cast(Mapping[str, Any], study.spec.metadata).get(SPLIT_KEY)
    if value is None:
        return None
    try:
        return _decode_record(value, study)
    except (KeyError, TypeError, ValueError) as exc:
        raise MalformedStudyError(
            operation="merge study parts",
            reason="INVALID_SPLIT_RECORD",
            document_role="study_spec",
            field=f"$.metadata.{SPLIT_KEY}",
            path=study.root,
            expected="the record that vamos study split writes",
            actual=str(exc) or type(exc).__name__,
            action="Restore the part from the output of vamos study split.",
        ) from exc


def _decode_record(value: Any, study: Study) -> SplitRecord:
    if set(value) != _RECORD_FIELDS:
        raise ValueError(f"fields {sorted(value)}")
    block = Block(
        *(cast(tuple[int, int], tuple(int(item) for item in value["block"][name])) for name in ("problems", "algorithms", "seeds"))
    )
    matrix = value["matrix"]
    lengths = (len(matrix["problems"]), len(matrix["algorithms"]), len(matrix["seeds"]))
    ranges = zip((block.problems, block.algorithms, block.seeds), lengths, strict=True)
    if not all(len(item) == 2 and 0 <= item[0] < item[1] <= length for item, length in ranges):
        raise ValueError(f"block {deep_thaw(value['block'])} of a matrix of {lengths}")
    if block.shape != matrix_shape(study.spec):
        raise ValueError(f"a block of {block.shape} for a study of {matrix_shape(study.spec)}")
    if not 1 <= int(value["part"]) <= int(value["parts"]):
        raise ValueError(f"part {value['part']} of {value['parts']}")
    return SplitRecord(str(value["plan_id"]), str(value["plan_sha256"]), int(value["part"]), int(value["parts"]), matrix, block)


def _invalid_parts(expected: str, actual: object) -> InvalidStudySpecError:
    return InvalidStudySpecError(
        operation="split study",
        reason="INVALID_PART_COUNT",
        field="parts",
        expected=expected,
        actual=actual,
        action="Choose another number of parts; no directory was published.",
    )


__all__ = [
    "Block",
    "SPLIT_KEY",
    "SplitRecord",
    "divide",
    "matrix_shape",
    "part_name",
    "sealed_plan",
    "split_record",
    "split_study",
    "task_names",
]
