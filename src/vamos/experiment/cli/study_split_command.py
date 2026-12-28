"""The result of ``vamos study split``, which makes several studies instead of one."""

from __future__ import annotations

from pathlib import Path

from vamos.study_artifacts import split_study

from .study_command_result import StudyCommandResult
from .study_spec_io import load_study_spec


def split_result(config: Path, output: Path, parts: int) -> StudyCommandResult:
    """Split the study of ``config`` in ``output`` and describe its parts, none of which has begun."""
    studies = split_study(load_study_spec(config), parts=parts, output=output)
    rows = [{"part": study.root.name, "study_id": study.study_id, "tasks": len(study.tasks)} for study in studies]
    return StudyCommandResult(
        operation="split",
        status="created",
        exit_code=0,
        study_id=None,
        plan_id=None,
        changed=True,
        payload={"parts": rows, "output": output, "execution_began": False},
        warnings=(),
        errors=(),
        next_actions=("vamos study run PART_DIR, for each part", "vamos study merge OUTPUT --output STUDY_DIR, when they have finished"),
    )


__all__ = ["split_result"]
