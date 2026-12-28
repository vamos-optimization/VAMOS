"""Relocatable, root-confined paths for StudyManifest v1."""

from __future__ import annotations

from pathlib import Path

from vamos.experiment.artifacts.errors import RunArtifactError
from vamos.experiment.artifacts.paths import (
    WINDOWS_LONG_PATH_ACTION,
    confined_artifact_path,
    validate_relative_artifact_path,
    windows_rejects_length,
)

from .errors import StudyInfrastructureError, UnsafeStudyPathError

# The length of the longest path that an execution writes below the study,
# tasks/<64-digit task hash>/attempts/<attempt UUID>.json.
LONGEST_WRITTEN_PATH = 6 + 64 + 10 + 36 + 5


def validate_study_relative_path(value: object, *, role: str, operation: str = "load study") -> str:
    try:
        return validate_relative_artifact_path(value, role=role, operation=operation)
    except RunArtifactError as exc:
        raise _study_path_error(exc, role=role, operation=operation) from exc


def confined_study_path(
    root: Path,
    relative: str,
    *,
    role: str,
    operation: str = "load study",
    must_exist: bool = True,
) -> Path:
    try:
        return confined_artifact_path(root, relative, role=role, operation=operation, must_exist=must_exist)
    except RunArtifactError as exc:
        raise _study_path_error(exc, role=role, operation=operation) from exc


def refuse_unwritable_length(root: Path, *, operation: str, study_id: str | None) -> None:
    """Refuse, before any write, to execute or merge a study in a folder too long for Windows to write its attempts there."""
    length = len(str(root)) + 1 + LONGEST_WRITTEN_PATH
    if windows_rejects_length(root if root.exists() else root.parent, length):
        raise StudyInfrastructureError(
            operation=f"{operation} study",
            reason="STUDY_PATH_TOO_LONG",
            study_id=study_id,
            path=root,
            expected=f"study folder whose files have paths that Windows accepts, up to {length} characters long",
            actual=f"study folder with a path of {len(str(root))} characters",
            action=f"{WINDOWS_LONG_PATH_ACTION} The study was not changed.",
        )


def _study_path_error(exc: RunArtifactError, *, role: str, operation: str) -> UnsafeStudyPathError:
    return UnsafeStudyPathError(
        operation=operation,
        reason="UNSAFE_PATH",
        document_role=role,
        field=exc.field,
        path=exc.path,
        expected="NFC-normalized POSIX relative path confined to the study root",
        actual=exc.actual,
        action="Restore a relative contained path and remove escaping symbolic links or junctions.",
    )


__all__ = ["LONGEST_WRITTEN_PATH", "confined_study_path", "refuse_unwritable_length", "validate_study_relative_path"]
