"""A complete study or run that Windows cannot read or write because of the length of its path says so."""

from __future__ import annotations

import os
import shutil
from collections.abc import Callable
from pathlib import Path

import pytest

import vamos
from vamos.experiment.artifacts import paths
from vamos.experiment.artifacts.errors import ArtifactMissingError, UnsupportedArtifactLayoutError
from vamos.experiment.study.errors import MalformedStudyError, MissingStudyDocumentError, StudyInfrastructureError
from vamos.experiment.study.paths import LONGEST_WRITTEN_PATH
from vamos.experiment.study.record_loading import _entry_names


def _study(root: Path) -> vamos.Study:
    spec = vamos.StudySpec(problems=["zdt1"], algorithms=["nsgaii"], seeds=[0], max_evaluations=24, pop_size=8)
    return vamos.create_study(spec, output=root)


def _files(root: Path) -> set[str]:
    return {path.relative_to(root).as_posix() for path in root.rglob("*") if path.is_file()}


def _hide(monkeypatch: pytest.MonkeyPatch, root: Path, hidden: Path) -> None:
    """Make the files moved from ``root`` to ``hidden`` be, for VAMOS, files that only a ``\\\\?\\`` path reaches."""
    monkeypatch.setattr(paths, "_WINDOWS", True)
    monkeypatch.setattr(paths, "_WINDOWS_MAX_DIRECTORY_PATH", 0)
    monkeypatch.setattr(paths, "_extended_length_path", lambda text: text.replace(str(root), str(hidden)))


@pytest.mark.parametrize(
    ("find", "reason"),
    [
        (lambda root: root, "MISSING_STUDY_ROOT"),
        (lambda root: root / "study-manifest.json", "MISSING_DOCUMENT"),
        (lambda root: next(root.glob("tasks/*/task.json")), "MISSING_DOCUMENT"),
    ],
)
def test_a_study_file_hidden_by_its_length_is_not_reported_as_missing(
    find: Callable[[Path], Path], reason: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, hidden = tmp_path / "study", tmp_path / "hidden"
    _study(root).run()
    shutil.copytree(root, hidden)
    target = find(root)
    shutil.rmtree(target) if target.is_dir() else target.unlink()
    with pytest.raises(MissingStudyDocumentError) as missing:
        vamos.load_study(root)
    assert "Windows" not in str(missing.value)

    _hide(monkeypatch, root, hidden)
    with pytest.raises(MissingStudyDocumentError) as caught:
        vamos.load_study(root)

    assert caught.value.reason == missing.value.reason == reason
    assert caught.value.actual == f"a path of {len(str(target))} characters, which Windows rejects"
    assert "LongPathsEnabled" in caught.value.action and "shorter path" in caught.value.action
    # A file that is really missing keeps its message.
    shutil.rmtree(hidden)
    with pytest.raises(MissingStudyDocumentError) as again:
        vamos.load_study(root)
    assert str(again.value) == str(missing.value)


def test_a_study_folder_hidden_by_its_length_is_not_reported_as_unreadable(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root, hidden = tmp_path / "study", tmp_path / "hidden"
    (hidden / "tasks").mkdir(parents=True)
    root.mkdir()
    with pytest.raises(MalformedStudyError, match="received 'OSError'"):
        _entry_names(root, "tasks", "tasks")

    _hide(monkeypatch, root, hidden)
    with pytest.raises(MalformedStudyError, match="UNREADABLE_DOCUMENT_DIRECTORY.*which Windows rejects.*LongPathsEnabled"):
        _entry_names(root, "tasks", "tasks")


def test_a_run_file_hidden_by_its_length_is_not_reported_as_missing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root, hidden = tmp_path / "run", tmp_path / "hidden"
    vamos.save_result(vamos.optimize("zdt1", algorithm="nsgaii", max_evaluations=24, pop_size=8, seed=0), root)
    shutil.copytree(root, hidden)
    _hide(monkeypatch, root, hidden)

    (root / "result.npz").unlink()
    with pytest.raises(ArtifactMissingError, match="LongPathsEnabled"):
        vamos.verify_run(root)
    (root / "manifest.json").unlink()
    with pytest.raises(UnsupportedArtifactLayoutError, match="LongPathsEnabled") as caught:
        vamos.load_run(root)
    assert "pre-1.0" not in str(caught.value)
    shutil.rmtree(root)
    with pytest.raises(UnsupportedArtifactLayoutError, match="LongPathsEnabled"):
        vamos.load_run(root)


def test_only_a_long_path_that_windows_hides_is_explained(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    seen, unseen, hidden = tmp_path / "visible", tmp_path / "unseen", tmp_path / "hidden"
    seen.touch()
    hidden.touch()
    monkeypatch.setattr(paths, "_extended_length_path", lambda text: str(hidden))
    monkeypatch.setattr(paths, "_WINDOWS_MAX_DIRECTORY_PATH", len(str(unseen)))

    monkeypatch.setattr(paths, "_WINDOWS", True)
    assert paths.windows_hidden_path(unseen) is not None
    assert paths.windows_hidden_path(seen) is None
    assert paths.windows_hidden_path(tmp_path / "short") is None
    # Elsewhere a path of any length is what it looks, and Windows is not asked.
    monkeypatch.setattr(paths, "_WINDOWS", False)
    monkeypatch.setattr(paths.os, "lstat", lambda path: pytest.fail("asked"))
    assert paths.windows_hidden_path(unseen) is None
    assert paths.windows_rejects_length(tmp_path, 300) is False


def test_the_longest_written_path_is_the_one_of_an_attempt(tmp_path: Path) -> None:
    _study(tmp_path / "study").run()

    assert max(len(name) for name in _files(tmp_path / "study")) == LONGEST_WRITTEN_PATH


@pytest.mark.parametrize(("winerror", "rejected"), [(2, False), (3, True), (206, True)])
def test_the_answer_for_a_missing_file_tells_whether_windows_accepts_the_length(
    winerror: int, rejected: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    asked: list[str] = []

    def lstat(path: str) -> os.stat_result:
        asked.append(path)
        error = FileNotFoundError(2, "missing", path)
        error.winerror = winerror
        raise error

    monkeypatch.setattr(paths, "_WINDOWS", True)
    monkeypatch.setattr(paths.os, "lstat", lstat)
    assert paths.windows_rejects_length(tmp_path, 259) is False and asked == []
    assert paths.windows_rejects_length(tmp_path, 300) is rejected
    assert [len(path) for path in asked] == [300]


@pytest.mark.parametrize("operation", ["run", "resume", "retry"])
def test_a_study_in_a_folder_too_long_to_write_is_refused_unchanged(
    operation: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    study = _study(tmp_path / "study")
    before = _files(study.root)
    asked: list[int] = []
    monkeypatch.setattr("vamos.experiment.study.paths.windows_rejects_length", lambda root, length: asked.append(length) or True)

    with pytest.raises(StudyInfrastructureError, match="LongPathsEnabled") as caught:
        getattr(study, operation)()

    assert caught.value.reason == "STUDY_PATH_TOO_LONG"
    assert asked == [len(str(study.root)) + 1 + LONGEST_WRITTEN_PATH]
    assert _files(study.root) == before
    monkeypatch.undo()
    assert vamos.load_study(study.root).run().status == "completed"


def test_an_empty_study_runs_in_any_folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    study = vamos.create_study(vamos.StudySpec(problems=[], algorithms=[], seeds=[], max_evaluations=24), output=tmp_path / "study")
    monkeypatch.setattr("vamos.experiment.study.paths.windows_rejects_length", lambda root, length: True)

    assert study.run().status == "completed"


@pytest.mark.skipif(os.name != "nt", reason="only Windows limits the length of a path")
def test_a_study_moved_to_a_long_folder_on_windows(tmp_path: Path) -> None:
    probe = tmp_path / ("p" * (260 - len(str(tmp_path)) - 1))
    try:
        probe.touch()
    except FileNotFoundError:
        pass
    else:
        pytest.skip("long paths are enabled")
    source = _study(tmp_path / "s").root
    # The shortest folder in which Windows refuses the file of an attempt.
    moved = tmp_path / ("m" * (260 - 1 - LONGEST_WRITTEN_PATH - len(str(tmp_path)) - 1))
    shutil.move(source, moved)
    before = _files(moved)

    with pytest.raises(StudyInfrastructureError, match="STUDY_PATH_TOO_LONG"):
        vamos.load_study(moved).run()
    assert _files(moved) == before

    prefixed = Path("\\\\?\\" + str(moved))
    assert vamos.load_study(prefixed).run().status == "completed"
    with pytest.raises(MissingStudyDocumentError, match="a path of 260 characters, which Windows rejects"):
        vamos.load_study(moved)
